"""Opt-in master target routing; observations and source arrays stay unchanged.

The estimator is independent (common.master_follower_lag). This adapter owns
episode I/O caching and configuration, so any ActionProcessor can reuse it.
"""

from dataclasses import asdict
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np

from x2robot_dataset_v2.common.master_follower_lag import (
    LAG_CONVENTION,
    MasterFollowerLagConfig,
    estimate_master_follower_lag,
)
from x2robot_utils.constants.registry import domain_registry


def master_follower_contract(config):
    """Canonical semantic settings for statistics/checkpoint compatibility."""
    if not config:
        return None
    unknown = set(config) - {
        "episode_types",
        "master_key_mapping",
        "position_pairs",
        "lag",
        "cache_dir",
        "vr_follower_pose",
    }
    if unknown:
        raise ValueError(f"unknown master_follower settings: {sorted(unknown)}")
    domains = config.get("episode_types")
    mapping = config.get("master_key_mapping")
    pairs = config.get("position_pairs")
    if (
        not isinstance(domains, list)
        or not domains
        or not all(isinstance(d, str) for d in domains)
    ):
        raise ValueError(
            "master_follower.episode_types must list the dual-stream domains"
        )
    if (
        not isinstance(mapping, dict)
        or not mapping
        or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in mapping.items()
        )
    ):
        raise ValueError(
            "master_key_mapping must map model keys to explicit raw master keys"
        )
    if not isinstance(pairs, dict) or not pairs:
        raise ValueError(
            "position_pairs must map arm names to [prediction_key, observation_key]"
        )
    for arm, pair in pairs.items():
        if (
            not isinstance(arm, str)
            or not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or not all(isinstance(k, str) for k in pair)
            or pair[0] not in mapping
        ):
            raise ValueError(f"invalid master_follower.position_pairs[{arm!r}]")
    contract = {
        "version": 1,
        "convention": LAG_CONVENTION,
        "episode_types": sorted(set(domains)),
        "master_key_mapping": dict(mapping),
        "position_pairs": {arm: list(pair) for arm, pair in pairs.items()},
        "lag": asdict(MasterFollowerLagConfig(**config.get("lag", {}))),
    }
    if config.get("vr_follower_pose"):
        contract["vr_follower_pose"] = {
            "version": 1, "pose": "follower", "gripper": "master",
            "time_alignment": "av_sync_only_no_control_lag",
        }
    return contract


def has_vr_command_stream(episode_path):
    """Positive schema evidence, never infer VR merely from missing master.

    The command topics are named after the deployment's teleoperation
    controller (domain registry ``vr_command_controller``); without it no
    episode is recognised as carrying a VR command stream.
    """
    controller = domain_registry().get("vr_command_controller")
    if not controller:
        return False
    base = Path(episode_path) / Path(episode_path).name
    sidecar = Path(str(base) + ".npy.meta.json")
    prefix = controller + "_"
    if sidecar.is_file():
        with sidecar.open() as f:
            keys = {c.get("raw_key", "") for c in json.load(f).get("columns", [])}
        if all(prefix + arm + "_filtered_vr_cmd_position" in keys for arm in ("left", "right")):
            return True
    action_json = Path(str(base) + ".json")
    if not action_json.is_file():
        action_json = Path(episode_path) / "metadata.json"
    if not action_json.is_file():
        return False
    with action_json.open() as f:
        topics = json.load(f).get("action_topic", [])
    return all("/" + controller + "/" + arm + "_filtered_vr_cmd" in topics
               for arm in ("left", "right"))


def validate_master_follower_stats(provenance, contract, *, source):
    expected = "master" if contract else "follower"
    if (
        provenance.get("target_stream", "follower") != expected
        or provenance.get("master_follower") != contract
    ):
        raise ValueError(
            f"{source}: target stream / master_follower contract differs from the data recipe; recompute statistics"
        )


class MasterFollowerStreams:
    def __init__(self, config, predict_keys, obs_keys):
        self.contract = master_follower_contract(config)
        if set(self.contract["master_key_mapping"]) != set(predict_keys):
            raise ValueError(
                "master_key_mapping must cover every prediction key exactly"
            )
        if any(
            pair[1] not in obs_keys for pair in self.contract["position_pairs"].values()
        ):
            raise ValueError("position_pairs must reference declared observation keys")
        self.lag_config = MasterFollowerLagConfig(**self.contract["lag"])
        self.cache_dir = Path(config["cache_dir"]) if config.get("cache_dir") else None
        # This cache owns full episode target arrays, independently of the
        # ActionProcessor follower cache. Bound both bytes and entry count.
        from .action_processor import _env_int
        self._episodes = OrderedDict()
        self._episode_sizes = {}
        self._episode_bytes = 0
        self._max_bytes = max(0, _env_int("X2ROBOT_ACTION_CACHE_MAX_MIB", 64)) * 2**20
        self._max_entries = max(0, _env_int("X2ROBOT_ACTION_CACHE_MAX_ENTRIES", 64))

    def _cache_episode(self, key, result):
        owners = {}
        for array in result[0].values():
            if array.dtype.hasobject:
                return
            owner = array
            while isinstance(owner.base, np.ndarray):
                owner = owner.base
            owners[id(owner)] = owner
        size = sum(a.nbytes for a in owners.values())
        if key in self._episodes:
            self._episodes.pop(key)
            self._episode_bytes -= self._episode_sizes.pop(key)
        if not self._max_entries or not self._max_bytes or size > self._max_bytes:
            return
        while self._episodes and (len(self._episodes) >= self._max_entries
                                  or self._episode_bytes + size > self._max_bytes):
            old, _ = self._episodes.popitem(last=False)
            self._episode_bytes -= self._episode_sizes.pop(old)
        self._episodes[key] = result
        self._episode_sizes[key] = size
        self._episode_bytes += size

    def resolve(self, episode, predictions, observations, load_master):
        """Return independent raw target arrays and JSON-compatible lag metadata.

        Selected domains require all master fields; a missing master field is
        a data error, never a silent follower fallback. Other domains retain
        their single stream. Estimation uses full raw arrays, not filtered time.
        """
        if episode.episode_type not in self.contract["episode_types"]:
            return predictions, {
                "lag": 0,
                "source": "single_stream",
                "reason": "domain_not_selected",
            }
        key = episode.path
        if key in self._episodes:
            self._episodes.move_to_end(key)
            return self._episodes[key]
        if self.contract.get("vr_follower_pose") and has_vr_command_stream(key):
            mapping = {k: v for k, v in self.contract["master_key_mapping"].items()
                       if "gripper" in k}
            grippers, _ = load_master(mapping)
            routed = dict(predictions or {})
            # Never retain follower grippers when master commands are absent.
            for k in mapping:
                routed.pop(k, None)
            routed.update(grippers or {})
            missing = set(self.contract["master_key_mapping"]) - set(routed)
            if missing:
                raise ValueError(f"episode {key!r} lacks VR targets {sorted(missing)}")
            lengths = {len(v) for v in routed.values()}
            if len(lengths) != 1 or not next(iter(lengths)):
                raise ValueError(f"episode {key!r} has inconsistent VR target lengths")
            result = (routed, {"lag": 0, "source": "single_stream",
                       "reason": "vr_follower_pose_master_gripper",
                       "target_stream": "vr_hybrid", "gripper_alignment": "av_sync_only"})
            self._cache_episode(key, result)
            return result
        master, source_path = load_master(self.contract["master_key_mapping"])
        missing = set(self.contract["master_key_mapping"]) - set(master or {})
        if missing:
            raise ValueError(f"episode {key!r} lacks master targets {sorted(missing)}")
        pairs = self.contract["position_pairs"]
        if any(obs_key not in observations for _, obs_key in pairs.values()):
            raise ValueError(
                f"episode {key!r} lacks follower positions for lag estimation"
            )
        lengths = {len(a) for a in master.values()}
        lengths.update(len(observations[pair[1]]) for pair in pairs.values())
        if len(lengths) != 1 or not next(iter(lengths)):
            raise ValueError(
                f"episode {key!r} has inconsistent master/follower lengths"
            )
        cache_path = (
            self._cache_path(source_path, observations) if self.cache_dir else None
        )
        metadata = None
        if cache_path is not None and cache_path.is_file():
            with cache_path.open() as handle:
                metadata = json.load(handle)
            if (
                metadata.get("config") != self.contract["lag"]
                or metadata.get("convention") != LAG_CONVENTION
                or not isinstance(metadata.get("lag"), int)
                or isinstance(metadata.get("lag"), bool)
                or abs(metadata["lag"]) > self.lag_config.max_lag
            ):
                raise ValueError(f"invalid master/follower lag cache: {cache_path}")
        if metadata is None:
            result = estimate_master_follower_lag(
                {arm: master[pred] for arm, (pred, _) in pairs.items()},
                {arm: observations[obs] for arm, (_, obs) in pairs.items()},
                config=self.lag_config,
            )
            metadata = result.to_dict()
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                # Workers may reach an episode concurrently; publish whole JSON
                # atomically, with a private tempfile for each writer.
                temporary = None
                try:
                    with tempfile.NamedTemporaryFile(
                        mode="w", dir=cache_path.parent, delete=False
                    ) as handle:
                        temporary = handle.name
                        json.dump(metadata, handle, allow_nan=False)
                    os.replace(temporary, cache_path)
                finally:
                    if temporary is not None and os.path.exists(temporary):
                        os.unlink(temporary)
        self._cache_episode(key, (master, metadata))
        return master, metadata

    def _cache_path(self, source_path, observations):
        source = Path(source_path)
        files = (
            source,
            source.with_suffix(".npy"),
            source.with_suffix(".npy.meta.json"),
        )
        identity = {"contract": self.contract, "files": []}
        for path in files:
            stat = path.stat() if path.exists() else None
            identity["files"].append(
                [
                    str(path.resolve()),
                    stat.st_size if stat else None,
                    stat.st_mtime_ns if stat else None,
                ]
            )
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode())
        for _, obs in self.contract["position_pairs"].values():
            # Include the resolved follower stream: per-source key mappings can
            # change without changing the underlying action file.
            digest.update(observations[obs].tobytes())
        key = digest.hexdigest()
        return self.cache_dir / key[:2] / f"{key}.json"
