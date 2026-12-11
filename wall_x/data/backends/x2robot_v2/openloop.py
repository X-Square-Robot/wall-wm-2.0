"""Openloop evaluation dataset backed by ``x2robot_dataset_v2``.

Sequential single-episode access for wall-x openloop validation / scaling
eval. Composes
:class:`~x2robot_dataset_v2.datasets.x2robot_dataset.X2RobotDataset` and
runs each frame through the v2 sample pipeline plus ``collate_fn`` (epilogue).

Configuration
-------------
Driven by a v2 ``data.yml`` (the ``dataset:`` schema with
globals/processors/sources), NOT the wall-x monolithic train YAML. The
caller passes its path as ``dataset_config_path``; the topic to evaluate
comes from the manifest and replaces the data.yml's placeholder source at
runtime (see :func:`build_openloop_v2_config`).
"""

from __future__ import annotations

import copy
import json
import os
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import yaml

from x2robot_utils.constants.registry import default_dataset_type
from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.common.episode_identity import canonicalize_dataset_type
from x2robot_dataset_v2.datasets.x2robot_dataset import X2RobotDataset
from x2robot_dataset_v2.samplers.data_source import DataSource

# Defaults applied on top of the base v2 data config for openloop evaluation.
OPENLOOP_DATASET_OVERRIDES: Dict[str, Any] = {
    "window": {
        "action_horizon_ar": 0,
    },
    "processors": {
        "text": {
            "params": {
                "cot_ratio": 0.0,
                "generate_subtask_ratio": 0.0,
            },
        },
    },
}

OPENLOOP_SOURCE_NAME = "openloop"


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge *override* into a copy of *base*."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _is_episode_dir(path: str) -> bool:
    """True when *path* is a recording dir (``<basename>.json`` present)."""
    name = os.path.basename(os.path.normpath(path))
    return bool(name) and os.path.isfile(os.path.join(path, f"{name}.json"))


def _normalize_openloop_paths(path: Union[str, Sequence[str], None]) -> List[str]:
    if path is None:
        return []
    if isinstance(path, (str, os.PathLike)):
        items = [os.fspath(path)]
    else:
        items = [os.fspath(p) if isinstance(p, os.PathLike) else str(p) for p in path]
    return [os.path.abspath(os.path.expanduser(p)) for p in items if p]


def _infer_episode_type(root_path: str) -> str:
    """Read ``dataset_type`` from ``report.json`` on the topic (or its parent)."""
    fallback = default_dataset_type()
    for candidate in (root_path, os.path.dirname(root_path)):
        report_path = os.path.join(candidate, "report.json")
        if not os.path.isfile(report_path):
            continue
        try:
            with open(report_path, "r", encoding="utf-8") as f:
                report = json.load(f)
            dataset_type = report.get("dataset_type", fallback)
        except (json.JSONDecodeError, OSError):
            continue
        if dataset_type is None and fallback is None:
            break
        return dataset_type
    if fallback is None:
        raise ValueError(
            "report.json has no dataset_type and no default is configured; set "
            "X2ROBOT_DOMAIN_REGISTRY_PATH.default_dataset_type"
        )
    return fallback


def _normalizer_episode_type(episode_type: str) -> str:
    """Map robot-specific report types to normalizer stats buckets (same as v1).

    ``report.json`` may carry a robot-specific type while the merged stats
    JSON only has the canonical dataset families.
    """
    from x2robot_dataset_v2.common.constants import (
        _EX_DATASET_NAMES,
        _X2_DATASET_NAMES,
    )

    if episode_type in _X2_DATASET_NAMES or episode_type in _EX_DATASET_NAMES:
        canonical = canonicalize_dataset_type(episode_type)
        if canonical is not None:
            return canonical
    return episode_type


def _episode_to_metadata(episode: Episode) -> Dict[str, Any]:
    """Episode metadata dict compatible with v1 ``OpenLoopDataset.episodes_list``."""
    cam_mapping = getattr(episode, "cam_mapping", None) or {}
    return {
        "path": episode.path,
        "episode_path": episode.path,
        "num_frames": episode.num_frames,
        "st_frame": getattr(episode, "st_frame", 0),
        "ed_frame": getattr(episode, "ed_frame", episode.num_frames),
        "length": getattr(episode, "length", episode.num_frames),
        "episode_type": getattr(episode, "episode_type", default_dataset_type()),
        "task_name": getattr(episode, "task_name", "others"),
        "cam_mapping": dict(cam_mapping),
    }


def _load_dataset_config(
    dataset_config: Union[str, Dict[str, Any]],
) -> tuple[Dict[str, Any], str]:
    """Return ``(full_config, config_dir)`` with a top-level ``dataset`` key."""
    if isinstance(dataset_config, dict):
        full = copy.deepcopy(dataset_config)
        config_dir = os.getcwd()
    else:
        path = os.path.abspath(os.path.expanduser(dataset_config))
        config_dir = os.path.dirname(path)
        with open(path, encoding="utf-8") as f:
            full = yaml.safe_load(f) or {}

    if "dataset" not in full:
        # Allow passing only the inner dataset block.
        full = {"dataset": full}
    return full, config_dir


def _apply_instruction_overrides(
    dataset_cfg: Dict[str, Any], overrides: Optional[Dict[str, Any]]
) -> None:
    """Apply the manifest instruction policy onto the text processor params,
    in place, **type-aware** so it never passes an unknown kwarg to the
    processor constructor.

    ``overrides`` are given in the ``wallx`` schema (instruction_path,
    instruction_key_prob, use_embodied_prompt_ratio, cot_ratio,
    generate_subtask_ratio). For ``wallx_task_instruction`` the divergent
    key-prob name is remapped and base-only is forced for determinism.
    """
    if not overrides:
        return
    text = (dataset_cfg.get("processors") or {}).get("text")
    if not isinstance(text, dict):
        warnings.warn(
            "openloop: no processors.text in data config; instruction policy "
            "not applied — instructions may vary across ckpts."
        )
        return
    ttype = text.get("type", "wallx")
    params = text.setdefault("params", {})

    if ttype in ("wallx", "embodied", "simple", "multimodal"):
        params.update(overrides)  # names already match the wallx schema
    elif ttype == "wallx_task_instruction":
        for k, v in overrides.items():
            if k == "instruction_key_prob":
                # base-only + single base key → deterministic instruction text
                params["base_instruction_key_prob"] = v
                params["base_instruction_only_ratio"] = 1.0
            else:
                # instruction_path / use_embodied_prompt_ratio / cot_ratio /
                # generate_subtask_ratio share names with wallx_task_instruction
                params[k] = v
    else:
        warnings.warn(
            f"openloop: instruction overrides not applied for text type "
            f"{ttype!r}; instructions may be non-deterministic across ckpts. "
            f"Use a 'wallx'/'wallx_task_instruction' text processor or extend "
            f"_apply_instruction_overrides."
        )


def build_openloop_v2_config(
    dataset_config: Union[str, Dict[str, Any]],
    topic_path: Union[str, Sequence[str]],
    *,
    episode_type: Optional[str] = None,
    cam_mapping: Optional[Dict[str, str]] = None,
    task_name: Optional[str] = None,
    end_effector_type: Optional[str] = None,
    disable_shuffle: bool = True,
    openloop_overrides: Optional[Dict[str, Any]] = None,
    instruction_overrides: Optional[Dict[str, Any]] = None,
    source_name: str = OPENLOOP_SOURCE_NAME,
) -> Dict[str, Any]:
    """Build a v2 config dict scoped to the given openloop recordings or topic.

    Parameters
    ----------
    dataset_config:
        Path to a v2 ``data.yml`` or an already-parsed config dict (with or
        without a top-level ``dataset`` wrapper).
    topic_path:
        One topic directory, one recording directory, or a list of recordings.
    episode_type, cam_mapping, task_name:
        Per-topic overrides for the single synthetic source entry.
    disable_shuffle:
        When True (default), set ``train_test_split: 1.0`` so all episodes in
        the topic are visible regardless of train/val split.
    openloop_overrides:
        Extra nested overrides merged into the ``dataset`` section (e.g. window
        horizons copied from wall-x training YAML).
    source_name:
        Name of the single openloop data source in the built config.

    Returns
    -------
    dict
        Full config suitable for ``X2RobotDataset.from_config`` (contains
        ``dataset`` at the top level).
    """
    paths = _normalize_openloop_paths(topic_path)
    if not paths:
        raise ValueError("openloop path is empty")
    full_config, _config_dir = _load_dataset_config(dataset_config)
    dataset_cfg = copy.deepcopy(full_config["dataset"])

    if episode_type is None:
        episode_type = _infer_episode_type(paths[0])
    episode_type = _normalizer_episode_type(episode_type)

    path_entry: Dict[str, Any] = {"episode_type": episode_type}
    if all(_is_episode_dir(p) for p in paths):
        path_entry["episodes"] = paths
    elif len(paths) == 1:
        path_entry["path"] = paths[0]
    else:
        raise ValueError(
            "openloop path list must be recording directories "
            f"(found a topic-style path in {paths})"
        )
    if cam_mapping is not None:
        path_entry["cam_mapping"] = cam_mapping
    if task_name is not None:
        path_entry["task_name"] = task_name
    if end_effector_type is not None:
        path_entry["end_effector_type"] = end_effector_type

    # Preserve processor/globals from template; replace all training sources.
    template_source = {}
    existing_sources = dataset_cfg.get("sources") or []
    if existing_sources and isinstance(existing_sources[0], dict):
        template_source = {
            k: v for k, v in existing_sources[0].items() if k not in ("paths", "name")
        }

    dataset_cfg["sources"] = [
        {
            **template_source,
            "name": source_name,
            "paths": [path_entry],
        }
    ]

    # --- Scope a training data.yml down to a single openloop topic ---------
    # A real training config carries infra that describes the *training
    # population / sampling / caching* and is incompatible with single-topic
    # sequential eval. We keep
    # window / processors / globals / filters (so frames decode identically to
    # training) but neutralize the following:
    #
    #   sources_include          X2RobotDataset.from_config APPENDS every
    #                            referenced training source into ``sources`` —
    #                            would drown the one eval topic in the full
    #                            training set. Drop it; we provide ``sources``.
    #   shared_episode_catalog   mmap Episode catalog under a *training*
    #                            namespace; irrelevant (and misleading) for one
    #                            ad-hoc topic.
    #   cache                    EpisodeCache points at the training cache dir
    #                            with skip_miss=True → an eval topic that is not
    #                            in that cache would be silently skipped (empty
    #                            dataset). Disable so frames are read directly.
    #   sampler.task_balance     openloop iterates tagged indices itself and
    #                            never draws from the sampler; task_balance also
    #                            needs a report/counts file that need not exist
    #                            at eval time. Replace with a minimal sampler.
    dataset_cfg.pop("sources_include", None)
    dataset_cfg.pop("shared_episode_catalog", None)
    dataset_cfg["cache"] = {}

    dataset_cfg = _deep_merge(dataset_cfg, copy.deepcopy(OPENLOOP_DATASET_OVERRIDES))
    if disable_shuffle:
        dataset_cfg["train_test_split"] = 1.0
    # Pin the instruction text (type-aware) so every ckpt sees identical
    # deterministic prompts; this overrides the data config's training params.
    _apply_instruction_overrides(dataset_cfg, instruction_overrides)
    if openloop_overrides:
        dataset_cfg = _deep_merge(dataset_cfg, openloop_overrides)

    # Force a minimal sampler (openloop does not use it); this drops any
    # training task_balance config that references external report files.
    dataset_cfg["sampler"] = {"type": "default", "batch_size": 1, "seed": 42}

    return {"dataset": dataset_cfg}


def _pop_frame_indices(sample: Any) -> Optional[List[int]]:
    """Pull sampled clip frames off a raw sample before collate."""
    if not isinstance(sample, dict):
        return None
    fir = sample.pop("frame_index_result", None)
    if isinstance(fir, dict) and fir.get("all_indices") is not None:
        return [int(i) for i in fir["all_indices"]]
    return None


@dataclass(frozen=True)
class EpisodeEvent:
    """One annotated event (catalog sub-episode) of a loaded recording."""

    catalog_index: int
    event_bounds: Tuple[int, int]
    event_caption_source: Optional[str]
    tagged_anchor: int
    recording_path: str


@dataclass(frozen=True)
class OpenLoopWindow:
    """One openloop infer unit: a collated batch plus plot-time metadata."""

    batch: Dict[str, Any]
    tag: str
    event_bounds: Optional[Tuple[int, int]] = None
    fallback_start: Optional[int] = None
    episode_id: str = ""


def episode_tagged_indices(
    source: DataSource,
    source_index: int,
    episode_index: int,
    dataset_offsets: Sequence[int],
) -> List[int]:
    """Return global tagged indices for one episode in temporal order."""
    episodes = source.frame_index.episodes
    if episode_index < 0 or episode_index >= len(episodes):
        raise IndexError(
            f"episode_index {episode_index} out of range for "
            f"{len(episodes)} episodes"
        )

    cum_frames = source.frame_index._cum_frames
    start_local = int(cum_frames[episode_index - 1]) if episode_index > 0 else 0
    end_local = int(cum_frames[episode_index])
    base = int(dataset_offsets[source_index])
    return list(range(base + start_local, base + end_local))


def _inject_epilogue_runtime(
    dataset: X2RobotDataset,
    *,
    tokenizer_instance: Any = None,
    hf_processor_instance: Any = None,
    action_tokenizer_instance: Any = None,
) -> None:
    """Attach wall-x runtime objects to the dataset epilogue."""
    epilogue = dataset.epilogue
    if epilogue is None:
        return
    if tokenizer_instance is not None:
        epilogue.tokenizer = tokenizer_instance
        epilogue.params["tokenizer_instance"] = tokenizer_instance
    if hf_processor_instance is not None:
        epilogue.hf_processor = hf_processor_instance
        epilogue.params["hf_processor_instance"] = hf_processor_instance
    if action_tokenizer_instance is not None:
        epilogue.action_tokenizer = action_tokenizer_instance
        epilogue.params["action_tokenizer_instance"] = action_tokenizer_instance


class OpenLoopDatasetV2(torch.utils.data.Dataset):
    """Wall-X openloop dataset backed by ``x2robot_dataset_v2``.

    API mirrors v1 :class:`~wall_x.data.backends.x2robot_v1.openloop.OpenLoopDataset`:

    - ``episodes_list`` after construction
    - ``load_episode(index)`` then iterate ``__getitem__`` / ``__len__``
    - Each ``__getitem__`` returns a **batched** dict (batch size 1) from
      ``dataset.collate_fn``
    - :meth:`get_batch` collates several frames of the loaded episode into a
      single ``batch_size == len(indices)`` dict (batched eval).
    """

    def __init__(
        self,
        topic_path: Union[str, Sequence[str]],
        dataset_config: Union[str, Dict[str, Any]],
        *,
        tokenizer_instance: Any = None,
        hf_processor_instance: Any = None,
        action_tokenizer_instance: Any = None,
        episode_type: Optional[str] = None,
        cam_mapping: Optional[Dict[str, str]] = None,
        task_name: Optional[str] = None,
        end_effector_type: Optional[str] = None,
        is_train: bool = False,
        disable_shuffle: bool = True,
        openloop_overrides: Optional[Dict[str, Any]] = None,
        instruction_overrides: Optional[Dict[str, Any]] = None,
        source_name: str = OPENLOOP_SOURCE_NAME,
        source_index: int = 0,
    ) -> None:
        self.episode_paths = _normalize_openloop_paths(topic_path)
        if not self.episode_paths:
            raise ValueError(
                "OpenLoopDatasetV2 requires a non-empty topic/episode path"
            )
        self.topic_path = self.episode_paths[0]
        self.tokenizer_instance = tokenizer_instance
        self.hf_processor_instance = hf_processor_instance
        self.action_tokenizer_instance = action_tokenizer_instance
        self._source_index = source_index
        self._tagged_indices: List[int] = []

        if disable_shuffle:
            split = "train"
        else:
            split = "train" if is_train else "val"

        full_config = build_openloop_v2_config(
            dataset_config,
            self.episode_paths,
            episode_type=episode_type,
            cam_mapping=cam_mapping,
            task_name=task_name,
            end_effector_type=end_effector_type,
            disable_shuffle=disable_shuffle,
            openloop_overrides=openloop_overrides,
            instruction_overrides=instruction_overrides,
            source_name=source_name,
        )

        self._dataset, self._sampler = X2RobotDataset.from_config(
            full_config,
            split=split,
            is_train=False,
        )
        _inject_epilogue_runtime(
            self._dataset,
            tokenizer_instance=tokenizer_instance,
            hf_processor_instance=hf_processor_instance,
            action_tokenizer_instance=action_tokenizer_instance,
        )

        if self._dataset.epilogue is None:
            raise ValueError(
                "OpenLoopDatasetV2 requires processors.epilogue in the v2 data "
                "config (e.g. type: wallx / vga_packing). Collate runs there."
            )
        # wallx / VLA epilogues tokenize in collate_fn. VGA packing does not.
        if tokenizer_instance is not None or hf_processor_instance is not None:
            if (
                self._dataset.epilogue.tokenizer is None
                or self._dataset.epilogue.hf_processor is None
            ):
                raise ValueError(
                    "OpenLoopDatasetV2 requires tokenizer_instance and "
                    "hf_processor_instance, or epilogue.params.processor_path "
                    "in YAML, when a tokenizer is supplied."
                )

        if source_index < 0 or source_index >= len(self._dataset.sources):
            raise ValueError(
                f"source_index {source_index} out of range for "
                f"{len(self._dataset.sources)} sources"
            )
        self._source = self._dataset.sources[source_index]
        self.episodes_list = [
            _episode_to_metadata(ep) for ep in self._source.frame_index.episodes
        ]
        if not self.episodes_list:
            raise ValueError(
                f"No episodes found at {self.topic_path}. Please verify the path."
            )

        split_label = split if not disable_shuffle else "all"
        src = (
            self.topic_path
            if len(self.episode_paths) == 1
            else f"{len(self.episode_paths)} recordings"
        )
        print(
            f"OpenLoopDatasetV2: {len(self.episodes_list)} catalog episodes from "
            f"{src} (split={split_label})"
        )

    @property
    def dataset(self) -> X2RobotDataset:
        """Underlying v2 dataset (processors + ``collate_fn``)."""
        return self._dataset

    def _catalog_events(self) -> List[EpisodeEvent]:
        """All annotated events in this dataset."""
        events: List[EpisodeEvent] = []
        for catalog_index, ep in enumerate(self._source.frame_index.episodes):
            bounds = getattr(ep, "event_bounds", None)
            if bounds is None or len(bounds) < 2:
                bounds = (
                    int(getattr(ep, "st_frame", 0)),
                    int(getattr(ep, "ed_frame", getattr(ep, "num_frames", 0))),
                )
            tagged = episode_tagged_indices(
                self._source,
                self._source_index,
                catalog_index,
                self._dataset._offsets,
            )
            if not tagged:
                continue
            rec = os.path.abspath(os.path.expanduser(getattr(ep, "path", "") or ""))
            events.append(
                EpisodeEvent(
                    catalog_index=catalog_index,
                    event_bounds=(int(bounds[0]), int(bounds[1])),
                    event_caption_source=getattr(ep, "event_caption_source", None),
                    tagged_anchor=int(tagged[0]),
                    recording_path=rec,
                )
            )
        return events

    def _events_by_recording(self) -> List[Tuple[str, List[EpisodeEvent]]]:
        """Group catalog events by recording, preserving YAML path order."""
        groups: Dict[str, List[EpisodeEvent]] = {}
        for event in self._catalog_events():
            groups.setdefault(event.recording_path, []).append(event)
        for evs in groups.values():
            evs.sort(
                key=lambda e: (e.event_bounds[0], e.event_bounds[1], e.catalog_index)
            )
        ordered: List[Tuple[str, List[EpisodeEvent]]] = []
        seen = set()
        for path in self.episode_paths:
            if path in groups:
                ordered.append((path, groups[path]))
                seen.add(path)
        for path, evs in groups.items():
            if path not in seen:
                ordered.append((path, evs))
        return ordered

    def _collate_tagged(self, tagged_idx: int) -> Dict[str, Any]:
        sample = self._dataset[int(tagged_idx)]
        frame_indices = _pop_frame_indices(sample)
        batch = self._dataset.collate_fn([sample])
        if frame_indices is not None:
            batch["_event_frame_indices"] = frame_indices
        return batch

    def iter_windows(
        self,
        mode: str = "event",
        interval: int = 40,
        max_windows: int = 0,
    ):
        """Yield :class:`OpenLoopWindow` for event walk or frame slide."""
        mode = str(mode or "event").lower().replace("-", "_")
        if mode in ("frame", "frames", "non_event", "nonevent", "slide"):
            mode = "frame"
        else:
            mode = "event"
        limit = int(max_windows) if max_windows else None
        for rec_path, events in self._events_by_recording():
            ep_id = os.path.basename(rec_path.rstrip("/")) or "episode"
            if mode == "event":
                evs = events[:limit] if limit else events
                for i, event in enumerate(evs):
                    batch = self._collate_tagged(event.tagged_anchor)
                    yield OpenLoopWindow(
                        batch=batch,
                        tag=(
                            f"{ep_id} event {i}/{len(evs)} "
                            f"bounds={event.event_bounds} "
                            f"src={event.event_caption_source}"
                        ),
                        event_bounds=event.event_bounds,
                        episode_id=ep_id,
                    )
                continue
            tagged: List[int] = []
            for event in events:
                tagged.extend(
                    episode_tagged_indices(
                        self._source,
                        self._source_index,
                        event.catalog_index,
                        self._dataset._offsets,
                    )
                )
            self._tagged_indices = list(dict.fromkeys(tagged))
            idxs = list(range(0, len(self._tagged_indices), max(int(interval) - 1, 1)))
            if limit:
                idxs = idxs[:limit]
            for i, val_idx in enumerate(idxs):
                yield OpenLoopWindow(
                    batch=self[val_idx],
                    tag=f"{ep_id} frame {i}/{len(idxs)} idx={val_idx}",
                    fallback_start=val_idx,
                    episode_id=ep_id,
                )

    def load_episode(self, episode_index: int) -> None:
        """Select episode *episode_index* and build ordered frame indices."""
        if episode_index >= len(self.episodes_list):
            raise IndexError(
                f"episode_index {episode_index} is out of range for "
                f"{len(self.episodes_list)} episodes."
            )

        self._tagged_indices = episode_tagged_indices(
            self._source,
            self._source_index,
            episode_index,
            self._dataset._offsets,
        )
        episode_meta = self.episodes_list[episode_index]
        episode_path = episode_meta.get(
            "path", episode_meta.get("episode_path", "unknown")
        )
        print(
            f"OpenLoopDatasetV2: {len(self._tagged_indices)} frames loaded from "
            f"{self.topic_path} for episode index {episode_index}"
        )
        print(f"Episode full path: {episode_path}")

    def __len__(self) -> int:
        return len(self._tagged_indices)

    def _collate_indices(self, idxs: Sequence[int]) -> Dict[str, Any]:
        if not self._tagged_indices:
            raise RuntimeError("Call load_episode() before indexing OpenLoopDatasetV2.")
        if len(idxs) == 1:
            idx = idxs[0]
            if idx < 0 or idx >= len(self._tagged_indices):
                raise IndexError(
                    f"idx {idx} out of range for {len(self._tagged_indices)} frames"
                )
            return self._collate_tagged(self._tagged_indices[idx])
        samples = []
        for idx in idxs:
            if idx < 0 or idx >= len(self._tagged_indices):
                raise IndexError(
                    f"idx {idx} out of range for {len(self._tagged_indices)} frames"
                )
            sample = self._dataset[self._tagged_indices[idx]]
            _pop_frame_indices(sample)
            samples.append(sample)
        try:
            return self._dataset.collate_fn(samples)
        except Exception as e:
            # Batched collate (np.stack per key) needs identical per-frame
            # shapes. Pinpoint the offending key so the mismatch is debuggable
            # instead of a bare "all input arrays must have the same shape".
            mism = _diagnose_collate_shape_mismatch(samples)
            if mism:
                raise RuntimeError(
                    "openloop get_batch: per-frame shapes differ across the "
                    f"{len(samples)} batched frames (frames idx={list(idxs)}), "
                    f"so collate_fn's np.stack failed. Offending keys:\n"
                    + "\n".join(mism)
                    + "\nFix the data config so these are fixed-length, or "
                    "run with --eval_batch_size 1."
                ) from e
            raise

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self._collate_indices([idx])

    def get_batch(self, indices: Sequence[int]) -> Dict[str, Any]:
        """Batched counterpart of ``__getitem__``: collate several frames of the
        loaded episode into one ``batch_size == len(indices)`` input."""
        return self._collate_indices(list(indices))


def _diagnose_collate_shape_mismatch(
    samples: List[Dict[str, Any]], _prefix: str = ""
) -> List[str]:
    """Walk a list of per-frame sample dicts (mirroring ``_collate_nested``)
    and return ``"key.path: [shapes...]"`` lines for every leaf key whose
    array/tensor shape is not identical across all samples. Strings/None and
    other non-array leaves are ignored.
    """

    out: List[str] = []
    first = samples[0]
    if not isinstance(first, dict):
        return out
    keys: set = set()
    for s in samples:
        if isinstance(s, dict):
            keys |= set(s.keys())
    for key in sorted(keys):
        vals = [s[key] for s in samples if isinstance(s, dict) and key in s]
        path = f"{_prefix}{key}"
        if vals and isinstance(vals[0], dict):
            out.extend(_diagnose_collate_shape_mismatch(vals, _prefix=path + "."))
            continue
        shapes = []
        for v in vals:
            shp = getattr(v, "shape", None)
            shapes.append(tuple(shp) if shp is not None else f"<{type(v).__name__}>")
        # only flag array-like keys with >1 distinct shape
        if any(isinstance(getattr(v, "shape", None), tuple) for v in vals):
            distinct = {s for s in shapes if isinstance(s, tuple)}
            if len(distinct) > 1:
                out.append(f"  - {path}: {shapes}")
    return out


def try_build_openloop_dataset(
    topic_path: Optional[Union[str, Sequence[str]]],
    dataset_config: Optional[Union[str, Dict[str, Any]]],
    *,
    logger: Any = None,
) -> Optional[OpenLoopDatasetV2]:
    """Build an openloop walker for one or more recordings (or a topic), or None."""
    paths = _normalize_openloop_paths(topic_path)
    if not paths or not dataset_config:
        return None
    try:
        dataset = OpenLoopDatasetV2(
            topic_path=paths,
            dataset_config=dataset_config,
        )
        if hasattr(dataset.dataset, "set_epoch"):
            dataset.dataset.set_epoch(0)
    except Exception as exc:
        if logger is not None:
            logger.warning(
                "openloop dataset build failed (%s); skipping this path",
                exc,
                exc_info=True,
            )
        return None
    if logger is not None:
        logger.info(
            "openloop dataset ready: %s catalog events from %s",
            len(dataset.episodes_list),
            paths,
        )
    return dataset


# Backend verb alias: consumers reach this through
# ``data_backend().OpenLoopDataset(...)``; keep the v1-style verb name.
OpenLoopDataset = OpenLoopDatasetV2
