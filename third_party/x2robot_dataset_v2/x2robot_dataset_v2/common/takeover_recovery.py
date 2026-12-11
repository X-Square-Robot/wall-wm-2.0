"""Sample-local recovery windows; no mutation of episodes, caches or raw data.

The autonomous action prefix represents follower execution feedback, NOT
master commands or an inferred controller command. Supervision is separate
from data validity and is checked on both observation and command timelines.
"""

from dataclasses import is_dataclass, replace

import numpy as np

from x2robot_dataset_v2.common.episode import Episode


def _with_fields(ep, **changes):
    """``dataclasses.replace`` for an ``Episode``; for the shared episode
    catalog's ``EpisodeView`` (a ``__slots__`` view over the mmap catalog, not a
    dataclass) a materialised ``Episode`` carrying the changes. Without this
    every recovery-prefix window under ``shared_episode_catalog`` died with
    ``TypeError: replace() should be called on dataclass instances`` and was
    silently substituted by the bad-sample tolerance."""
    if is_dataclass(ep):
        return replace(ep, **changes)
    if hasattr(ep, "to_dict"):
        fields = Episode.__dataclass_fields__
        base = {k: v for k, v in ep.to_dict().items() if k in fields}
        return Episode(**{**base, **changes})
    raise TypeError(f"cannot replace fields on {type(ep).__name__}")


class TakeoverRecoveryWindow:
    def __init__(self, config, *, action_horizon):
        self.chunk_size = int(config.get("chunk_size", 16))
        self.prefix_chunks = tuple(config.get("prefix_chunks", [1, 2]))
        self.probability = float(config.get("probability", 0.5))
        self.action_horizon = int(action_horizon)
        if set(config) - {
            "chunk_size",
            "prefix_chunks",
            "probability",
            "prefix_stream",
        }:
            raise ValueError("unknown takeover_recovery window option")
        if config.get("prefix_stream", "follower") != "follower":
            raise ValueError(
                "takeover recovery currently requires follower execution prefix"
            )
        if not 0 <= self.probability <= 1 or self.chunk_size <= 0:
            raise ValueError("invalid recovery probability or chunk_size")
        if not self.prefix_chunks or any(
            not isinstance(n, int)
            or n <= 0
            or n * self.chunk_size >= self.action_horizon
            for n in self.prefix_chunks
        ):
            raise ValueError("prefix_chunks must leave at least one supervised chunk")

    def prepare(self, data):
        data["takeover_prefix_steps"] = 0
        data["_takeover_target_bounds"] = None
        ep = data["_episode"]
        if not ep.is_takeover_data:
            return data
        data["_takeover_target_bounds"] = (ep.st_frame, ep.ed_frame)
        context_start = (
            ep.context_st_frame if ep.context_st_frame is not None else ep.st_frame
        )
        choices = [
            n * self.chunk_size
            for n in self.prefix_chunks
            if ep.st_frame - n * self.chunk_size - 1 >= context_start
        ]
        rng = data["_rng"]
        if not data["_is_train"] or not choices or rng.random() >= self.probability:
            return data
        prefix = rng.choice(choices)
        anchor = ep.st_frame - prefix - 1
        # Real raw timeline, including stationary failed attempts. Static
        # filtering must not remove the very failure context being taught.
        frames = list(range(anchor, ep.ed_frame))
        data["_episode"] = _with_fields(
            ep,
            st_frame=anchor,
            num_frames=len(frames),
            no_static_frames=frames,
            iter_st=0,
            iter_ed=None,
        )
        data["_frame_local_idx"] = 0
        data["takeover_prefix_steps"] = prefix
        return data


def supervision_masks(observation_indices, command_indices, bounds):
    observed = np.asarray(observation_indices, dtype=np.int64)
    commands = np.asarray(command_indices, dtype=np.int64)
    if observed.shape != commands.shape:
        raise ValueError("observation and command timeline shapes differ")
    if bounds is None:
        return np.ones(observed.shape, dtype=bool), np.ones(observed.shape, dtype=bool)
    start, end = bounds
    video = (observed >= start) & (observed < end)
    action = video & (commands >= start) & (commands < end)
    return action, video
