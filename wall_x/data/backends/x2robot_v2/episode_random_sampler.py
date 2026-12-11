"""Episode-uniform random-window sampling for x2robot_dataset_v2.

The upstream default sampler exposes every eligible fixed-window anchor in an
episode. For long robot episodes this makes one epoch proportional to episode
length and repeatedly presents strongly overlapping windows. The sampler
registered here keeps the existing fixed-window decode contract, draws one
valid anchor from every episode, then adds only the minimal random episode
padding needed to form complete distributed optimizer batches.

Sampling is deterministic for ``seed + epoch`` because the parent
``X2RobotSampler`` owns the RNG and resume state.  Distributed padding,
rank-sharding, final shuffle, and mid-epoch resume remain parent behavior.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any


logger = logging.getLogger(__name__)

SAMPLER_NAME = "episode_random_window"


def sample_one_random_window_per_episode(
    task_episode_indices: Mapping[str, Sequence[tuple[int, int]]],
    rng: Any,
    *,
    target_episode_counts: Mapping[str, int] | None = None,
) -> list[int]:
    """Return one random global frame index per selected episode.

    ``task_episode_indices`` maps each task to ``(episode_start, num_anchors)``
    pairs.  The frame index has already applied the active window strategy's
    margins, so every sampled offset is a valid fixed-window anchor.

    When ``target_episode_counts`` is absent, every episode contributes once.
    When present, episodes are selected without replacement per task before
    drawing one anchor from each selected episode.
    """

    sampled: list[int] = []
    for task in sorted(task_episode_indices):
        episodes = list(task_episode_indices[task])
        if not episodes:
            continue

        target = len(episodes)
        if target_episode_counts is not None:
            target = max(0, min(int(target_episode_counts.get(task, 0)), target))
        if target == 0:
            continue

        if target == len(episodes):
            selected_episode_indices = range(len(episodes))
        else:
            selected_episode_indices = rng.choice(
                len(episodes), size=target, replace=False
            ).tolist()

        for episode_index in selected_episode_indices:
            start, num_anchors = episodes[int(episode_index)]
            num_anchors = int(num_anchors)
            if num_anchors <= 0:
                continue
            sampled.append(int(start) + int(rng.randint(num_anchors)))

    return sampled


def register_episode_random_window_sampler():
    """Register the sampler lazily after x2robot_dataset_v2 is available."""

    from x2robot_dataset_v2.samplers.frame_sampler import (
        SAMPLER_REGISTRY,
        X2RobotSampler,
        register_sampler,
    )

    existing = SAMPLER_REGISTRY.get(SAMPLER_NAME)
    if existing is not None:
        if existing.__module__ != __name__:
            raise RuntimeError(
                f"Sampler name collision for {SAMPLER_NAME!r}: "
                f"already registered by {existing.__module__}.{existing.__name__}"
            )
        return existing

    @register_sampler(SAMPLER_NAME)
    class EpisodeRandomWindowSampler(X2RobotSampler):
        """Draw one anchor per episode plus minimal global-batch padding."""

        def _build_task_indices(self) -> None:
            """Build only episode ranges; never materialize every frame anchor."""

            self._task_frame_indices = {}
            self._task_episode_indices = {}
            indexed_episodes = 0
            indexed_anchors = 0

            for source_index, source in enumerate(self.sources):
                source_offset = self._offsets[source_index]
                episode_start = 0
                for episode in source.frame_index.iter_episodes():
                    num_anchors = max(0, int(episode.num_frames))
                    if num_anchors > 0 and self._sample_episode_prefix_ratio < 1.0:
                        num_anchors = max(
                            1,
                            int(num_anchors * self._sample_episode_prefix_ratio),
                        )
                    if num_anchors > 0:
                        task = getattr(episode, "task_name", "unknown")
                        self._task_episode_indices.setdefault(task, []).append(
                            (source_offset + episode_start, num_anchors)
                        )
                        indexed_episodes += 1
                        indexed_anchors += num_anchors
                    episode_start += int(episode.num_frames)

            logger.info(
                "Sampler episode-only index built: sources=%d tasks=%d "
                "episodes=%d candidate_anchors=%d materialized_frame_indices=0",
                len(self.sources),
                len(self._task_episode_indices),
                indexed_episodes,
                indexed_anchors,
            )

        def _phase1_global_sample(self, rng):
            if self._task_balance is not None:
                raise ValueError(
                    f"{SAMPLER_NAME} is episode-uniform and does not accept "
                    "task_balance"
                )

            indices = sample_one_random_window_per_episode(
                self._task_episode_indices,
                rng,
            )
            base_episode_count = len(indices)

            # DataLoader uses drop_last=True. Pad at the episode level to a
            # complete global optimizer batch so no original episode is lost
            # at the end of an epoch. Padding re-samples episode anchors rather
            # than repeating an already selected frame index.
            global_batch_size = self._world_size * self._batch_size
            padding_count = (-base_episode_count) % global_batch_size
            if padding_count:
                episode_ranges = [
                    episode_range
                    for task in sorted(self._task_episode_indices)
                    for episode_range in self._task_episode_indices[task]
                ]
                if not episode_ranges:
                    return indices
                selected = rng.choice(
                    len(episode_ranges),
                    size=padding_count,
                    replace=padding_count > len(episode_ranges),
                )
                for episode_index in selected:
                    start, num_anchors = episode_ranges[int(episode_index)]
                    indices.append(int(start) + int(rng.randint(int(num_anchors))))

            logger.info(
                "Sampler episode-random selection: epoch=%d episodes=%d "
                "sampled_windows=%d global_batch_padding=%d",
                self.epoch,
                base_episode_count,
                len(indices),
                padding_count,
            )
            return indices

    EpisodeRandomWindowSampler.__module__ = __name__
    return EpisodeRandomWindowSampler


__all__ = [
    "SAMPLER_NAME",
    "register_episode_random_window_sampler",
    "sample_one_random_window_per_episode",
]
