"""Strict x2robot-v2 episode-first observation bridge for VAP Memory.

The processor is attached to an already-built ``X2RobotDataset`` only when
``model.first_frame_memory_enabled`` is true.  Keeping this runtime-only avoids
changing ordinary dataset YAMLs, cache fingerprints, decoding work, or RNG
when Memory is disabled.
"""

from __future__ import annotations

import os
from typing import Any, Dict

import numpy as np
import torch


class EpisodeFirstObservationProcessor:
    """Decode the first trainable frame of one resolved episode/segment.

    ``local index 0`` deliberately follows x2robot-v2's resolved Episode
    boundary (including event filtering and static-frame removal).  It is thus
    causal for every sampled query and is more precise than raw MP4 frame 0.
    The anchor and the normal window share exactly one augmentation seed.
    """

    def __init__(self, vision_processor: Any, history_offsets=()) -> None:
        required = ("_local_to_video_frame", "process_auto")
        if any(not hasattr(vision_processor, name) for name in required):
            raise TypeError(
                "first-frame memory requires an x2robot-v2 VideoVisionProcessor"
            )
        self.vision_processor = vision_processor
        from wall_x.model.vap.runtime.history import validate_history_offsets
        self.history_offsets = validate_history_offsets(history_offsets)

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        episode = data.get("_episode")
        decoder = data.get("_decoder")
        if episode is None or not getattr(episode, "cam_mapping", None):
            raise ValueError(
                "first-frame memory requires an episode with camera mapping"
            )
        if decoder is None:
            raise RuntimeError("first-frame memory processor received no decoder")

        anchor_frame_idx = int(self.vision_processor._local_to_video_frame(episode, 0))
        query_local_idx = int(data.get("_frame_local_idx", 0))
        query_frame_idx = int(
            self.vision_processor._local_to_video_frame(episode, query_local_idx)
        )
        if anchor_frame_idx > query_frame_idx:
            raise ValueError(
                "episode-first anchor is after the sampled query: "
                f"anchor={anchor_frame_idx}, query={query_frame_idx}"
            )

        local_indices, memory_valid, memory_ages = [0], [True], [query_local_idx]
        if self.history_offsets:
            from wall_x.model.vap.runtime.history import select_history
            local_indices, memory_valid, memory_ages = select_history(query_local_idx, self.history_offsets)
        raw_indices = [int(self.vision_processor._local_to_video_frame(episode, i))
                       for i, ok in zip(local_indices, memory_valid) if ok]
        decoded: Dict[str, list] = {}
        for camera_name in episode.cam_mapping:
            video_path = os.path.join(episode.path, f"{camera_name}.mp4")
            decoded[camera_name] = decoder.decode_frames(video_path, raw_indices[:1])
            if len(raw_indices) > 1:
                # Do not scan the entire episode from O0 to the recent window.
                decoded[camera_name] += decoder.decode_frames(video_path, raw_indices[1:])

        # Predict the seed that the immediately-following normal vision stage
        # will draw without advancing the real per-sample RNG.  Vision first
        # lets WindowStrategy consume randomness and only then draws its
        # augmentation seed, so merely peeking at ``rng.getrandbits`` here
        # would be wrong for stochastic-window recipes.
        rng = data.get("_rng")
        augmentation_seed = None
        if rng is not None:
            import random

            shadow_rng = random.Random()
            shadow_rng.setstate(rng.getstate())
            window_strategy = data.get("_window_strategy")
            if window_strategy is not None:
                window_strategy.compute(
                    episode,
                    query_frame_idx,
                    rng=shadow_rng,
                )
            augmentation_seed = shadow_rng.getrandbits(32)

        previous_seed = getattr(self.vision_processor, "_aug_seed", None)
        self.vision_processor._aug_seed = augmentation_seed
        try:
            processed = self.vision_processor.process_auto(
                decoded,
                episode.cam_mapping,
                frame_index_result=None,
                is_train=bool(data.get("_is_train", True)),
            )
        finally:
            self.vision_processor._aug_seed = previous_seed

        # Without a window descriptor, VideoVisionProcessor exposes only the
        # first frame in image_observations. image_sequence retains every
        # transformed frame in decode order. History must use that full result;
        # retain the historical observation field for the single-anchor path.
        frame_field = "image_sequence" if self.history_offsets else "image_observations"
        frames = processed.get(frame_field)
        raw_names = processed.get("camera_raw_names")
        if not isinstance(frames, list) or not isinstance(raw_names, list):
            raise RuntimeError(
                f"vision processor did not return camera-aligned {frame_field}"
            )
        if len(frames) != len(raw_names) or not frames:
            raise ValueError("episode-first camera metadata is incomplete")

        # Match VGAEpilogueProcessor's stable view-slot contract exactly:
        # view order is sorted by raw MP4 camera filename, not dict insertion.
        order = sorted(range(len(raw_names)), key=lambda index: raw_names[index])
        anchor_views: Dict[str, torch.Tensor] = {}
        for slot_index, camera_index in enumerate(order, start=1):
            camera_frames = frames[camera_index]
            if len(camera_frames) != sum(memory_valid):
                raise ValueError(
                    f"memory processor frame count mismatch: camera={raw_names[camera_index]!r}, "
                    f"field={frame_field}, expected={sum(memory_valid)}, "
                    f"actual={len(camera_frames)}, query_local_idx={query_local_idx}, "
                    f"history_offsets={self.history_offsets}, valid={memory_valid}"
                )
            frame_iter = iter(camera_frames)
            template = np.asarray(camera_frames[0])
            anchor_views[f"view{slot_index}"] = torch.from_numpy(np.stack([
                np.asarray(next(frame_iter)) if ok else np.zeros_like(template)
                for ok in memory_valid
            ]))

        data["episode_first_obs"] = anchor_views
        data["episode_first_local_idx"] = 0
        data["episode_first_frame_idx"] = anchor_frame_idx
        # VAP temporal coordinates use control/action-step units, so retain
        # the resolved episode-local query index rather than the raw MP4 frame
        # difference.  The model uses this only when relative-age Memory PE is
        # explicitly enabled.
        data["episode_first_memory_age_steps"] = query_local_idx
        if self.history_offsets:
            data["memory_valid"] = torch.tensor(memory_valid, dtype=torch.bool)
            data["memory_age_steps"] = torch.tensor(memory_ages, dtype=torch.long)
        return data


def attach_episode_first_observation_processor(dataset: Any, history_offsets=()) -> None:
    """Attach the processor before ``vision`` for every visual data source."""

    if getattr(dataset, "_vap_first_frame_memory_attached", False):
        raise RuntimeError("first-frame memory processor was attached twice")
    processors = getattr(dataset, "_processors", None)
    sources = getattr(dataset, "sources", None)
    pipeline = tuple(getattr(dataset, "_pipeline_order", ()))
    if not isinstance(processors, dict) or not sources or "vision" not in pipeline:
        raise TypeError(
            "first-frame memory requires an x2robot-v2 dataset with a vision pipeline"
        )

    global_vision = processors.get("vision")
    for source in sources:
        vision = source.resolve_processor("vision", global_vision)
        if vision is None:
            raise RuntimeError(
                "first-frame memory currently requires every source to be visual; "
                f"source {getattr(source, 'name', '<unnamed>')!r} has vision disabled"
            )
        source.set_processor(
            "episode_first_obs", EpisodeFirstObservationProcessor(vision, history_offsets)
        )

    insertion = pipeline.index("vision")
    dataset._pipeline_order = (
        *pipeline[:insertion],
        "episode_first_obs",
        *pipeline[insertion:],
    )
    # Every source declares its own wrapper so source-local vision overrides
    # remain aligned; the global fallback must never be used accidentally.
    processors["episode_first_obs"] = None

    epilogue = getattr(dataset, "epilogue", None)
    if epilogue is None:
        raise RuntimeError("first-frame memory requires a batch epilogue")
    if type(epilogue).__name__ == "VGAEpiloguePackingProcessor":
        raise RuntimeError("first-frame memory does not yet support packed events")
    output_keys = getattr(epilogue, "_effective_output_keys", None)
    if output_keys is not None:
        epilogue._effective_output_keys = frozenset(output_keys) | {
            "episode_first_obs",
            "episode_first_local_idx",
            "episode_first_frame_idx",
            "episode_first_memory_age_steps",
            "memory_valid",
            "memory_age_steps",
        }
    dataset._vap_first_frame_memory_attached = True


__all__ = [
    "EpisodeFirstObservationProcessor",
    "attach_episode_first_observation_processor",
]
