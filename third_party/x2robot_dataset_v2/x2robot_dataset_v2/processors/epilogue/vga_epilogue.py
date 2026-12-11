"""VGAEpilogueProcessor -- assemble the v1-style WAN video+action batch.

v1 reference: ``vg_processor.collate_batch`` / ``_uwm_process_batch``
and ``get_frame_event_level``'s obs/next_obs layout.

The WAN-act model (wall-x ``modeling_wan_act.py``) consumes the v1 batch
contract directly::

    obs:        {view1..viewN: [B, 1, H, W, C] uint8, agent_pos, agent_pos_mask}
    next_obs:   {view1..viewN: [B, T-1, H, W, C] uint8}
    caption:    List[str]
    camera_names: List[List[str]]     # per-sample logical camera names
    action:     [B, T_act, D] float   (normalized)
    dof_mask:   [B, T_act, D] float   (1 = valid dof, from NaN pattern)
    dataset_name / cfg_ratio / uid / frame_idx pass through

This epilogue maps the collated v2 sample keys onto that contract:

- ``image_observations`` / ``image_future`` (per-camera PIL lists from
  ``VideoVisionProcessor``) -> ``obs.viewN`` / ``next_obs.viewN`` uint8
  tensors.  View slots follow ``CANONICAL_VIEW_ORDER`` of the *logical*
  camera names (face, left_wrist, right_wrist, move1, ...), so topics with
  the same logical views share one layout irrespective of raw file names.
- ``prefix_text`` -> ``caption``.
- ``action`` (normalized, NaN-preserving, from ``vga_event`` action
  processor) -> ``dof_mask`` = non-NaN, then NaN->0 (v1 batch-level order).
- ``proprioception`` / ``agent_pos_mask`` -> ``obs.agent_pos`` /
  ``obs.agent_pos_mask``.

No tokenizer is used: WAN encodes the caption inside the model (T5/qwen).
When wiring the wall-x x2robot_v2 backend, add ``"vga"`` to
``_EPILOGUE_SKIP_TOKENIZER_INJECTION`` in
``wall_x/data/backends/x2robot_v2/build.py``.

``VGAEpilogueProcessor`` keeps the v1 one-event-per-batch behavior, so
variable-length clips require ``batch_size=1``.  The separately registered
``VGAEpiloguePackingProcessor`` consumes every event in a DataLoader batch as
one segment and concatenates them into one segment-isolated packed sample.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from x2robot_dataset_v2.common.constants import canonical_view_sort_key
from x2robot_dataset_v2.processors.epilogue.base import (
    EpilogueProcessor,
    register_epilogue,
)


@register_epilogue("vga")
class VGAEpilogueProcessor(EpilogueProcessor):
    """v1-style video+action batch assembly (see module docstring).

    Optional ``params``:

    - ``keep_unnorm``: also pass through ``unnorm_action`` /
      ``unnorm_proprioception`` (default ``False``).
    """

    def __init__(
        self,
        params: Optional[Dict[str, Any]] = None,
        window_strategy=None,
    ) -> None:
        super().__init__(params, window_strategy=window_strategy)
        self.keep_unnorm: bool = bool(self.params.get("keep_unnorm", False))

        self.REQUIRED_INPUT_KEYS = frozenset({
            "image_observations", "image_future", "prefix_text",
        })
        self._output_keys = frozenset({
            "obs", "next_obs", "caption", "instruction", "camera_names",
            "action", "dof_mask", "action_valid_mask",
        })

    # ------------------------------------------------------------------
    # Core
    # ------------------------------------------------------------------

    def _process_batch_impl(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        self.validate_inputs(frozenset(batch.keys()))

        image_observations = batch.pop("image_observations")
        image_future = batch.pop("image_future")
        batch.pop("image_sequence", None)
        bsz = len(image_observations)

        camera_names = self._per_sample_name_lists(
            batch.pop("camera_names", None), bsz
        )
        camera_raw_names = self._per_sample_name_lists(
            batch.pop("camera_raw_names", None), bsz
        )

        obs: Dict[str, Any] = {}
        next_obs: Dict[str, Any] = {}
        obs_lists: Dict[str, List[torch.Tensor]] = {}
        next_lists: Dict[str, List[torch.Tensor]] = {}
        camera_names_out: List[List[str]] = []

        for b in range(bsz):
            sample_obs = image_observations[b]
            sample_fut = image_future[b]
            n_cams = len(sample_obs)

            raw_names = (
                camera_raw_names[b]
                if camera_raw_names is not None
                else [f"cam{i}" for i in range(n_cams)]
            )
            names = (
                camera_names[b]
                if camera_names is not None
                else list(raw_names)
            )
            if not (len(raw_names) == len(names) == n_cams):
                raise ValueError(
                    f"VGAEpilogueProcessor: camera metadata mismatch at "
                    f"sample {b}: {len(raw_names)} raw names, {len(names)} "
                    f"names, {n_cams} camera image lists"
                )

            # View slots follow the canonical logical order (face, left, right,
            # move1, ...) so topics with the same logical views get identical
            # layouts whatever their raw file names.  Must stay in sync with
            # VGAPackingSampler._camera_compatibility_key.
            order = sorted(
                range(n_cams),
                key=lambda i: canonical_view_sort_key(names[i], raw_names[i]),
            )
            camera_names_out.append([names[i] for i in order])

            for slot_idx, cam_idx in enumerate(order):
                slot = f"view{slot_idx + 1}"
                # obs = the clip's first (current) frame; with history_length=0
                # image_observations holds exactly [current].
                obs_t = self._pil_list_to_tensor(sample_obs[cam_idx][-1:])
                fut_t = self._pil_list_to_tensor(sample_fut[cam_idx])
                obs_lists.setdefault(slot, []).append(obs_t)
                next_lists.setdefault(slot, []).append(fut_t)

        for slot, tensors in obs_lists.items():
            obs[slot] = self._stack_view(tensors, f"obs.{slot}")
        for slot, tensors in next_lists.items():
            next_obs[slot] = self._stack_view(tensors, f"next_obs.{slot}")

        # -- caption --
        caption = batch.pop("prefix_text")
        batch.pop("postfix_text", None)
        batch.pop("instruction_text", None)
        if isinstance(caption, str):
            caption = [caption]
        # Non-event WAN runs build the prompt from per-sample text fields
        # (build_prompt_from_data reads ``instruction`` / ``subtask_generation``
        # / ``distribute``; v1 stochastic batches carried them via
        # config.instruction_key). Surface the caption as ``instruction`` so
        # ``prompt_template: '{instruction}'`` resolves; event-level runs read
        # ``caption`` directly and ignore this.
        batch.setdefault("instruction", list(caption))

        # -- action + dof_mask (v1 _uwm_process_batch NaN semantics) --
        action = batch.pop("action", None)
        if action is not None:
            supplied_dof_mask = batch.pop("dof_mask", None)
            dof_mask = (
                supplied_dof_mask.float()
                if supplied_dof_mask is not None
                else (~torch.isnan(action)).float()
            )
            if dof_mask.shape != action.shape:
                raise ValueError(
                    "VGAEpilogueProcessor: supplied dof_mask shape "
                    f"{tuple(dof_mask.shape)} does not match action "
                    f"{tuple(action.shape)}"
                )
            action = action.clone()
            action.nan_to_num_(nan=0.0)
            batch["action"] = action
            batch["dof_mask"] = dof_mask

        # -- agent_pos: normalized proprioception + mask into obs --
        proprioception = batch.pop("proprioception", None)
        agent_pos_mask = batch.pop("agent_pos_mask", None)
        batch.pop("obs", None)  # sample-level obs dict superseded below
        if proprioception is not None:
            agent_pos = proprioception.clone()
            agent_pos.nan_to_num_(nan=0.0)
            obs["agent_pos"] = agent_pos
            if agent_pos_mask is not None:
                obs["agent_pos_mask"] = agent_pos_mask

        if not self.keep_unnorm:
            batch.pop("unnorm_action", None)
            batch.pop("unnorm_proprioception", None)

        batch["obs"] = obs
        batch["next_obs"] = next_obs
        batch["caption"] = caption
        batch["camera_names"] = camera_names_out
        return batch

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _per_sample_name_lists(
        collated: Any,
        bsz: int,
    ) -> Optional[List[List[str]]]:
        """Undo _collate_nested's transpose of per-sample string lists.

        Per-sample ``["faceImg", "leftImg", ...]`` lists collate into
        per-position lists ``[[face_b0, face_b1, ...], [left_b0, ...]]``;
        the WAN contract wants ``List[B][num_cams]``.
        """
        if not collated:
            return None
        transposed = list(collated)
        if len(transposed) > 0 and isinstance(transposed[0], str):
            # Already a flat per-sample list (bsz == 1 pre-collate edge)
            return [list(transposed)]
        per_sample = [list(names) for names in zip(*transposed)]
        if len(per_sample) != bsz:
            raise ValueError(
                f"VGAEpilogueProcessor: camera name collation mismatch: "
                f"{len(per_sample)} samples reconstructed, batch is {bsz}"
            )
        return per_sample

    @staticmethod
    def _pil_list_to_tensor(frames: List[Any]) -> torch.Tensor:
        """PIL list -> uint8 tensor [T, H, W, C] (v1 obs/next_obs layout)."""
        if not frames:
            raise ValueError(
                "VGAEpilogueProcessor: empty frame list -- event clips always "
                "have at least one future frame; check the event_window "
                "strategy config"
            )
        return torch.from_numpy(
            np.stack([np.asarray(f) for f in frames])
        )

    @staticmethod
    def _stack_view(tensors: List[torch.Tensor], path: str) -> torch.Tensor:
        try:
            return torch.stack(tensors)
        except RuntimeError as exc:
            raise ValueError(
                f"VGAEpilogueProcessor: cannot stack {path} across the batch "
                f"(shapes={[tuple(t.shape) for t in tensors]}). Variable-length "
                f"event clips require batch_size=1 with epilogue type 'vga', "
                f"or epilogue type 'vga_packing' for event packing."
            ) from exc


@register_epilogue("vga_packing")
class VGAEpiloguePackingProcessor(VGAEpilogueProcessor):
    """Assemble ragged VGA events into one segment-isolated packed sample.

    Each input sample remains a complete event.  Video and action timelines
    are concatenated without modifying any event-local values, while explicit
    boundaries and segment ids describe how to split the packed tensors back
    into the original events.  The output follows the packing contract used by
    wall-x's segmented WAN path::

        obs.viewN:       [1, 1, H, W, C]
        next_obs.viewN:  [1, sum(event_frames) - 1, H, W, C]
        action:          [1, sum(event_actions), D]
        segment_frame_boundaries:  [[(start, end), ...]]
        segment_action_boundaries: [[(start, end), ...]]
        agent_pos_per_segment:     [Tensor[K, N_state, D]]

    The outer model batch size is therefore one; the DataLoader batch size is
    the number of events packed together.  Unlike the base VGA epilogue, this
    processor must receive raw samples before generic nested collation because
    event video/action lengths are ragged.  :class:`X2RobotDataset` provides
    that path through :meth:`EpilogueProcessor.collate_samples`.

    Optional ``params``:

    - ``segment_mode``: metadata label consumed by wall-x (default
      ``"segment_isolated"``).
    - ``segment_pack_budget_frames``: maximum decoded/aligned frames in a
      multi-event pack; ``0`` disables the guard.
    - ``max_segments_per_sample``: hard segment-count guard; ``0`` disables.
    - ``consecutive_event_sampling``: require same-episode, strictly ordered
      events and emit temporal provenance.
    - ``keep_unnorm``: inherited from :class:`VGAEpilogueProcessor`.

    This first implementation requires every packed event to carry action and
    requires a common camera layout, image shape, action width, and
    proprioception shape across the pack.  Events may come from different
    normalized dataset types; their names are retained per segment for
    provenance.
    """

    _EVENT_BATCHES_KEY = "_vga_packing_event_batches"

    def __init__(
        self,
        params: Optional[Dict[str, Any]] = None,
        window_strategy=None,
    ) -> None:
        super().__init__(params, window_strategy=window_strategy)
        self.segment_mode = str(
            self.params.get("segment_mode", "segment_isolated")
        )
        if not self.segment_mode:
            raise ValueError(
                "VGAEpiloguePackingProcessor: segment_mode must be non-empty"
            )
        self.segment_pack_budget_frames = int(
            self.params.get("segment_pack_budget_frames", 0) or 0
        )
        self.max_segments_per_sample = int(
            self.params.get("max_segments_per_sample", 0) or 0
        )
        self.consecutive_event_sampling = bool(
            self.params.get("consecutive_event_sampling", False)
        )
        if self.segment_pack_budget_frames < 0:
            raise ValueError(
                "VGAEpiloguePackingProcessor: "
                "segment_pack_budget_frames must be >= 0"
            )
        if self.max_segments_per_sample < 0:
            raise ValueError(
                "VGAEpiloguePackingProcessor: "
                "max_segments_per_sample must be >= 0"
            )
        self._output_keys = self._output_keys | frozenset({
            "segment_ids_frames", "segment_ids_actions",
            "segment_frame_boundaries", "segment_action_boundaries",
            "segment_instructions", "segment_prompt_fields",
            "num_segments", "segment_mode", "agent_pos_per_segment",
            "action_history_per_segment", "segment_dataset_names",
            "packed_frame_count", "packing_frame_budget",
            "episode_path", "window_starts", "is_temporal_sequence",
        })

    def collate_samples(self, samples, collate_fn):
        """Preserve ragged events, while applying normal collation per event."""
        if not samples:
            raise ValueError(
                "VGAEpiloguePackingProcessor: cannot pack an empty sample list"
            )
        event_entries = []
        for sample in samples:
            episode = sample.get("_episode") if isinstance(sample, dict) else None
            bounds = getattr(episode, "event_bounds", None)
            event_start = (
                int(bounds[0])
                if bounds
                else int(sample.get("frame_idx", sample.get("frame", 0)))
            )
            event_entries.append({
                "batch": collate_fn([sample]),
                "episode_path": (
                    str(getattr(episode, "path", "")) if episode is not None
                    else ""
                ),
                "event_start": event_start,
            })
        return {self._EVENT_BATCHES_KEY: event_entries}

    def _process_batch_impl(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        event_batches = batch.pop(self._EVENT_BATCHES_KEY, None)
        if event_batches is None:
            raise ValueError(
                "VGAEpiloguePackingProcessor must run through "
                "X2RobotDataset.collate_fn so ragged events are preserved"
            )

        bookkeeping = {
            key: batch[key]
            for key in (
                "_batch_sample_count", "_requested_batch_size",
                "_bad_sample_count",
            )
            if key in batch
        }
        events = []
        for event_entry in event_batches:
            event = super(
                VGAEpiloguePackingProcessor, self
            )._process_batch_impl(event_entry["batch"])
            event["_packing_episode_path"] = event_entry["episode_path"]
            event["_packing_event_start"] = event_entry["event_start"]
            events.append(event)
        packed = self._pack_events(events)
        packed.update(bookkeeping)
        return packed

    def _pack_events(
        self,
        events: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if not events:
            raise ValueError(
                "VGAEpiloguePackingProcessor: cannot pack zero events"
            )
        if (
            self.max_segments_per_sample > 0
            and len(events) > self.max_segments_per_sample
        ):
            raise ValueError(
                "VGAEpiloguePackingProcessor: pack contains "
                f"{len(events)} events, exceeding max_segments_per_sample="
                f"{self.max_segments_per_sample}"
            )

        first_views = self._view_keys(events[0])
        if not first_views:
            raise ValueError(
                "VGAEpiloguePackingProcessor: first event has no view* tensors"
            )

        camera_names = self._single_value(
            events[0].get("camera_names"), "camera_names"
        )
        dataset_names = [
            self._single_value(event.get("dataset_name"), "dataset_name")
            for event in events
        ]

        full_per_view: Dict[str, torch.Tensor] = {}
        segment_lengths: Optional[List[int]] = None
        for view in first_views:
            clips: List[torch.Tensor] = []
            for event_idx, event in enumerate(events):
                event_views = self._view_keys(event)
                if event_views != first_views:
                    raise ValueError(
                        "VGAEpiloguePackingProcessor: view layout mismatch at "
                        f"event {event_idx}: expected {first_views}, got "
                        f"{event_views}"
                    )
                event_camera_names = self._single_value(
                    event.get("camera_names"), "camera_names"
                )
                if event_camera_names != camera_names:
                    raise ValueError(
                        "VGAEpiloguePackingProcessor: camera layout mismatch "
                        f"at event {event_idx}: expected {camera_names}, got "
                        f"{event_camera_names}"
                    )
                clips.append(self._event_full_video(event, view, event_idx))

            lengths = [int(clip.shape[0]) for clip in clips]
            if segment_lengths is None:
                segment_lengths = lengths
            elif lengths != segment_lengths:
                raise ValueError(
                    "VGAEpiloguePackingProcessor: per-view event lengths "
                    f"disagree for {view}: expected {segment_lengths}, got "
                    f"{lengths}"
                )
            try:
                full_per_view[view] = torch.cat(clips, dim=0)
            except RuntimeError as exc:
                raise ValueError(
                    "VGAEpiloguePackingProcessor: cannot concatenate video "
                    f"for {view}; event shapes="
                    f"{[tuple(clip.shape) for clip in clips]}"
                ) from exc

        assert segment_lengths is not None
        packed_frame_count = sum(segment_lengths)
        if (
            self.segment_pack_budget_frames > 0
            and len(events) > 1
            and packed_frame_count > self.segment_pack_budget_frames
        ):
            raise ValueError(
                "VGAEpiloguePackingProcessor: decoded pack contains "
                f"{packed_frame_count} frames, exceeding "
                f"segment_pack_budget_frames="
                f"{self.segment_pack_budget_frames}; the sampler and "
                "event window configuration are inconsistent"
            )
        frame_boundaries, frame_ids = self._boundaries_and_ids(
            segment_lengths
        )

        obs: Dict[str, Any] = {}
        next_obs: Dict[str, Any] = {}
        for view, full_clip in full_per_view.items():
            obs[view] = full_clip[:1].unsqueeze(0)
            next_obs[view] = full_clip[1:].unsqueeze(0)

        # Camera-signature packing makes every pack homogeneous in has-action:
        # episodes failing the vga_event ``action_num_views`` gate emit
        # video-only samples (no action keys) and can only pack with events of
        # the same camera signature. An all-video pack is emitted WITHOUT
        # action keys so the model's per-step ``run_action_branch`` gate skips
        # the action branch -- VGAPackingSampler aligns such packs to the same
        # train-step slot on every rank, keeping the skip uniform across DP
        # (a lone rank skipping the branch would desync FSDP collectives).
        has_action = [
            isinstance(event.get("action"), torch.Tensor) for event in events
        ]
        pack_has_action = all(has_action)
        if any(has_action) and not pack_has_action:
            raise ValueError(
                "VGAEpiloguePackingProcessor: mixed action/video-only pack "
                f"(has_action={has_action}); camera-signature grouping makes "
                "this impossible unless the sampler's action_num_views "
                "disagrees with the vga_event processor's"
            )

        action = dof_mask = None
        action_boundaries: List[Tuple[int, int]] = []
        action_ids: List[int] = []
        if pack_has_action:
            action_parts = self._required_tensor_parts(events, "action")
            dof_mask_parts = self._required_tensor_parts(events, "dof_mask")
            action_lengths = [int(part.shape[0]) for part in action_parts]
            if [int(part.shape[0]) for part in dof_mask_parts] != action_lengths:
                raise ValueError(
                    "VGAEpiloguePackingProcessor: action and dof_mask lengths "
                    "must match for every event"
                )
            action_boundaries, action_ids = self._boundaries_and_ids(
                action_lengths
            )
            try:
                action = torch.cat(action_parts, dim=0)
                dof_mask = torch.cat(dof_mask_parts, dim=0)
            except RuntimeError as exc:
                raise ValueError(
                    "VGAEpiloguePackingProcessor: cannot concatenate action; "
                    f"shapes={[tuple(part.shape) for part in action_parts]}"
                ) from exc

        captions = [
            str(self._single_value(event.get("caption"), "caption") or "")
            for event in events
        ]
        prompt_fields = []
        for event, caption in zip(events, captions):
            prompt_fields.append({
                "instruction": str(
                    self._optional_single_value(event.get("instruction"))
                    or caption
                ),
                "distribute": str(
                    self._optional_single_value(event.get("distribute")) or ""
                ),
                "subtask_generation": str(
                    self._optional_single_value(
                        event.get("subtask_generation")
                    ) or ""
                ),
            })

        packed: Dict[str, Any] = {
            "obs": obs,
            "next_obs": next_obs,
            "caption": [captions[0]],
            "instruction": [prompt_fields[0]["instruction"]],
            "camera_names": [camera_names],
            "segment_ids_frames": [frame_ids],
            "segment_frame_boundaries": [frame_boundaries],
            "segment_instructions": [captions],
            "segment_prompt_fields": [prompt_fields],
            "segment_dataset_names": [dataset_names],
            "num_segments": [len(events)],
            "segment_mode": [self.segment_mode],
            "packed_frame_count": [packed_frame_count],
            "packing_frame_budget": [self.segment_pack_budget_frames],
        }
        if pack_has_action:
            assert action is not None and dof_mask is not None
            packed["action"] = action.unsqueeze(0)
            packed["dof_mask"] = dof_mask.unsqueeze(0)
            packed["segment_ids_actions"] = [action_ids]
            packed["segment_action_boundaries"] = [action_boundaries]

        if self.consecutive_event_sampling:
            episode_paths = [
                str(event.get("_packing_episode_path", ""))
                for event in events
            ]
            window_starts = [
                int(event.get("_packing_event_start", 0))
                for event in events
            ]
            if not episode_paths[0] or any(
                path != episode_paths[0] for path in episode_paths
            ):
                raise ValueError(
                    "VGAEpiloguePackingProcessor: consecutive sampling "
                    f"requires one episode per pack, got {episode_paths}"
                )
            if any(
                left >= right
                for left, right in zip(window_starts, window_starts[1:])
            ):
                raise ValueError(
                    "VGAEpiloguePackingProcessor: consecutive sampling "
                    "requires strictly increasing event starts, got "
                    f"{window_starts}"
                )
            packed["episode_path"] = [episode_paths[0]]
            packed["window_starts"] = [window_starts]
            packed["is_temporal_sequence"] = [True]

        self._pack_agent_pos(events, packed)
        self._pack_optional_action_fields(events, packed)
        self._copy_pack_metadata(events[0], packed)
        return packed

    @staticmethod
    def _view_keys(event: Dict[str, Any]) -> List[str]:
        obs = event.get("obs", {})

        def _view_number(name: str) -> int:
            suffix = name[4:]
            return int(suffix) if suffix.isdigit() else 10**9

        return sorted(
            (key for key in obs if key.startswith("view")),
            key=lambda key: (_view_number(key), key),
        )

    @staticmethod
    def _event_full_video(
        event: Dict[str, Any],
        view: str,
        event_idx: int,
    ) -> torch.Tensor:
        obs = event["obs"][view]
        future = event.get("next_obs", {}).get(view)
        if not isinstance(obs, torch.Tensor) or not isinstance(
            future, torch.Tensor
        ):
            raise ValueError(
                "VGAEpiloguePackingProcessor: event "
                f"{event_idx} {view} is missing tensor obs/next_obs"
            )
        if obs.ndim != 5 or obs.shape[:2] != (1, 1):
            raise ValueError(
                "VGAEpiloguePackingProcessor: event "
                f"{event_idx} obs.{view} must have shape [1,1,H,W,C], "
                f"got {tuple(obs.shape)}"
            )
        if future.ndim != 5 or future.shape[0] != 1:
            raise ValueError(
                "VGAEpiloguePackingProcessor: event "
                f"{event_idx} next_obs.{view} must have shape [1,T,H,W,C], "
                f"got {tuple(future.shape)}"
            )
        return torch.cat([obs[0], future[0]], dim=0)

    @classmethod
    def _required_tensor_parts(
        cls,
        events: List[Dict[str, Any]],
        key: str,
    ) -> List[torch.Tensor]:
        parts: List[torch.Tensor] = []
        for event_idx, event in enumerate(events):
            value = event.get(key)
            if not isinstance(value, torch.Tensor) or value.ndim < 2:
                src = event.get("episode_path") or event.get("path") or "?"
                raise ValueError(
                    "VGAEpiloguePackingProcessor: every event must contain "
                    f"a batched tensor {key!r}; event {event_idx} has "
                    f"{type(value).__name__} (episode={src!s}, "
                    f"cams={sorted(event['cam_mapping']) if isinstance(event.get('cam_mapping'), dict) else '?'}"
                    ") -- video-only events (e.g. non-3-view sources under the "
                    "action_num_views gate) are not packable with action keys"
                )
            if value.shape[0] != 1:
                raise ValueError(
                    "VGAEpiloguePackingProcessor: per-event tensor "
                    f"{key!r} must have batch dimension 1, got "
                    f"{tuple(value.shape)} at event {event_idx}"
                )
            parts.append(value[0])
        return parts

    @staticmethod
    def _boundaries_and_ids(
        lengths: List[int],
    ) -> Tuple[List[Tuple[int, int]], List[int]]:
        boundaries: List[Tuple[int, int]] = []
        ids: List[int] = []
        offset = 0
        for segment_idx, length in enumerate(lengths):
            boundaries.append((offset, offset + length))
            ids.extend([segment_idx] * length)
            offset += length
        return boundaries, ids

    def _pack_agent_pos(
        self,
        events: List[Dict[str, Any]],
        packed: Dict[str, Any],
    ) -> None:
        values = [event.get("obs", {}).get("agent_pos") for event in events]
        if not any(value is not None for value in values):
            return
        if not all(isinstance(value, torch.Tensor) for value in values):
            raise ValueError(
                "VGAEpiloguePackingProcessor: agent_pos must be present for "
                "either every event or no events"
            )
        parts = []
        for event_idx, value in enumerate(values):
            assert isinstance(value, torch.Tensor)
            if value.ndim < 2 or value.shape[0] != 1:
                raise ValueError(
                    "VGAEpiloguePackingProcessor: obs.agent_pos must have "
                    f"batch dimension 1, got {tuple(value.shape)} at event "
                    f"{event_idx}"
                )
            parts.append(value[0])
        try:
            per_segment = torch.stack(parts, dim=0)
        except RuntimeError as exc:
            raise ValueError(
                "VGAEpiloguePackingProcessor: cannot stack per-event "
                f"agent_pos; shapes={[tuple(part.shape) for part in parts]}"
            ) from exc
        packed["agent_pos_per_segment"] = [per_segment]
        packed["obs"]["agent_pos"] = parts[0].unsqueeze(0)

        masks = [
            event.get("obs", {}).get("agent_pos_mask") for event in events
        ]
        if all(isinstance(mask, torch.Tensor) for mask in masks):
            packed["obs"]["agent_pos_mask"] = masks[0]

    def _pack_optional_action_fields(
        self,
        events: List[Dict[str, Any]],
        packed: Dict[str, Any],
    ) -> None:
        valid_masks = [event.get("action_valid_mask") for event in events]
        if all(isinstance(mask, torch.Tensor) for mask in valid_masks):
            packed["action_valid_mask"] = torch.cat(
                [mask[0] for mask in valid_masks], dim=0
            ).unsqueeze(0)

        histories = [event.get("action_history") for event in events]
        if all(isinstance(history, torch.Tensor) for history in histories):
            history_parts = [history[0] for history in histories]
            try:
                history_per_segment = torch.stack(history_parts, dim=0)
            except RuntimeError as exc:
                raise ValueError(
                    "VGAEpiloguePackingProcessor: cannot stack per-event "
                    "action_history"
                ) from exc
            packed["action_history"] = history_parts[0].unsqueeze(0)
            packed["action_history_per_segment"] = [history_per_segment]

        if self.keep_unnorm and "action" in packed:
            unnorm_parts = self._required_tensor_parts(events, "unnorm_action")
            packed["unnorm_action"] = torch.cat(
                unnorm_parts, dim=0
            ).unsqueeze(0)
            proprio = [event.get("unnorm_proprioception") for event in events]
            if all(isinstance(value, torch.Tensor) for value in proprio):
                proprio_parts = [value[0] for value in proprio]
                packed["unnorm_proprioception"] = proprio_parts[0].unsqueeze(0)

    @classmethod
    def _copy_pack_metadata(
        cls,
        first_event: Dict[str, Any],
        packed: Dict[str, Any],
    ) -> None:
        for key in (
            "dataset_name", "cfg_ratio", "uid", "frame_idx", "frame",
            "_source_type", "_source_name", "_is_train",
        ):
            value = cls._optional_single_value(first_event.get(key))
            if value is not None:
                packed[key] = [value]

    @staticmethod
    def _single_value(value: Any, name: str) -> Any:
        if isinstance(value, (list, tuple)) and len(value) == 1:
            return value[0]
        raise ValueError(
            "VGAEpiloguePackingProcessor: expected per-event "
            f"{name!r} to contain exactly one value, got {value!r}"
        )

    @staticmethod
    def _optional_single_value(value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, (list, tuple)) and len(value) == 1:
            return value[0]
        return value


__all__ = ["VGAEpilogueProcessor", "VGAEpiloguePackingProcessor"]
