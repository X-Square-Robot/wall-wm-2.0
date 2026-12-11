"""Multi-checkpoint openloop evaluator with shared absolute action space.

- per-checkpoint ``ModelMeta`` + ``decode_to_abs`` so that L1 is computed
  in the same absolute action space across heterogeneous models;
- manifest-driven episode selection (frozen ``episode_indices`` per topic);
- per-DOF L1 keyed by the abs-action layout, not the per-model dof_config;
- optional plotting controlled by ``save_vis``.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import re
import time
import zlib
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from x2robot_utils.constants.registry import default_dataset_type
from wall_x.data.backends.x2robot_v2.openloop import OpenLoopDatasetV2
from wall_x.eval.abs_action import (
    ABS_ROT6D_LAYOUT,
    ModelMeta,
    _DOF_SLICE_CONFIG,
    abs_dim_validity,
    decode_abs_rot6d,
    decode_to_abs,
    get_abs_layout,
    get_abs_layout_fine,
)
from wall_x.trainer.trainer_utils import load_wallx_processors, plot_openloop
from wall_x.trainer.utils.data import move_batch_to_device

from accelerate.utils import DistributedType
from safetensors.torch import load_file
from wall_x.model.core.action.normalizer import (
    V2_DEFAULT_DELTA_KEY,
    V2_DEFAULT_MIN_KEY,
    Normalizer,
    create_normalizers_from_v2_stats,
    make_norm_key,
)
from wall_x.trainer.adapters import resolve_adapter_for_model
from wall_x.utils.constant import (
    action_statistic_dof as default_action_statistic_dof,
)
from wall_x.utils.logger import DistributedLogger


def _log(std_logger, msg, main_process_only=False):
    if std_logger is not None:
        std_logger.log(msg, main_process_only=main_process_only)
    else:
        print(msg)


def _frame_init_noise(
    base_seed: int,
    topic_name: str,
    episode_index: int,
    frame_idx: int,
    action_horizon: int,
    action_dim: int,
) -> torch.Tensor:
    """Deterministic ODE-init noise ``(action_horizon, action_dim)`` for one
    chunk-start frame.

    The seed is a stable hash of (base_seed, topic, episode, frame) so a given
    frame gets the SAME noise vector regardless of its position in a batch or
    the ``--eval_batch_size`` — making flow sampling batch-size-invariant and
    reproducible run-to-run. Uses a private CPU Generator so it does not touch
    (or depend on) the global RNG state.
    """
    key = f"{base_seed}|{topic_name}|{int(episode_index)}|{int(frame_idx)}"
    seed = zlib.adler32(key.encode("utf-8")) & 0x7FFFFFFF
    g = torch.Generator()  # CPU; independent of device / batch order
    g.manual_seed(int(seed))
    return torch.randn(action_horizon, action_dim, generator=g, dtype=torch.float32)


def _extract_state_for_decode(
    batch: Dict[str, Any],
    state_dof: int,
    idx: int = 0,
    *,
    normalizer_propri=None,
) -> Optional[np.ndarray]:
    """Return un-normalized proprioception ``(T, state_dof)`` for delta decode.

    Resolution order (the dataset_v2 wallx epilogue with
    ``use_state_string_representation`` keeps only normalized
    ``proprioception``, so the last branch is the common one):
      1. ``unnorm_proprioception`` — already un-normalized (older pipelines).
      2. ``obs.agent_pos`` — raw obs window.
      3. ``proprioception`` (normalized) un-normalized via ``normalizer_propri``
         — must use the SAME stats/min_key/delta_key the dataset normalized
         with (i.e. the data.yml ``normalizer_config`` == the ckpt's
         ``customized_action_statistic_dof`` + min/delta keys).

    All are action-row-compacted ``(N, T, D)``; ``idx`` selects the sample.
    """
    state_tensor = batch.get("unnorm_proprioception", None)
    if state_tensor is None:
        obs = batch.get("obs")
        if isinstance(obs, dict):
            state_tensor = obs.get("agent_pos")
    if state_tensor is None and normalizer_propri is not None:
        propri = batch.get("proprioception")
        if propri is not None:
            # normalizer_propri buffers live on CPU; the batch tensor is on the
            # eval device. Un-normalize on CPU (we go to numpy right after).
            if isinstance(propri, torch.Tensor):
                propri = propri.detach().cpu()
            names = batch.get("dataset_names") or batch.get("dataset_name")
            if isinstance(names, str):
                names = [names]
            # unnormalize_data iterates rows zipped with dataset_names; align
            # the name list to the (compacted) proprioception row count.
            n_rows = propri.shape[0]
            if not names:
                fallback = default_dataset_type()
                if fallback is None:
                    raise ValueError(
                        "dataset_names are missing and no default is "
                        "configured; set "
                        "X2ROBOT_DOMAIN_REGISTRY_PATH.default_dataset_type"
                    )
                names = [fallback] * n_rows
            elif len(names) != n_rows:
                names = list(names)[:n_rows] + [names[-1]] * (n_rows - len(names))
            state_tensor = normalizer_propri.unnormalize_data(propri, names)
    if state_tensor is None:
        return None
    # Take the ``idx``-th sample; row is (T, D) or (D,). Normalize to
    # (T, state_dof) since decode_to_abs consumes the first time step.
    row = state_tensor[idx]
    if isinstance(row, torch.Tensor):
        row = row.detach().float().cpu().numpy()
    else:
        row = np.asarray(row, dtype=np.float32)
    if row.ndim == 1:
        row = row[None, :]
    return row[:, :state_dof]


def _dump_prompt_text(
    processor,
    batch: Dict[str, Any],
    save_path: str,
    topic_name: str,
    episode_index: int,
    frame_label,
    std_logger=None,
) -> None:
    """Diagnostic: decode ``input_ids[0]`` back to text and write it out so the
    exact prompt fed to the model can be diffed across models/checkpoints.

    The prompt string is built by x2robot_dataset from hard-coded symbols and
    then tokenized by this model's processor, so decoding round-trips the text
    each model actually sees (system prompt, instruction, camera tags, ...).
    Runs of ``<|image_pad|>`` are collapsed for readability.
    """
    try:
        input_ids = batch.get("input_ids")
        if input_ids is None or processor is None:
            return
        tok = getattr(processor, "tokenizer", processor)
        ids = input_ids[0].detach().cpu().tolist()
        text = tok.decode(ids, skip_special_tokens=False)
        text = re.sub(r"(<\|image_pad\|>)+", r"<|image_pad|>*(collapsed)", text)

        dump_dir = os.path.join(save_path, "prompt_dump")
        os.makedirs(dump_dir, exist_ok=True)
        safe_topic = topic_name.replace("/", "__")
        out_path = os.path.join(dump_dir, f"{safe_topic}_ep{episode_index}.txt")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(
                f"# topic={topic_name} ep={episode_index} frame={frame_label} "
                f"seq_len={len(ids)}\n{text}\n"
            )
        _log(std_logger, f"[prompt_dump] wrote {out_path}")
    except Exception as e:  # diagnostic only — never break eval
        _log(std_logger, f"[prompt_dump] skipped ({type(e).__name__}: {e})")


def _hand_joint_labels(fine_keys: List[str]) -> List[str]:
    """Map fine hand keys (``left_hand_j02``) to anatomical joint names
    (``left_thumb_cmc_rotation``) for plot titles. The ``jNN`` index is the
    canonical 22-DOF slot, so we look it up in ``CANONICAL_JOINTS``; fall back to
    the raw key if the table is unavailable.
    """
    try:
        from x2robot_dataset_v2.processors.action.hand_joint_maps import (
            CANONICAL_JOINTS,
        )
    except Exception:
        CANONICAL_JOINTS = None
    labels: List[str] = []
    for key in fine_keys:
        side, sep, jpart = key.partition("_hand_j")
        if sep and CANONICAL_JOINTS is not None and jpart.isdigit():
            j = int(jpart)
            if 0 <= j < len(CANONICAL_JOINTS):
                labels.append(f"{side}_{CANONICAL_JOINTS[j]}")
                continue
        labels.append(key)
    return labels


@torch.no_grad()
def _remap_dataset_names_to_composite(batch, end_effector_type, normalizer):
    """Remap the batch's bare ``dataset_names`` to the composite
    ``dataset_type/end_effector_type`` key when the normalizer is keyed that way

    No-op when ``end_effector_type`` is None, the bare key already exists in the
    normalizer (legacy flat / identity normalizer, lerobot / x2robot_v1), or the
    composite key is absent. Rewrites both ``dataset_names`` and ``dataset_name``
    in place so the model's internal (un)normalization and the proprio decode at
    ``_extract_state_for_decode`` both index the composite key.
    """
    if not end_effector_type:
        return
    if "dataset_names" not in batch and "dataset_name" not in batch:
        return
    avail = set(getattr(normalizer, "min", {}).keys())

    def _remap_name(name):
        composite = make_norm_key(name, end_effector_type)
        if name not in avail and composite in avail:
            return composite
        return name

    # ``dataset_name`` (singular) is usually a bare string; ``dataset_names``
    # (plural) a per-row list. Remap each field independently and write back the
    # same shape -- never iterate a string char-by-char or turn it into a list.
    for field in ("dataset_names", "dataset_name"):
        value = batch.get(field)
        if isinstance(value, str):
            new_value = _remap_name(value)
            if new_value != value:
                batch[field] = new_value
        elif isinstance(value, (list, tuple)):
            orig = [str(n) for n in value]
            new_list = [_remap_name(n) for n in orig]
            if new_list != orig:
                batch[field] = new_list


def openloop_val_loop(
    *,
    model,
    config: Dict[str, Any],
    model_config,
    processor,
    normalizer_action,
    normalizer_propri,
    meta: ModelMeta,
    manifest_topics: List[Dict[str, Any]],
    action_horizon: int,
    global_step: int,
    save_path: str,
    device: torch.device,
    rank: int,
    world_size: int,
    is_main_process: bool,
    dataset_config_path: str,
    tokenizer_mixin=None,
    instruction_overrides: Optional[Dict[str, Any]] = None,
    save_vis: bool = False,
    batch_size: int = 1,
    dump_prompt: bool = False,
    logger=None,
    std_logger=None,
) -> None:
    """Run abs-space openloop eval on the topics assigned to this rank.

    Args:
        model:               eval-mode model (unwrapped for non-FSDP, or FSDP model directyly).
        config:              trainer config dict.
        model_config:        model config object.
        processor:           processor instance.
        normalizer_action:   action normalizer (frozen per evaluator).
        normalizer_propri:   proprioception normalizer.
        meta:                ModelMeta describing this ckpt's raw output.
        manifest_topics:     list of {"topic_path", "episode_indices",
                             "episode_type"?, "cam_mapping"?, "is_train"?}.
        action_horizon:      window length for chunked prediction.
        global_step:         used in save path naming.
        save_path:           rank-shared output root for this step.
        device, rank, world_size, is_main_process: distributed plumbing.
        save_vis:            also dump per-episode PNG via plot_openloop.
        logger:              optional wandb logger (main process only).
        std_logger:          optional DistributedLogger.
    """
    start_time = time.perf_counter()

    # Eval-time protective overrides on a deep copy of config.
    eval_config = copy.deepcopy(config)
    eval_config["data"]["action_horizon_ar"] = 0
    eval_config["data"]["generate_subtask_ratio"] = 0
    eval_config["data"]["cot_ratio"] = 0

    abs_layout = get_abs_layout(meta.abs_dim)
    abs_layout_fine = get_abs_layout_fine(meta.abs_dim)

    # Distribute topics round-robin across ranks
    assignments: List[tuple] = [
        (idx, topic)
        for idx, topic in enumerate(manifest_topics)
        if idx % world_size == rank
    ]
    _log(
        std_logger,
        f"[Rank {rank}] Assigned {len(assignments)}/{len(manifest_topics)} topics "
        f"(indices: {[a[0] for a in assignments]})",
    )
    _log(
        std_logger,
        f"[Rank {rank}] eval batch_size={batch_size} "
        f"({'batched get_batch' if batch_size > 1 else 'single-frame'} path) "
        f"— note: this is independent of the v2 dataset's internal "
        f"'Sampler: batch_size=1' (forced to 1 and unused by openloop).",
    )

    all_results: List[tuple] = []

    for topic_idx, topic_item in assignments:
        topic_path = topic_item.get("topic_path")
        if not topic_path:
            continue

        episode_indices = topic_item.get("episode_indices", [0])
        # None -> OpenLoopDatasetV2/build_openloop_v2_config auto-detects the
        # episode_type from the topic's report.json.
        episode_type = topic_item.get("episode_type")
        cam_mapping = topic_item.get("cam_mapping", None)
        # Dexterous-hand topics: vendor tag for the canonical 22-DOF scatter.
        # None -> the v2 frame index falls back to the topic's report.json.
        end_effector_type = topic_item.get("end_effector_type")
        is_train = bool(topic_item.get("is_train", False))

        # Use parent_dir/basename as topic_name to avoid collisions when
        # different robots share the same topic basename.
        _stripped = topic_path.rstrip("/")
        topic_name = os.path.join(
            os.path.basename(os.path.dirname(_stripped)),
            os.path.basename(_stripped),
        )

        # dataset_v2 path: episodes are loaded via the v2 processor pipeline
        # (vision/text/action + wallx epilogue) driven by an external v2
        # data.yml. Action/proprioception normalization is config-driven
        # inside the dataset (globals.normalizer_config.stats_file) and must
        # match the checkpoint's training stats; the model-side normalizer
        # (normalizer_action/propri) is kept consistent by the evaluator.
        # ``action_horizon`` is mirrored into the window so the eval chunk
        # length matches regardless of the template's window setting.
        # Window action_horizon is mirrored so the eval chunk length matches
        # regardless of the data config's own window. ``instruction_overrides``
        # (the manifest instruction policy) is applied type-aware to the v2
        # text processor so every ckpt sees identical, deterministic prompts.
        openloop_dataset = OpenLoopDatasetV2(
            topic_path=topic_path,
            dataset_config=dataset_config_path,
            tokenizer_instance=getattr(processor, "tokenizer", processor),
            hf_processor_instance=processor,
            action_tokenizer_instance=tokenizer_mixin,
            episode_type=episode_type,
            cam_mapping=cam_mapping,
            end_effector_type=end_effector_type,
            is_train=is_train,
            disable_shuffle=True,
            openloop_overrides={"window": {"action_horizon": action_horizon}},
            instruction_overrides=instruction_overrides,
        )
        num_episodes = len(openloop_dataset.episodes_list)
        if num_episodes == 0:
            _log(std_logger, f"[Rank {rank}] No episodes for topic: {topic_path}")
            continue

        topic_save = os.path.join(save_path, topic_name)
        os.makedirs(topic_save, exist_ok=True)

        for episode_index in episode_indices:
            if episode_index >= num_episodes:
                _log(
                    std_logger,
                    f"[Rank {rank}] topic{topic_idx} ep{episode_index} "
                    f"out of range (have {num_episodes}); skipping",
                )
                continue

            openloop_dataset.load_episode(episode_index)
            action_pred_chunks: List[np.ndarray] = []
            action_gt_chunks: List[np.ndarray] = []
            rot6d_pred_chunks: List[np.ndarray] = []
            rot6d_gt_chunks: List[np.ndarray] = []
            norm_pred_chunks: List[np.ndarray] = []
            norm_gt_chunks: List[np.ndarray] = []
            # Per-DOF validity (1=valid, 0=padded) aligned with the normalized
            # chunks; used to drop padded dims (dexterous gripper / vendor-absent
            # hand joints) that are NaN->0 filled in gt_action_norm.
            dof_mask_chunks: List[np.ndarray] = []

            gen_fn = getattr(
                model, "generate_flow_action_no_cache", model.generate_flow_action
            )

            def _accumulate(output, b, batch_on_device, frame_label):
                """Extract the ``b``-th sample of ``output`` (identical to the
                original single-frame logic with ``[0]`` replaced by ``[b]``),
                decode it and append to the per-episode chunk lists."""
                raw_pred = output["predict_action"][b]
                raw_gt = output["gt_action"][b]
                if raw_pred is None:
                    raw_pred = torch.zeros_like(raw_gt)

                raw_pred_norm = output.get("predict_action_norm")
                raw_gt_norm = output.get("gt_action_norm")
                if raw_pred_norm is not None:
                    raw_pred_norm = raw_pred_norm[b]
                if raw_gt_norm is not None:
                    raw_gt_norm = raw_gt_norm[b]
                if raw_pred_norm is None and raw_gt_norm is not None:
                    raw_pred_norm = torch.zeros_like(raw_gt_norm)

                if isinstance(raw_pred, torch.Tensor):
                    raw_pred = raw_pred.float().cpu().numpy()
                    raw_gt = raw_gt.float().cpu().numpy()
                if isinstance(raw_pred_norm, torch.Tensor):
                    raw_pred_norm = raw_pred_norm.float().cpu().numpy()
                if isinstance(raw_gt_norm, torch.Tensor):
                    raw_gt_norm = raw_gt_norm.float().cpu().numpy()

                # Per-DOF validity for this sample (1=valid). The dataset epilogue
                # sets gt_action_norm's padded dims to 0 and exposes the original
                # ~isnan mask here, so we use it to exclude those dims from L1.
                dof_mask_np = batch_on_device.get("dof_mask")
                if dof_mask_np is not None:
                    dof_mask_np = dof_mask_np[b]
                    if isinstance(dof_mask_np, torch.Tensor):
                        dof_mask_np = dof_mask_np.float().cpu().numpy()
                    dof_mask_np = np.asarray(dof_mask_np, dtype=np.float32)
                    if dof_mask_np.ndim == 1:
                        dof_mask_np = dof_mask_np[None, :]

                state_np = None
                if meta.delta_action:
                    state_dof = 26 if not meta.state_rpy else 20
                    state_np = _extract_state_for_decode(
                        batch_on_device,
                        state_dof,
                        idx=b,
                        normalizer_propri=normalizer_propri,
                    )
                    if state_np is None:
                        raise RuntimeError(
                            "meta.delta_action=True needs un-normalized state to "
                            "decode delta->abs, but the v2 batch exposes no "
                            "'unnorm_proprioception' / 'obs.agent_pos' / "
                            "'proprioception' (with normalizer_propri) "
                            f"(topic={topic_path}, ep={episode_index}, "
                            f"frame={frame_label}).\n"
                            f"  available batch keys: {sorted(batch_on_device.keys())}"
                        )

                pred_abs = decode_to_abs(raw_pred, state_np, meta)
                gt_abs = decode_to_abs(raw_gt, state_np, meta)
                # NaN-out abs dims whose raw source is padding (e.g. the gripper
                # slot for a dexterous hand) so they don't enter the abs L1.
                if dof_mask_np is not None:
                    abs_valid = abs_dim_validity(dof_mask_np, meta)
                    pred_abs[:, ~abs_valid] = np.nan
                    gt_abs[:, ~abs_valid] = np.nan
                action_pred_chunks.append(pred_abs)
                action_gt_chunks.append(gt_abs)

                rot6d_pred_chunks.append(decode_abs_rot6d(raw_pred, state_np, meta))
                rot6d_gt_chunks.append(decode_abs_rot6d(raw_gt, state_np, meta))

                if raw_pred_norm is not None and raw_gt_norm is not None:
                    norm_pred_chunks.append(raw_pred_norm)
                    norm_gt_chunks.append(raw_gt_norm)
                    dof_mask_chunks.append(
                        dof_mask_np
                        if dof_mask_np is not None
                        else np.ones_like(raw_gt_norm)
                    )

            starts = list(range(0, len(openloop_dataset), action_horizon))
            if dump_prompt and starts:
                # Diagnostic: dump the decoded prompt of this episode's first
                # frame so the text fed to each model can be diffed offline.
                _dump_prompt_text(
                    processor,
                    openloop_dataset[starts[0]],
                    save_path,
                    topic_name,
                    episode_index,
                    starts[0],
                    std_logger,
                )
            # Deterministic per-frame ODE-init noise so flow sampling is
            # reproducible AND identical regardless of --eval_batch_size
            # (frame N always gets the same noise row). base_seed ties it to
            # the manifest/config seed.
            base_seed = int(config.get("seed", 42))

            def _noise_for(frame_ids):
                rows = [
                    _frame_init_noise(
                        base_seed,
                        topic_name,
                        episode_index,
                        fi,
                        action_horizon,
                        meta.model_action_dim,
                    )
                    for fi in frame_ids
                ]
                return torch.stack(rows, dim=0)  # (len, H, D)

            if batch_size <= 1:
                # 原有单帧路径：每个 chunk 起始帧单独前向。
                for frame_idx in starts:
                    batch = openloop_dataset[frame_idx]
                    _remap_dataset_names_to_composite(
                        batch, end_effector_type, normalizer_action
                    )
                    batch_on_device = move_batch_to_device(batch, device)
                    output = gen_fn(
                        action_dim=meta.model_action_dim,
                        action_horizon=action_horizon,
                        init_noise=_noise_for([frame_idx]),
                        **batch_on_device,
                    )
                    _accumulate(output, 0, batch_on_device, frame_idx)
            else:
                # 批量路径：仅在同一 episode 内把多个 chunk 起始帧凑成一个前向。
                for g in range(0, len(starts), batch_size):
                    group = starts[g : g + batch_size]
                    batch = openloop_dataset.get_batch(group)
                    _remap_dataset_names_to_composite(
                        batch, end_effector_type, normalizer_action
                    )
                    batch_on_device = move_batch_to_device(batch, device)
                    output = gen_fn(
                        action_dim=meta.model_action_dim,
                        action_horizon=action_horizon,
                        init_noise=_noise_for(group),
                        **batch_on_device,
                    )
                    # Guard: the model must return one prediction per input
                    # sample (batch preserved on dim 0), otherwise per-sample
                    # [b] indexing below would silently misalign.
                    out_bs = output["predict_action"].shape[0]
                    if out_bs != len(group):
                        raise RuntimeError(
                            f"batched eval expected {len(group)} predictions "
                            f"but model returned batch {out_bs} (topic="
                            f"{topic_path}, ep={episode_index}, "
                            f"frames={group})"
                        )
                    for b, frame_idx in enumerate(group):
                        _accumulate(output, b, batch_on_device, frame_idx)

            if not action_pred_chunks:
                continue

            pred_full = np.concatenate(action_pred_chunks, axis=0)
            gt_full = np.concatenate(action_gt_chunks, axis=0)
            diff = np.abs(pred_full - gt_full)  # may contain NaN
            # nanmean: skip NaN slots (missing abs dims) cleanly.
            overall_l1 = float(np.nanmean(diff))
            per_dof_l1 = {}
            for layout in (abs_layout, abs_layout_fine):
                for dof_name, (s, e) in layout.items():
                    slot = diff[:, s:e]
                    per_dof_l1[dof_name] = (
                        float(np.nanmean(slot))
                        if np.any(~np.isnan(slot))
                        else float("nan")
                    )

            # 6D rotation L1, reported per-arm. 6D matrix entries are not
            # comparable in scale to xyz, so kept in their own namespace.
            rot6d_pred_full = np.concatenate(rot6d_pred_chunks, axis=0)
            rot6d_gt_full = np.concatenate(rot6d_gt_chunks, axis=0)
            diff_rot6d = np.abs(rot6d_pred_full - rot6d_gt_full)
            l1_loss_rot6d = {}
            for dof_name, (s, e) in ABS_ROT6D_LAYOUT.items():
                slot = diff_rot6d[:, s:e]
                l1_loss_rot6d[dof_name] = (
                    float(np.nanmean(slot)) if np.any(~np.isnan(slot)) else float("nan")
                )

            # Normalized-space L1 in raw model action dim (~[-1,1] per DOF),
            # broken down by component using _DOF_SLICE_CONFIG.
            l1_loss_norm: Dict[str, float] = {}
            # Per-hand valid-DOF count from the deployment-provided remap table,
            # filled from the dof_mask.
            hand_valid_dof: Dict[str, int] = {}
            if norm_pred_chunks and norm_gt_chunks:
                norm_pred_full = np.concatenate(norm_pred_chunks, axis=0)
                norm_gt_full = np.concatenate(norm_gt_chunks, axis=0)
                diff_norm = np.abs(norm_pred_full - norm_gt_full)
                # Drop padded/invalid DOF (dexterous gripper, vendor-absent hand
                # joints). gt_action_norm is NaN->0 filled there, so without this
                # they'd be scored as |pred - 0|. dof_mask: 1=valid, 0=padded.
                dof_mask_full = np.concatenate(dof_mask_chunks, axis=0)
                diff_norm[dof_mask_full == 0] = np.nan
                valid_any = np.any(dof_mask_full != 0, axis=0)  # (D_raw,) bool

                def _masked_mean(slot: np.ndarray) -> float:
                    return (
                        float(np.nanmean(slot))
                        if np.any(~np.isnan(slot))
                        else float("nan")
                    )

                l1_loss_norm["overall"] = _masked_mean(diff_norm)
                action_mode = "rpy" if meta.action_rpy else "so3"
                for comp, mode_map in _DOF_SLICE_CONFIG.items():
                    lo, hi = mode_map[action_mode]
                    if hi > diff_norm.shape[1]:
                        continue
                    if comp == "car_pose":
                        # car_pose shares slot with velocity_decomposed; skip
                        # the duplicate alias to keep keys unique.
                        continue
                    l1_loss_norm[comp] = _masked_mean(diff_norm[:, lo:hi])
                for hname, (lo, hi) in meta.hand_layout.items():
                    if hi <= valid_any.shape[0]:
                        hand_valid_dof[hname] = int(valid_any[lo:hi].sum())
                for comp, (lo, hi) in {
                    **meta.hand_layout,
                    **meta.hand_layout_fine,
                }.items():
                    if hi > diff_norm.shape[1]:
                        continue
                    slot = diff_norm[:, lo:hi]
                    l1_loss_norm[comp] = (
                        float(np.nanmean(slot))
                        if np.any(~np.isnan(slot))
                        else float("nan")
                    )

            if save_vis:
                arm_labels = list(get_abs_layout_fine(meta.abs_dim).keys())
                plot_pred = list(action_pred_chunks)
                plot_gt = list(action_gt_chunks)
                plot_diff = diff
                dim_labels = list(arm_labels)
                if (
                    meta.hand_layout_fine
                    and norm_pred_chunks
                    and len(norm_pred_chunks) == len(action_pred_chunks)
                ):
                    h_idx = [lo for (lo, _hi) in meta.hand_layout_fine.values()]
                    hand_diff = np.abs(
                        np.concatenate([c[:, h_idx] for c in norm_pred_chunks], 0)
                        - np.concatenate([c[:, h_idx] for c in norm_gt_chunks], 0)
                    )
                    if dof_mask_chunks:
                        hmask = np.concatenate(dof_mask_chunks, 0)[:, h_idx]
                        hand_diff[hmask == 0] = np.nan
                    plot_pred = [
                        np.concatenate([a, c[:, h_idx]], axis=1)
                        for a, c in zip(action_pred_chunks, norm_pred_chunks)
                    ]
                    plot_gt = [
                        np.concatenate([a, c[:, h_idx]], axis=1)
                        for a, c in zip(action_gt_chunks, norm_gt_chunks)
                    ]
                    plot_diff = np.concatenate([diff, hand_diff], axis=1)
                    dim_labels = arm_labels + _hand_joint_labels(
                        list(meta.hand_layout_fine.keys())
                    )
                plot_openloop(
                    action_pred_list=plot_pred,
                    action_gt_list=plot_gt,
                    l1_loss=plot_diff,
                    episode_index=episode_index,
                    save_path=topic_save,
                    dim_labels=dim_labels,
                    skip_all_nan=True,
                )
                if logger is not None and is_main_process:
                    img_path = os.path.join(topic_save, f"{episode_index}.png")
                    if os.path.isfile(img_path):
                        import wandb

                        logger.log(
                            {
                                f"openloop_vis/{topic_name}_ep{episode_index}": wandb.Image(
                                    img_path
                                )
                            },
                            step=global_step,
                        )

            _log(
                std_logger,
                f"[Rank {rank}] topic{topic_idx}-ep{episode_index}: "
                f"L1={overall_l1:.6f}",
            )

            all_results.append(
                (
                    topic_name,
                    episode_index,
                    overall_l1,
                    per_dof_l1,
                    l1_loss_rot6d,
                    l1_loss_norm,
                )
            )

            ep_metrics = {
                "topic_name": topic_name,
                "topic_path": topic_path,
                "episode_index": int(episode_index),
                "global_step": int(global_step),
                "model_type": meta.model_type,
                "abs_dim": int(meta.abs_dim),
                "end_effector_type": end_effector_type,
                "overall_l1": overall_l1,
                "l1_loss_per_dof": per_dof_l1,
                "l1_loss_rot6d": l1_loss_rot6d,
                "l1_loss_norm": l1_loss_norm,
                "hand_valid_dof": hand_valid_dof,
                "num_chunks": len(action_pred_chunks),
                "num_frames": int(pred_full.shape[0]),
            }
            with open(
                os.path.join(topic_save, f"metrics_ep{episode_index}.json"), "w"
            ) as f:
                json.dump(ep_metrics, f, indent=2, ensure_ascii=False)

    elapsed = time.perf_counter() - start_time
    if all_results:
        local_avg = float(np.mean([r[2] for r in all_results]))
        _log(
            std_logger,
            f"[Rank {rank}] openloop_val_loop done - {len(all_results)} (topic,ep), "
            f"avg L1={local_avg:.6f}, time={elapsed:.1f}s",
        )
    else:
        _log(
            std_logger,
            f"[Rank {rank}] openloop_val_loop done - 0 (topic,ep), "
            f"time={elapsed:.1f}s",
        )

    # Each rank dumps its own summary; main process aggregates later.
    os.makedirs(save_path, exist_ok=True)
    rank_summary = {
        "rank": int(rank),
        "global_step": int(global_step),
        "model_type": meta.model_type,
        "abs_dim": int(meta.abs_dim),
        "wall_time_sec": round(elapsed, 2),
        "num_episodes_evaluated": len(all_results),
        "episodes": [
            {
                "topic_name": name,
                "episode_index": int(ep_idx),
                "overall_l1": float(l1),
                "l1_loss_per_dof": {k: float(v) for k, v in dof.items()},
                "l1_loss_rot6d": {k: float(v) for k, v in rot6d.items()},
                "l1_loss_norm": {k: float(v) for k, v in norm.items()},
            }
            for (name, ep_idx, l1, dof, rot6d, norm) in all_results
        ],
    }
    rank_summary_path = os.path.join(save_path, f"rank_{rank}_summary.json")
    with open(rank_summary_path, "w") as f:
        json.dump(rank_summary, f, indent=2, ensure_ascii=False)
    _log(
        std_logger,
        f"[Rank {rank}] Saved rank summary to {rank_summary_path}",
        main_process_only=False,
    )


# ---------------------------------------------------------------------------
# OpenloopEvaluator — model lifecycle for one (or a series of) checkpoints
# ---------------------------------------------------------------------------


class OpenloopEvaluator:
    """Lightweight evaluator that builds the model from the dict config
    and loads checkpoints in-place.

    Supports qwen2_5, qwen3, and qwen3_5 model backends.

    Lifecycle::

        ev = OpenloopEvaluator(config, accelerator, abs_dim=14)
        for ckpt in ckpts_with_same_model_type:
            ev.load_checkpoint(<ckpt.safetensors>)
            ev.run(manifest_topics, global_step, save_path)
        ev.shutdown()    # before constructing a new evaluator for a
                         # different model_type
    """

    def __init__(
        self,
        config: Dict[str, Any],
        accelerator,
        *,
        dataset_config_path: str,
        instruction_overrides: Optional[Dict[str, Any]] = None,
        abs_dim: int = 14,
        logger=None,
        std_logger=None,
    ):
        self.config = config
        self.accelerator = accelerator
        self.abs_dim = abs_dim
        self.logger = logger
        # v2 text-processor param overrides (from the manifest instruction
        # policy) — pin instruction text deterministically across ckpts.
        self.instruction_overrides = instruction_overrides or {}

        if std_logger is None:
            std_logger = DistributedLogger("OpenloopEvaluator")
        self.std_logger = std_logger

        model_type = config.get("model_type", "qwen2_5")
        self.model_type = model_type
        self.adapter_cls = resolve_adapter_for_model(model_type)

        # Path to the external x2robot_dataset_v2 ``data.yml`` that drives the
        # openloop dataset pipeline (processors/globals/normalizer). This is
        # the one extra input dataset_v2 needs beyond the manifest (topics +
        # episodes) and the per-ckpt train config (model arch / dof_config);
        # v1 derived it from the train config's ``data`` section instead.
        if not dataset_config_path:
            raise ValueError(
                "OpenloopEvaluator (dataset_v2) requires a dataset_config_path "
                "(the v2 data.yml)."
            )
        self.dataset_config_path = dataset_config_path

        self._load_normalizer()
        self._load_processor()
        self._load_model()

        std_logger.log(
            f"OpenloopEvaluator ready: model_type={model_type}, "
            f"device={accelerator.device}, abs_dim={abs_dim}",
            main_process_only=True,
        )

    def _load_normalizer(self):
        if self.config.get("customized_action_statistic_dof", None):
            with open(self.config["customized_action_statistic_dof"], "r") as f:
                action_statistic_dof = json.load(f)
            self.std_logger.log(
                f"Loaded customized action_statistic_dof from "
                f"{self.config['customized_action_statistic_dof']}",
                level=logging.INFO,
                main_process_only=True,
            )
        else:
            action_statistic_dof = default_action_statistic_dof
            self.std_logger.log(
                "Loaded default action_statistic_dof",
                level=logging.INFO,
                main_process_only=True,
            )
        self._action_statistic_dof = action_statistic_dof
        min_key = self.config.get("min_key", "min")
        delta_key = self.config.get("delta_key", "delta")

        dataset_type = self.config.get("dataset_type") or (
            self.config.get("data", {}) or {}
        ).get("dataset_type")
        stats_file = self.config.get("customized_action_statistic_dof")
        if dataset_type == "x2robot_v2" and stats_file:
            base = {
                "stats_file": stats_file,
                "min_key": self.config.get("min_key", V2_DEFAULT_MIN_KEY),
                "delta_key": self.config.get("delta_key", V2_DEFAULT_DELTA_KEY),
                "agent_pos_config": self.config["agent_pos_config"],
            }
            self.normalizer_action, self.normalizer_propri, _ = (
                create_normalizers_from_v2_stats(
                    {**base, "dof_config": self.config["dof_config"]}
                )
            )
            if self.config.get("ar_dof_config", None) is not None:
                self.ar_normalizer_action, _, _ = create_normalizers_from_v2_stats(
                    {**base, "dof_config": self.config["ar_dof_config"]}
                )
            else:
                self.ar_normalizer_action = None
            return

        self.normalizer_action = Normalizer(
            action_statistic_dof,
            self.config["dof_config"],
            min_key=min_key,
            delta_key=delta_key,
        )
        self.normalizer_propri = Normalizer(
            action_statistic_dof,
            self.config["agent_pos_config"],
            min_key=min_key,
            delta_key=delta_key,
        )
        if self.config.get("ar_dof_config", None) is not None:
            self.ar_normalizer_action = Normalizer(
                action_statistic_dof,
                self.config["ar_dof_config"],
                min_key=min_key,
                delta_key=delta_key,
            )
        else:
            self.ar_normalizer_action = None

    def _load_processor(self):
        # Dict-config processor build.
        # ``normalizer`` is the AR-mode normalizer used for instruction-config
        # override (None when the ckpt has no ar_dof_config).
        processors_dict = load_wallx_processors(
            self.config,
            normalizer=self.ar_normalizer_action,
            action_statistic_dof=self._action_statistic_dof,
            device="cpu",
        )
        self.processor = processors_dict["processor"]
        self.tokenizer_mixin = processors_dict.get("tokenizer_mixin")

    def _load_model(self):
        # Build model from the dict config. The checkpoint weights themselves
        # are loaded later in load_checkpoint().
        ModelClass = self.adapter_cls.inference_model_class()
        ConfigClass = self.adapter_cls.config_class()
        self._ModelClass = ModelClass

        config_path = self.config["qwen_vl_act_config_path"]
        model_config = ConfigClass.from_pretrained(config_path)
        model_config.update_model_config(self.config)
        model_config._attn_implementation = "sdpa"
        if hasattr(model_config, "vision_config"):
            model_config.vision_config._attn_implementation = "flash_attention_2"
        self.model_config = model_config

        self.model = ModelClass(
            model_config,
            self.processor,
            self.tokenizer_mixin,
        )
        self.model.resize_token_embeddings(len(self.processor.tokenizer))
        # Register the (frozen) normalizers; checkpoint normalizer keys are
        # filtered out in load_checkpoint so these stay authoritative.
        self.model.set_normalizer(
            copy.deepcopy(self.normalizer_action),
            copy.deepcopy(self.normalizer_propri),
        )

        # Move to device, then selectively cast params:
        # keep layernorms / action_preprocessor in fp32, rest to bf16
        self.model = self.model.to(device=self.accelerator.device)
        self.std_logger.log(
            "调整部分模型参数为bfloat16（LayerNorm / action_preprocessor 保留 fp32）",
            main_process_only=True,
        )
        self.model.to_bfloat16_for_selected_params()
        self.std_logger.log(
            "调整部分模型参数为bfloat16完成",
            main_process_only=True,
        )

        # Prepare model for distributed evaluation
        self.model = self.accelerator.prepare_model(self.model, evaluation_mode=True)
        self.std_logger.log(
            f"Model loaded on {self.accelerator.device}, "
            f"dtype=bf16 (selected params in fp32), "
            f"model_type={self.config.get('model_type', 'qwen2_5')}",
            main_process_only=True,
        )

    # ---- ckpt swap ----
    def load_checkpoint(self, ckpt_path: str) -> None:
        if self.accelerator.distributed_type != DistributedType.FSDP:
            model = self.accelerator.unwrap_model(self.model)
        else:
            model = self.model

        self.std_logger.log(f"Loading checkpoint: {ckpt_path}", main_process_only=True)
        state_dict = load_file(ckpt_path)

        ModelClass = self._ModelClass
        # qwen3 lacks is_fused / convert_to_fused; treat as already fused.
        is_fused_fn = getattr(ModelClass, "is_fused", None)
        if is_fused_fn is not None and not is_fused_fn(state_dict):
            convert_fn = getattr(ModelClass, "convert_to_fused", None)
            if convert_fn is None:
                raise RuntimeError(
                    f"{ModelClass.__name__}.is_fused returned False but no "
                    f"convert_to_fused method is defined."
                )
            self.std_logger.log(
                "Converting non-fused weights to fused", main_process_only=True
            )
            state_dict = convert_fn(state_dict)

        # Filter out normalizer keys (we use our own normalizer)
        filtered_state_dict = {
            k: v
            for k, v in state_dict.items()
            if not k.startswith("action_preprocessor.normalizer")
        }
        err = model.load_state_dict(filtered_state_dict, strict=False)
        self.std_logger.log(f"Checkpoint load result: {err}", main_process_only=True)

    # ---- run one ckpt against a manifest ----
    def run(
        self,
        manifest_topics: List[Dict[str, Any]],
        global_step: int,
        save_path: str,
        *,
        action_horizon: Optional[int] = None,
        save_vis: bool = False,
        batch_size: int = 1,
        dump_prompt: bool = False,
        meta_overrides: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.model.eval()
        if self.accelerator.distributed_type != DistributedType.FSDP:
            model = self.accelerator.unwrap_model(self.model)
        else:
            model = self.model

        meta = ModelMeta.from_config(
            self.config,
            abs_dim=self.abs_dim,
            overrides=meta_overrides,
        )
        self.std_logger.log(
            f"ModelMeta resolved: delta={meta.delta_action}, "
            f"action_rpy={meta.action_rpy}, state_rpy={meta.state_rpy}, "
            f"model_action_dim={meta.model_action_dim}",
            main_process_only=True,
        )
        if action_horizon is None:
            action_horizon = int(
                self.config.get("data", {}).get("action_horizon_flow", 32)
            )

        openloop_val_loop(
            model=model,
            config=self.config,
            model_config=self.model_config,
            processor=self.processor,
            normalizer_action=self.normalizer_action,
            normalizer_propri=self.normalizer_propri,
            meta=meta,
            manifest_topics=manifest_topics,
            action_horizon=action_horizon,
            global_step=global_step,
            save_path=save_path,
            device=self.accelerator.device,
            rank=self.accelerator.process_index,
            world_size=self.accelerator.num_processes,
            is_main_process=self.accelerator.is_main_process,
            dataset_config_path=self.dataset_config_path,
            tokenizer_mixin=self.tokenizer_mixin,
            instruction_overrides=self.instruction_overrides,
            save_vis=save_vis,
            batch_size=batch_size,
            dump_prompt=dump_prompt,
            logger=self.logger,
            std_logger=self.std_logger,
        )

    # ---- explicit destroy so caller can free GPU before rebuilding ----
    def shutdown(self) -> None:
        del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Cross-rank / cross-ckpt aggregation
# ---------------------------------------------------------------------------


def aggregate_rank_summaries(step_save_dir: str) -> Optional[Dict[str, Any]]:
    """
    Merge rank_*_summary.json under one ckpt-step dir into summary.json.
    """
    if not os.path.isdir(step_save_dir):
        return None

    episodes: List[Dict[str, Any]] = []
    max_wall = 0.0
    model_type = None
    abs_dim = None
    global_step = None
    for fname in sorted(os.listdir(step_save_dir)):
        if not (fname.startswith("rank_") and fname.endswith("_summary.json")):
            continue
        fpath = os.path.join(step_save_dir, fname)
        # Long-running multi-ckpt eval: tolerate a single corrupt / half-written
        # rank summary (disk full, OOM mid-write, concurrent race) so the final
        # aggregation still succeeds for the surviving ranks.
        try:
            with open(fpath, "r") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            print(f"[aggregate] WARN: failed to read {fpath}: {e}")
            continue
        max_wall = max(max_wall, data.get("wall_time_sec", 0.0))
        model_type = model_type or data.get("model_type")
        abs_dim = abs_dim or data.get("abs_dim")
        global_step = data.get("global_step", global_step)
        episodes.extend(data.get("episodes", []))

    if not episodes:
        return None

    overall_l1 = float(np.mean([e["overall_l1"] for e in episodes]))

    # Per-key aggregate: average over all episodes that have a non-NaN value.
    def _agg(dict_key: str) -> Dict[str, float]:
        acc: Dict[str, List[float]] = {}
        for e in episodes:
            for k, v in e.get(dict_key, {}).items():
                if not (isinstance(v, float) and np.isnan(v)):
                    acc.setdefault(k, []).append(float(v))
        return {k: float(np.mean(vs)) for k, vs in acc.items()}

    overall_per_dof = _agg("l1_loss_per_dof")
    overall_rot6d = _agg("l1_loss_rot6d")
    overall_norm = _agg("l1_loss_norm")

    episodes.sort(key=lambda e: e.get("overall_l1", float("inf")))
    summary = {
        "global_step": global_step,
        "model_type": model_type,
        "abs_dim": abs_dim,
        "wall_time_sec": round(max_wall, 2),
        "num_episodes": len(episodes),
        "overall_l1": overall_l1,
        "overall_l1_per_dof": overall_per_dof,
        "overall_l1_rot6d": overall_rot6d,
        "overall_l1_norm": overall_norm,
        "episodes_sorted": episodes,
    }
    out_path = os.path.join(step_save_dir, "summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(
        f"[aggregate] step={global_step}: overall_l1={overall_l1:.6f} "
        f"({len(episodes)} eps) -> {out_path}"
    )
    return summary


def write_summary_csv(save_root: str) -> None:
    """Scan <save_root>/vis_openloop/*_steps/summary.json -> openloop_summary.{csv,json}.

    CSV is long-format: one row per (ckpt step × topic × episode). Convenient
    for plotting scaling curves in pandas/seaborn/matplotlib.
    """
    base = os.path.join(save_root, "vis_openloop")
    if not os.path.isdir(base):
        print(f"[openloop_summary] no vis_openloop under {save_root}")
        return

    rows: List[Dict[str, Any]] = []
    per_ckpt: List[Dict[str, Any]] = []
    for entry in sorted(os.listdir(base)):
        step_dir = os.path.join(base, entry)
        summary_path = os.path.join(step_dir, "summary.json")
        if not os.path.isfile(summary_path):
            continue
        with open(summary_path, "r") as f:
            s = json.load(f)
        per_ckpt.append(
            {
                "step_dir": entry,
                "global_step": s.get("global_step"),
                "model_type": s.get("model_type"),
                "abs_dim": s.get("abs_dim"),
                "num_episodes": s.get("num_episodes"),
                "overall_l1": s.get("overall_l1"),
                "overall_l1_per_dof": s.get("overall_l1_per_dof", {}),
                "overall_l1_rot6d": s.get("overall_l1_rot6d", {}),
                "overall_l1_norm": s.get("overall_l1_norm", {}),
            }
        )
        for ep in s.get("episodes_sorted", []):
            row = {
                "step_dir": entry,
                "global_step": s.get("global_step"),
                "model_type": s.get("model_type"),
                "topic_name": ep.get("topic_name"),
                "episode_index": ep.get("episode_index"),
                "overall_l1": ep.get("overall_l1"),
            }
            for k, v in ep.get("l1_loss_per_dof", {}).items():
                row[f"l1_{k}"] = v
            for k, v in ep.get("l1_loss_rot6d", {}).items():
                row[f"l1_6d_{k}"] = v
            for k, v in ep.get("l1_loss_norm", {}).items():
                row[f"l1_norm_{k}"] = v
            rows.append(row)

    # CSV: union of all keys, stable column order.
    fixed_cols = [
        "step_dir",
        "global_step",
        "model_type",
        "topic_name",
        "episode_index",
        "overall_l1",
    ]
    extra = sorted({k for r in rows for k in r if k not in fixed_cols})
    cols = fixed_cols + extra

    csv_path = os.path.join(save_root, "openloop_summary.csv")
    with open(csv_path, "w") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(
                ",".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + "\n"
            )

    json_path = os.path.join(save_root, "openloop_summary.json")
    with open(json_path, "w") as f:
        json.dump({"per_ckpt": per_ckpt, "rows": rows}, f, indent=2, ensure_ascii=False)

    print(
        f"[openloop_summary] {len(per_ckpt)} ckpt(s), {len(rows)} row(s) -> "
        f"{csv_path}"
    )
