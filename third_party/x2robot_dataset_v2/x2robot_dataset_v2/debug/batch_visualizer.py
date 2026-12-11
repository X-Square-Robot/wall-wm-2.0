"""Generate HTML reports for sampled X2RobotDataset batches."""

from __future__ import annotations

import copy
import html
import json
import math
import os
import time
from itertools import islice
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw


_RUNTIME_KEYS = {
    "_decoder",
    "_config",
    "_episode",
    "_rng",
    "_window_strategy",
}

_DEFAULT_ACTION_TOKENIZER_TYPE = "fast"
_DEFAULT_ACTION_TOKENIZER_PATH = "models/fast"


def visualize_dataset_batches(
    data_config: str,
    num_batches: int,
    *,
    output_root: Optional[str] = None,
    split: str = "train",
    is_train: bool = False,
) -> Path:
    """Sample dataset batches and write an HTML inspection report.

    Parameters
    ----------
    data_config:
        Dataset YAML path.
    num_batches:
        Number of sampler batches to inspect.
    output_root:
        Optional parent directory.  Defaults to ``dataset_batch_debug`` in the
        current working directory.
    split:
        Dataset split passed to :meth:`X2RobotDataset.from_config`.
    is_train:
        Whether to enable training-time sample processors.  Defaults to
        ``False`` so the report is stable across runs.
    """
    if num_batches <= 0:
        raise ValueError(f"num_batches must be positive, got {num_batches}")

    _log_progress("importing dataset runtime")
    from x2robot_dataset_v2.datasets.x2robot_dataset import X2RobotDataset

    _log_progress(f"building dataset from {data_config}")
    dataset, sampler = X2RobotDataset.from_config(
        data_config,
        split=split,
        is_train=is_train,
    )
    _maybe_inject_default_action_tokenizer(dataset)
    batch_size = int(getattr(sampler, "batch_size", getattr(dataset, "batch_size", 1)))
    out_dir = _default_output_dir(data_config, output_root)
    out_dir.mkdir(parents=True, exist_ok=False)
    _log_progress(f"dataset ready; batch_size={batch_size}; output={out_dir}")

    report: Dict[str, Any] = {
        "data_config": os.path.abspath(data_config),
        "num_batches_requested": int(num_batches),
        "batch_size": batch_size,
        "split": split,
        "is_train": bool(is_train),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "batches": [],
        "warnings": [],
    }

    batch_sampler_factory = getattr(sampler, "as_batch_sampler", None)
    batch_index_iter = (
        iter(batch_sampler_factory())
        if callable(batch_sampler_factory)
        else None
    )
    index_iter = iter(sampler) if batch_index_iter is None else None
    for batch_idx in range(num_batches):
        _log_progress(f"sampling batch {batch_idx + 1}/{num_batches}")
        if batch_index_iter is not None:
            try:
                indices = list(next(batch_index_iter))
            except StopIteration:
                indices = []
        else:
            assert index_iter is not None
            indices = list(islice(index_iter, batch_size))
        if not indices:
            report["warnings"].append(
                f"Sampler exhausted before batch {batch_idx}; stopping early."
            )
            break
        batch_dir = out_dir / f"batch_{batch_idx:03d}"
        batch_dir.mkdir()
        batch_record = _process_one_batch(
            dataset,
            indices,
            batch_idx=batch_idx,
            batch_dir=batch_dir,
        )
        report["batches"].append(batch_record)
        _log_progress(f"finished batch {batch_idx + 1}/{num_batches}")

    (out_dir / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "index.html").write_text(_render_index_html(report), encoding="utf-8")
    _log_progress(f"report written to {out_dir / 'index.html'}")
    return out_dir / "index.html"


def _log_progress(message: str) -> None:
    print(f"[dataset-batch-debug] {message}", flush=True)


class _FastActionTokenizerAdapter:
    """Adapter from FAST processor ids to Wall-X action token strings."""

    needs_action_crop = False

    def __init__(self, processor: Any) -> None:
        self.processor = processor
        self.vocab_size = int(getattr(processor, "vocab_size"))

    def encode_to_tokens(
        self,
        actions: Any,
        dof_mask: Any = None,
        obs_state: Any = None,
        **kwargs: Any,
    ) -> List[List[str]]:
        if isinstance(actions, torch.Tensor):
            actions_np = actions.detach().cpu().numpy()
        elif isinstance(actions, np.ndarray):
            actions_np = actions
        else:
            actions_np = np.asarray([
                a.detach().cpu().numpy() if isinstance(a, torch.Tensor) else np.asarray(a)
                for a in actions
            ])
        token_ids = self.processor(actions_np)
        return [
            [f"<|action_token_{int(idx)}|>" for idx in sample_tokens]
            for sample_tokens in token_ids
        ]


def _maybe_inject_default_action_tokenizer(dataset: Any) -> None:
    epilogue = getattr(dataset, "epilogue", None)
    if epilogue is None:
        return
    if getattr(epilogue, "action_tokenizer", None) is not None:
        return
    if int(getattr(epilogue, "action_horizon_ar", 0) or 0) <= 0:
        return

    tokenizer_type = str(
        getattr(epilogue, "params", {}).get(
            "action_tokenizer_type",
            _DEFAULT_ACTION_TOKENIZER_TYPE,
        )
    )
    tokenizer_path = str(
        getattr(epilogue, "params", {}).get(
            "action_tokenizer_path",
            _DEFAULT_ACTION_TOKENIZER_PATH,
        )
    )
    if tokenizer_type != "fast":
        _log_progress(
            f"skip default action tokenizer injection: unsupported type={tokenizer_type!r}"
        )
        return
    if not os.path.isdir(tokenizer_path):
        _log_progress(
            f"skip default action tokenizer injection: path does not exist: {tokenizer_path}"
        )
        return

    _log_progress(f"loading default FAST action tokenizer from {tokenizer_path}")
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(
        tokenizer_path,
        trust_remote_code=True,
    )
    adapter = _FastActionTokenizerAdapter(processor)
    epilogue.action_tokenizer = adapter
    epilogue.params.setdefault("action_tokenizer_type", tokenizer_type)
    epilogue.params.setdefault("action_tokenizer_path", tokenizer_path)

    tokenizer = getattr(epilogue, "tokenizer", None)
    if tokenizer is not None:
        action_tokens = [
            f"<|action_token_{idx}|>" for idx in range(adapter.vocab_size)
        ]
        tokenizer.add_tokens(action_tokens, special_tokens=True)
        _log_progress(
            f"registered {adapter.vocab_size} FAST action tokens with text tokenizer"
        )


def _default_output_dir(data_config: str, output_root: Optional[str]) -> Path:
    root = Path(output_root or "dataset_batch_debug")
    stem = Path(data_config).stem
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return root / f"{stem}-{stamp}"


def _process_one_batch(
    dataset: Any,
    indices: Sequence[int],
    *,
    batch_idx: int,
    batch_dir: Path,
) -> Dict[str, Any]:
    samples: List[Dict[str, Any]] = []
    sample_errors: List[Dict[str, Any]] = []
    for row, idx in enumerate(indices):
        try:
            samples.append(dataset[int(idx)])
        except Exception as exc:  # pragma: no cover - exercised on bad data
            sample_errors.append({
                "row": row,
                "tagged_idx": int(idx),
                "error": repr(exc),
            })

    record: Dict[str, Any] = {
        "batch_idx": int(batch_idx),
        "indices": [int(v) for v in indices],
        "sample_count": len(samples),
        "sample_errors": sample_errors,
        "samples": [],
        "pre_fields": {},
        "post_fields": {},
        "post_errors": [],
        "warnings": [],
    }
    if not samples:
        record["post_errors"].append("No samples loaded for this batch.")
        _write_json(batch_dir / "summary.json", record)
        return record

    try:
        from x2robot_dataset_v2.datasets.x2robot_dataset import (
            _attach_compact_key_indices,
            _collate_nested,
        )

        pre_batch = _collate_nested(samples)
        _attach_compact_key_indices(pre_batch, samples)
    except Exception as exc:
        record["post_errors"].append(f"pre-epilogue collate failed: {exc!r}")
        _write_json(batch_dir / "summary.json", record)
        return record

    record["pre_fields"] = summarize_mapping(pre_batch)
    image_paths = _write_sample_image_grids(pre_batch, batch_dir)
    action_paths = _write_sample_action_plots(pre_batch, batch_dir, len(samples))

    post_batch: Dict[str, Any]
    try:
        post_batch = _prepare_epilogue_batch(pre_batch)
        if dataset.epilogue is not None:
            post_batch = dataset.epilogue.process_batch(post_batch)
        _run_generators(dataset, post_batch, len(samples))
        record["post_fields"] = summarize_mapping(post_batch)
        record["warnings"].extend(_detect_post_warnings(pre_batch, post_batch))
        record["post_errors"].extend(_detect_post_errors(pre_batch, post_batch))
    except Exception as exc:
        post_batch = {}
        record["post_errors"].append(f"post-epilogue processing failed: {exc!r}")

    token_rows = _build_token_rows(post_batch, getattr(dataset.epilogue, "tokenizer", None))
    for row in range(len(samples)):
        sample_record = _sample_record(pre_batch, row)
        if row < len(image_paths):
            sample_record["image_grid"] = image_paths[row]
        if row < len(action_paths) and action_paths[row]:
            sample_record.update(action_paths[row])
        if row < len(token_rows):
            sample_record["tokens"] = token_rows[row]
        record["samples"].append(sample_record)

    _write_json(batch_dir / "summary.json", record)
    (batch_dir / "batch.html").write_text(
        _render_batch_html(record),
        encoding="utf-8",
    )
    return record


def _prepare_epilogue_batch(pre_batch: Dict[str, Any]) -> Dict[str, Any]:
    kept = {k: v for k, v in pre_batch.items() if k not in _RUNTIME_KEYS}
    return copy.deepcopy(kept)


def _run_generators(
    dataset: X2RobotDataset,
    batch: Dict[str, Any],
    sample_count: int,
) -> None:
    generators = getattr(dataset, "generators", [])
    if not generators:
        return
    ref = batch.get(generators[0].requires_key)
    if ref is not None and hasattr(ref, "shape"):
        seed = int(torch.sum(ref[:, 0].float()).item() * 1e6) & 0x7FFFFFFF
        torch.manual_seed(seed)
    for gen in generators:
        if gen.requires_key and gen.requires_key not in batch:
            continue
        if gen.output_key in batch:
            continue
        ref = batch.get(gen.requires_key)
        if ref is not None and hasattr(ref, "shape"):
            bs, device = ref.shape[0], ref.device
        else:
            bs, device = sample_count, torch.device("cpu")
        batch[gen.output_key] = gen(bs, device=device)


def _detect_post_warnings(
    pre_batch: Dict[str, Any],
    post_batch: Dict[str, Any],
) -> List[str]:
    warnings: List[str] = []
    texts = list(pre_batch.get("prefix_text", [])) + list(pre_batch.get("postfix_text", []))
    if any(isinstance(t, str) and "<|action_ar|>" in t for t in texts):
        labels = post_batch.get("labels")
        valid = int((labels != -100).sum().item()) if isinstance(labels, torch.Tensor) else 0
        if valid == 0:
            warnings.append(
                "<|action_ar|> appeared before epilogue, but no valid label tokens "
                "were produced. Standalone config may be missing an action tokenizer."
            )
    return warnings


def _detect_post_errors(
    pre_batch: Dict[str, Any],
    post_batch: Dict[str, Any],
) -> List[str]:
    errors: List[str] = []
    if (
        _image_observations_have_history(pre_batch.get("image_observations"))
        and "pixel_values_history" not in post_batch
    ):
        errors.append(
            "image_observations contains history frames, but post-epilogue has no "
            "pixel_values_history. Set epilogue.params.enable_image_history=true "
            "when window.history_length > 0."
        )
    return errors


def _image_observations_have_history(raw: Any) -> bool:
    if raw is None:
        return False
    for sample in raw:
        if not isinstance(sample, (list, tuple)):
            continue
        for cam_frames in sample:
            if isinstance(cam_frames, (list, tuple)) and len(cam_frames) > 1:
                return True
    return False


def summarize_mapping(mapping: Dict[str, Any]) -> Dict[str, Any]:
    return {str(k): summarize_value(v) for k, v in sorted(mapping.items(), key=lambda x: str(x[0]))}


def summarize_value(value: Any) -> Dict[str, Any]:
    if isinstance(value, torch.Tensor):
        return _summarize_array_like(value.detach().cpu(), str(value.dtype))
    if isinstance(value, np.ndarray):
        return _summarize_array_like(value, str(value.dtype))
    if isinstance(value, Image.Image):
        return {"type": "PIL.Image", "size": list(value.size), "mode": value.mode}
    if isinstance(value, dict):
        return {
            "type": "dict",
            "len": len(value),
            "keys": [str(k) for k in list(value.keys())[:20]],
        }
    if isinstance(value, (list, tuple)):
        return _summarize_sequence(value)
    if isinstance(value, str):
        return {"type": "str", "len": len(value), "preview": value[:240]}
    if isinstance(value, (int, float, bool)) or value is None:
        return {"type": type(value).__name__, "value": value}
    return {"type": type(value).__name__, "repr": repr(value)[:240]}


def _summarize_array_like(value: Any, dtype: str) -> Dict[str, Any]:
    shape = list(value.shape)
    out: Dict[str, Any] = {
        "type": "tensor" if isinstance(value, torch.Tensor) else "ndarray",
        "shape": shape,
        "dtype": dtype,
    }
    if value.numel() == 0 if isinstance(value, torch.Tensor) else value.size == 0:
        return out
    arr = value.float().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
    if np.issubdtype(arr.dtype, np.number):
        finite = arr[np.isfinite(arr)]
        out["nan_count"] = int(np.isnan(arr).sum()) if np.issubdtype(arr.dtype, np.floating) else 0
        if finite.size:
            out["min"] = float(np.min(finite))
            out["max"] = float(np.max(finite))
            out["mean"] = float(np.mean(finite))
    return out


def _summarize_sequence(value: Sequence[Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"type": type(value).__name__, "len": len(value)}
    if not value:
        return out
    out["first"] = summarize_value(value[0])
    if all(isinstance(v, str) for v in value[: min(len(value), 8)]):
        out["preview"] = [str(v)[:160] for v in value[:8]]
    return out


def _write_sample_image_grids(pre_batch: Dict[str, Any], batch_dir: Path) -> List[str]:
    raw = pre_batch.get("image_observations")
    if not isinstance(raw, list):
        return []
    image_dir = batch_dir / "images"
    image_dir.mkdir(exist_ok=True)
    paths: List[str] = []
    for sample_idx, sample in enumerate(raw):
        if not isinstance(sample, (list, tuple)):
            paths.append("")
            continue
        image = _make_sample_grid(sample, sample_idx)
        rel = f"images/sample_{sample_idx:03d}.jpg"
        image.save(batch_dir / rel, quality=90)
        paths.append(rel)
    return paths


def _write_sample_action_plots(
    pre_batch: Dict[str, Any],
    batch_dir: Path,
    sample_count: int,
) -> List[Dict[str, str]]:
    action = pre_batch.get("action")
    unnorm_action = pre_batch.get("unnorm_action")
    if action is None and unnorm_action is None:
        return [{} for _ in range(sample_count)]

    action_np = _to_numpy(action)
    unnorm_np = _to_numpy(unnorm_action)
    n_action = 0
    for arr in (action_np, unnorm_np):
        if arr is not None and arr.ndim >= 2:
            n_action = int(arr.shape[0])
            break
    if n_action <= 0:
        return [{} for _ in range(sample_count)]

    rows = _compact_rows(pre_batch.get("_action_sample_indices"), n_action, sample_count)
    out: List[Dict[str, str]] = [{} for _ in range(sample_count)]
    action_dir = batch_dir / "actions"
    action_dir.mkdir(exist_ok=True)
    for compact_idx, sample_row in enumerate(rows):
        if sample_row < 0 or sample_row >= sample_count:
            continue
        norm_sample = action_np[compact_idx] if action_np is not None and compact_idx < action_np.shape[0] else None
        unnorm_sample = (
            unnorm_np[compact_idx]
            if unnorm_np is not None and compact_idx < unnorm_np.shape[0]
            else None
        )
        plot_rel = f"actions/sample_{sample_row:03d}_action.png"
        csv_rel = f"actions/sample_{sample_row:03d}_action.csv"
        _save_action_plot(
            norm_sample,
            unnorm_sample,
            sample_row,
            batch_dir / plot_rel,
        )
        _write_action_csv(norm_sample, unnorm_sample, batch_dir / csv_rel)
        out[sample_row] = {"action_plot": plot_rel, "action_csv": csv_rel}
    return out


def _to_numpy(value: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return value
    return None


def _compact_rows(index_value: Any, n_rows: int, sample_count: int) -> List[int]:
    if index_value is None:
        return list(range(min(n_rows, sample_count)))
    if isinstance(index_value, torch.Tensor):
        values = index_value.detach().cpu().tolist()
    elif isinstance(index_value, np.ndarray):
        values = index_value.tolist()
    else:
        values = list(index_value)
    return [int(v) for v in values[:n_rows]]


def _save_action_plot(
    normalized: Optional[np.ndarray],
    denormalized: Optional[np.ndarray],
    sample_idx: int,
    output_path: Path,
) -> None:
    arrays = [
        ("normalized action", normalized, (-1.0, 1.0)),
        ("denormalized action", denormalized, None),
    ]
    arrays = [(name, _ensure_2d_action(arr), fixed) for name, arr, fixed in arrays]
    arrays = [(name, arr, fixed) for name, arr, fixed in arrays if arr is not None]
    if not arrays:
        Image.new("RGB", (640, 80), "white").save(output_path)
        return

    try:
        os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        image = _make_action_plot_fallback(normalized, denormalized, sample_idx)
        image.save(output_path)
        return

    dims = max(int(arr.shape[1]) for _, arr, _ in arrays)
    ncols = len(arrays)
    fig_h = max(2.0 * dims, 6.0)
    fig_w = 8.0 * ncols
    fig, axes = plt.subplots(
        dims,
        ncols,
        figsize=(fig_w, fig_h),
        squeeze=False,
        sharex="col",
    )
    fig.suptitle(f"Sample {sample_idx} Action", fontsize=16)

    for col, (name, arr, fixed_range) in enumerate(arrays):
        timesteps = np.arange(arr.shape[0])
        for dim in range(dims):
            ax = axes[dim][col]
            ax.grid(True, alpha=0.35)
            ax.set_ylabel(f"d{dim}")
            if dim == 0:
                ax.set_title(name)
            if dim == dims - 1:
                ax.set_xlabel("timestep")
            if dim >= arr.shape[1]:
                ax.text(0.5, 0.5, "missing", transform=ax.transAxes, ha="center")
                continue

            values = arr[:, dim].astype(float)
            ax.plot(
                timesteps,
                values,
                marker="o",
                markersize=3,
                linewidth=1.4,
                color="#1f77b4",
                label=f"d{dim}",
            )
            finite = values[np.isfinite(values)]
            if fixed_range is not None:
                ax.set_ylim(fixed_range[0] - 0.05, fixed_range[1] + 0.05)
            elif finite.size > 0:
                vmin = float(np.min(finite))
                vmax = float(np.max(finite))
                if abs(vmax - vmin) < 1e-8:
                    pad = max(abs(vmax) * 0.1, 1.0)
                else:
                    pad = (vmax - vmin) * 0.12
                ax.set_ylim(vmin - pad, vmax + pad)
            ax.tick_params(axis="both", labelsize=8)

    fig.tight_layout(rect=[0, 0.01, 1, 0.98])
    fig.savefig(output_path, dpi=130)
    plt.close(fig)


def _write_action_csv(
    normalized: Optional[np.ndarray],
    denormalized: Optional[np.ndarray],
    output_path: Path,
) -> None:
    norm = _ensure_2d_action(normalized)
    denorm = _ensure_2d_action(denormalized)
    horizon = max(
        [arr.shape[0] for arr in (norm, denorm) if arr is not None],
        default=0,
    )
    dims = max(
        [arr.shape[1] for arr in (norm, denorm) if arr is not None],
        default=0,
    )
    lines = ["timestep," + ",".join(
        [f"normalized_d{d}" for d in range(dims)]
        + [f"denormalized_d{d}" for d in range(dims)]
    )]
    for t in range(horizon):
        row: List[str] = [str(t)]
        for arr in (norm, denorm):
            for dim in range(dims):
                if arr is None or t >= arr.shape[0] or dim >= arr.shape[1]:
                    row.append("")
                    continue
                value = arr[t, dim]
                row.append("" if not np.isfinite(value) else f"{float(value):.8g}")
        lines.append(",".join(row))
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_action_plot_fallback(
    normalized: Optional[np.ndarray],
    denormalized: Optional[np.ndarray],
    sample_idx: int,
) -> Image.Image:
    arrays = [
        ("normalized action", normalized, (-1.0, 1.0)),
        ("denormalized action", denormalized, None),
    ]
    arrays = [(name, _ensure_2d_action(arr), fixed) for name, arr, fixed in arrays]
    arrays = [(name, arr, fixed) for name, arr, fixed in arrays if arr is not None]
    if not arrays:
        return Image.new("RGB", (640, 80), "white")

    dims = max(int(arr.shape[1]) for _, arr, _ in arrays)
    horizon = max(int(arr.shape[0]) for _, arr, _ in arrays)
    label_w = 46
    plot_w = max(520, min(1100, horizon * 22))
    row_h = 32
    title_h = 28
    gap = 14
    margin = 10
    panel_h = title_h + dims * row_h
    width = label_w + plot_w + margin * 2
    height = margin + len(arrays) * panel_h + (len(arrays) - 1) * gap + margin
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)

    y = margin
    for name, arr, fixed_range in arrays:
        draw.text((margin, y), f"sample {sample_idx} - {name}", fill=(20, 20, 20))
        y += title_h
        for dim in range(dims):
            row_top = y + dim * row_h
            draw.text((margin, row_top + 8), f"d{dim}", fill=(80, 80, 80))
            plot_x = margin + label_w
            mid_y = row_top + row_h // 2
            draw.line((plot_x, mid_y, plot_x + plot_w, mid_y), fill=(228, 232, 238))
            draw.rectangle(
                (plot_x, row_top + 2, plot_x + plot_w, row_top + row_h - 3),
                outline=(220, 224, 230),
            )
            if dim >= arr.shape[1]:
                continue
            _draw_action_series(
                draw,
                arr[:, dim].astype(float),
                x0=plot_x,
                y0=row_top + 3,
                width=plot_w,
                height=row_h - 6,
                fixed_range=fixed_range,
            )
        y += dims * row_h + gap
    return canvas


def _ensure_2d_action(value: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if value is None:
        return None
    arr = np.asarray(value)
    if arr.size == 0:
        return None
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim > 2:
        arr = arr.reshape(arr.shape[0], -1)
    return arr


def _draw_action_series(
    draw: ImageDraw.ImageDraw,
    values: np.ndarray,
    *,
    x0: int,
    y0: int,
    width: int,
    height: int,
    fixed_range: Optional[Tuple[float, float]],
) -> None:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return
    if fixed_range is None:
        vmin = float(np.min(finite))
        vmax = float(np.max(finite))
        if abs(vmax - vmin) < 1e-8:
            pad = max(abs(vmax) * 0.1, 1.0)
            vmin -= pad
            vmax += pad
    else:
        vmin, vmax = fixed_range
    denom = max(vmax - vmin, 1e-8)
    points: List[Tuple[int, int]] = []
    n = int(values.shape[0])
    for i, value in enumerate(values):
        if not np.isfinite(value):
            if len(points) >= 2:
                draw.line(points, fill=(32, 101, 209), width=2)
            points = []
            continue
        x = x0 + int(round(i * width / max(n - 1, 1)))
        clipped = min(max(float(value), vmin), vmax)
        y = y0 + height - int(round((clipped - vmin) / denom * height))
        points.append((x, y))
    if len(points) >= 2:
        draw.line(points, fill=(32, 101, 209), width=2)
    elif len(points) == 1:
        x, y = points[0]
        draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=(32, 101, 209))


def _make_sample_grid(sample: Sequence[Any], sample_idx: int) -> Image.Image:
    thumbs: List[Tuple[str, Image.Image]] = []
    for cam_idx, cam_frames in enumerate(sample):
        frames = cam_frames if isinstance(cam_frames, (list, tuple)) else [cam_frames]
        for frame_idx, frame in enumerate(frames):
            if not isinstance(frame, Image.Image):
                continue
            label = f"s{sample_idx} cam{cam_idx} "
            label += "current" if frame_idx == len(frames) - 1 else f"hist{frame_idx}"
            thumbs.append((label, frame.copy()))
    if not thumbs:
        return Image.new("RGB", (320, 80), "white")

    thumb_w, thumb_h, label_h, gap = 160, 120, 22, 8
    cols = min(4, len(thumbs))
    rows = int(math.ceil(len(thumbs) / cols))
    canvas = Image.new(
        "RGB",
        (cols * thumb_w + (cols + 1) * gap, rows * (thumb_h + label_h) + (rows + 1) * gap),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    for i, (label, img) in enumerate(thumbs):
        row, col = divmod(i, cols)
        x = gap + col * (thumb_w + gap)
        y = gap + row * (thumb_h + label_h + gap)
        img.thumbnail((thumb_w, thumb_h))
        canvas.paste(img.convert("RGB"), (x, y + label_h))
        draw.text((x, y), label, fill=(20, 20, 20))
    return canvas


def _sample_record(pre_batch: Dict[str, Any], row: int) -> Dict[str, Any]:
    record: Dict[str, Any] = {"row": int(row)}
    for key in (
        "uid",
        "dataset_name",
        "frame",
        "frame_idx",
        "_source_name",
        "_source_type",
        "_tagged_idx",
        "_frame_local_idx",
    ):
        value = _row_value(pre_batch.get(key), row)
        if value is not None:
            record[key] = value
    for key in ("prefix_text", "postfix_text", "instruction_text"):
        value = _row_value(pre_batch.get(key), row)
        if isinstance(value, str):
            record[key] = value
    return record


def _row_value(value: Any, row: int) -> Any:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.ndim == 0 or row >= value.shape[0]:
            return None
        item = value[row]
        return item.item() if item.ndim == 0 else summarize_value(item)
    if isinstance(value, np.ndarray):
        if value.ndim == 0 or row >= value.shape[0]:
            return None
        item = value[row]
        return item.item() if np.ndim(item) == 0 else summarize_value(item)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return value[row] if row < len(value) else None
    return value


def _build_token_rows(
    post_batch: Dict[str, Any],
    tokenizer: Any,
) -> List[Dict[str, Any]]:
    input_ids = post_batch.get("input_ids")
    labels = post_batch.get("labels")
    if tokenizer is None or not isinstance(input_ids, torch.Tensor) or not isinstance(labels, torch.Tensor):
        return []
    rows: List[Dict[str, Any]] = []
    for row in range(int(input_ids.shape[0])):
        ids = input_ids[row].detach().cpu().tolist()
        labs = labels[row].detach().cpu().tolist()
        token_items = []
        loss_ids = []
        current_loss_run: List[int] = []
        loss_text_segments: List[str] = []
        for token_id, label_id in zip(ids, labs):
            has_loss = int(label_id) != -100
            token_text = _decode_token_piece(tokenizer, int(token_id))
            raw_token = _raw_token(tokenizer, int(token_id))
            token_items.append({
                "id": int(token_id),
                "label": int(label_id),
                "text": token_text,
                "raw": raw_token,
                "loss": has_loss,
            })
            if has_loss:
                loss_ids.append(int(token_id))
                current_loss_run.append(int(token_id))
            elif current_loss_run:
                loss_text_segments.append(_decode_ids(tokenizer, current_loss_run))
                current_loss_run = []
        if current_loss_run:
            loss_text_segments.append(_decode_ids(tokenizer, current_loss_run))
        rows.append({
            "valid_label_count": len(loss_ids),
            "loss_text": "".join(loss_text_segments),
            "tokens": token_items,
        })
    return rows


def _decode_token_piece(tokenizer: Any, token_id: int) -> str:
    try:
        return str(tokenizer.decode([token_id], skip_special_tokens=False))
    except Exception:
        return _raw_token(tokenizer, token_id)


def _raw_token(tokenizer: Any, token_id: int) -> str:
    try:
        if hasattr(tokenizer, "convert_ids_to_tokens"):
            return str(tokenizer.convert_ids_to_tokens(token_id))
    except Exception:
        pass
    return str(token_id)


def _decode_ids(tokenizer: Any, token_ids: Sequence[int]) -> str:
    try:
        return str(tokenizer.decode(list(token_ids), skip_special_tokens=False))
    except Exception:
        return "".join(_decode_token_piece(tokenizer, i) for i in token_ids)


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _render_index_html(report: Dict[str, Any]) -> str:
    batches = []
    for batch in report["batches"]:
        warnings = "".join(f"<li>{_e(w)}</li>" for w in batch.get("warnings", []))
        errors = "".join(f"<li>{_e(e)}</li>" for e in batch.get("post_errors", []))
        batches.append(
            f"<section><h2>Batch {batch['batch_idx']:03d}</h2>"
            f"<p>samples={batch.get('sample_count', 0)} "
            f"errors={len(batch.get('sample_errors', [])) + len(batch.get('post_errors', []))}</p>"
            f"<p><a href='batch_{batch['batch_idx']:03d}/batch.html'>Open batch report</a> "
            f"<a href='batch_{batch['batch_idx']:03d}/summary.json'>JSON</a></p>"
            f"{'<h3>Warnings</h3><ul>' + warnings + '</ul>' if warnings else ''}"
            f"{'<h3>Errors</h3><ul>' + errors + '</ul>' if errors else ''}"
            "</section>"
        )
    return _html_page(
        "Dataset Batch Debug",
        f"<h1>Dataset Batch Debug</h1>"
        f"<p><b>Config:</b> {_e(report['data_config'])}</p>"
        f"<p><b>Batch size:</b> {report['batch_size']} "
        f"<b>Requested:</b> {report['num_batches_requested']} "
        f"<b>is_train:</b> {report['is_train']}</p>"
        + "".join(batches),
    )


def _render_batch_html(record: Dict[str, Any]) -> str:
    samples_html = []
    for sample in record.get("samples", []):
        image_html = (
            f"<img src='{_e(sample['image_grid'])}' alt='sample image grid'>"
            if sample.get("image_grid")
            else "<p>No images</p>"
        )
        action_html = (
            f"<h3>Action</h3>"
            f"<p><a href='{_e(sample.get('action_csv', ''))}'>CSV values</a></p>"
            f"<img src='{_e(sample['action_plot'])}' alt='sample action plot'>"
            if sample.get("action_plot")
            else ""
        )
        token_html = _render_token_row(sample.get("tokens"))
        meta_rows = "".join(
            f"<tr><th>{_e(k)}</th><td>{_e(v)}</td></tr>"
            for k, v in sample.items()
            if k not in {"prefix_text", "postfix_text", "instruction_text", "tokens", "image_grid"}
        )
        samples_html.append(
            f"<section><h2>Sample {sample.get('row')}</h2>"
            f"<table>{meta_rows}</table>"
            f"{image_html}"
            f"{action_html}"
            f"<h3>prefix_text</h3><pre>{_e(sample.get('prefix_text', ''))}</pre>"
            f"<h3>postfix_text</h3><pre>{_e(sample.get('postfix_text', ''))}</pre>"
            f"{token_html}</section>"
        )
    fields_html = (
        "<h2>Pre-Epilogue Fields</h2>"
        f"<pre>{_e(json.dumps(record.get('pre_fields', {}), ensure_ascii=False, indent=2))}</pre>"
        "<h2>Post-Epilogue Fields</h2>"
        f"<pre>{_e(json.dumps(record.get('post_fields', {}), ensure_ascii=False, indent=2))}</pre>"
    )
    warnings = "".join(f"<li>{_e(w)}</li>" for w in record.get("warnings", []))
    errors = "".join(
        f"<li>{_e(e)}</li>" for e in record.get("post_errors", []) + record.get("sample_errors", [])
    )
    return _html_page(
        f"Batch {record['batch_idx']:03d}",
        f"<h1>Batch {record['batch_idx']:03d}</h1>"
        f"{'<h2>Warnings</h2><ul>' + warnings + '</ul>' if warnings else ''}"
        f"{'<h2>Errors</h2><ul>' + errors + '</ul>' if errors else ''}"
        + fields_html
        + "".join(samples_html),
    )


def _render_token_row(token_data: Optional[Dict[str, Any]]) -> str:
    if not token_data:
        return "<h3>Loss Tokens</h3><p>No token data.</p>"
    spans = []
    for tok in token_data.get("tokens", []):
        cls = "loss" if tok.get("loss") else "noloss"
        title = (
            f"id={tok.get('id')} label={tok.get('label')} "
            f"raw={tok.get('raw', '')}"
        )
        spans.append(
            f"<span class='{cls}' title='{_e(title)}'>{_e(tok.get('text', ''))}</span>"
        )
    return (
        "<h3>Loss Tokens</h3>"
        f"<p>valid_label_count={token_data.get('valid_label_count', 0)}</p>"
        f"<pre>{_e(token_data.get('loss_text', ''))}</pre>"
        f"<div class='tokens'>{''.join(spans)}</div>"
    )


def _html_page(title: str, body: str) -> str:
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>{_e(title)}</title>"
        "<style>"
        "body{font:14px/1.45 system-ui,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;margin:24px;color:#17202a;background:#f7f8fa}"
        "section{background:#fff;border:1px solid #d9dee7;border-radius:8px;padding:16px;margin:16px 0}"
        "h1{font-size:24px}h2{font-size:18px;margin-top:8px}h3{font-size:15px}"
        "pre{white-space:pre-wrap;word-break:break-word;background:#f1f3f6;border:1px solid #d9dee7;border-radius:6px;padding:10px;max-height:420px;overflow:auto}"
        "table{border-collapse:collapse;margin:8px 0}th,td{border:1px solid #d9dee7;padding:4px 8px;text-align:left;vertical-align:top}"
        "img{max-width:100%;border:1px solid #d9dee7;border-radius:6px;background:#fff}"
        ".tokens{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;line-height:2;word-break:break-word}"
        ".tokens span{padding:2px 3px;margin:1px;border-radius:3px;display:inline-block;white-space:pre-wrap}"
        ".tokens .loss{background:#b9f6ca;color:#052e16}.tokens .noloss{background:#eceff3;color:#657080}"
        "a{color:#0b57d0}"
        "</style></head><body>"
        f"{body}</body></html>"
    )


def _e(value: Any) -> str:
    return html.escape(str(value), quote=True)


__all__ = [
    "summarize_mapping",
    "summarize_value",
    "visualize_dataset_batches",
]
