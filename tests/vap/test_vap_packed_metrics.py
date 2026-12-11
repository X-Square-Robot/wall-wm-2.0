"""Isolated tests plus real two-process Gloo checks; no model weights needed."""

import ast
from datetime import timedelta
import importlib.util
import math
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("vap_metrics_tested", ROOT / "wall_x/model/vap/metrics.py")
metrics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)


def _adapter():
    # Execute the actual methods without importing the large model/decord stack.
    scope = {"os": os, "reduce_vap_output_metrics": metrics.reduce_vap_output_metrics,
             "output_metrics_level": metrics.output_metrics_level}
    for path, name, base in (
        ("wall_x/trainer/adapters/vap_base_adapter.py", "VAPBaseAdapter", "object"),
        ("wall_x/trainer/adapters/vap_model_adapter.py", "VAPAdapter", "VAPBaseAdapter"),
    ):
        tree = ast.parse((ROOT / path).read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "collect_output_stats")
        isolated = ast.ClassDef(name=name, bases=[ast.Name(id=base, ctx=ast.Load())],
                               keywords=[], body=[method], decorator_list=[])
        module = ast.fix_missing_locations(ast.Module(body=[isolated], type_ignores=[]))
        exec(compile(module, str(ROOT / path), "exec"), scope)
    adapter = scope["VAPAdapter"]()
    adapter.cfg = SimpleNamespace(model=SimpleNamespace(num_interleave_chunks=2))
    return adapter


def _outputs(device="cpu", rank=0):
    data = {k: torch.tensor(i + rank / 2, device=device, requires_grad=True)
            for i, k in enumerate(metrics.output_metric_keys(2))}
    data["total_loss"] = torch.tensor(3., device=device, requires_grad=True)
    return data


def _collect(adapter, outputs, reducer):
    result = {"unrelated_stat": 7}
    adapter.collect_output_stats(outputs, result, reducer, None)
    return result


@pytest.mark.parametrize("num_chunks", [1, 2, 3])
def test_schema_matches_legacy_adapter(num_chunks, monkeypatch):
    monkeypatch.delenv("VAP_PACKED_LOG_METRICS", raising=False)
    adapter = _adapter()
    adapter.cfg.model.num_interleave_chunks = num_chunks
    keys = metrics.output_metric_keys(num_chunks)
    outputs = {k: torch.tensor(1.) for k in keys}
    calls = []
    result = _collect(adapter, outputs, lambda x: calls.append(x) or x)
    assert set(result) == {*keys, "unrelated_stat"}
    assert len(calls) == len(keys)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_one_reduction_matches_legacy_and_does_not_touch_gradients(device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    outputs = _outputs(device)
    adapter = _adapter()
    monkeypatch.setenv("VAP_PACKED_LOG_METRICS", "0")
    old_calls = []
    old = _collect(adapter, outputs, lambda x: old_calls.append(x) or x.clone())
    monkeypatch.setenv("VAP_PACKED_LOG_METRICS", "1")
    calls = []

    def reduce(packet):
        assert not packet.requires_grad and packet.dtype == torch.float32
        assert packet.shape == (31, 3)
        calls.append(packet)
        return packet.clone()

    with patch.object(torch.Tensor, "item", side_effect=AssertionError("per-metric sync")):
        actual = _collect(adapter, outputs, reduce)
    assert actual == old
    assert len(calls) == 1 and len(old_calls) == 31
    assert all(v.requires_grad and v.grad is None for v in outputs.values())
    outputs["total_loss"].square().backward()
    assert outputs["total_loss"].grad.item() == 6.


def test_optional_keys_nonfinite_values_and_float32_logging():
    outputs = {"total_loss": torch.tensor(1.), "video_loss": torch.tensor(float("nan")),
               "action_loss": torch.tensor(float("inf")), "action_sigma": torch.tensor(.25, dtype=torch.bfloat16)}
    actual = metrics.reduce_vap_output_metrics(outputs, num_chunks=2, reduce_tensor_fn=lambda x: x)
    assert set(actual) == {"video_loss", "action_loss", "action_sigma"}
    assert math.isnan(actual["video_loss"]) and math.isinf(actual["action_loss"])
    assert actual["action_sigma"] == .25


@pytest.mark.parametrize("bad", [torch.ones(2), torch.tensor(1), "bad"])
def test_bad_scalar_fails_after_fixed_shape_collective(bad):
    calls = []
    with pytest.raises(ValueError, match="expected floating scalar"):
        metrics.reduce_vap_output_metrics(
            {"total_loss": torch.tensor(1.), "video_loss": bad}, num_chunks=2,
            reduce_tensor_fn=lambda p: calls.append(p.shape) or p,
        )
    assert calls == [(31, 3)]


def test_invalid_switch_fails(monkeypatch):
    monkeypatch.setenv("VAP_PACKED_LOG_METRICS", "auto")
    with pytest.raises(ValueError, match="must be 0 or 1"):
        _collect(_adapter(), _outputs(), lambda x: x)


def _gloo_worker(rank, store_path):
    os.environ.pop("VAP_OUTPUT_METRICS", None)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + store_path,
                            rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        calls = []
        def reduce(value):
            calls.append(tuple(value.shape))
            result = value.detach().clone()
            dist.all_reduce(result)
            return result / 2
        adapter, outputs = _adapter(), _outputs(rank=rank)
        # Reverse insertion order on one rank; collectives still align.
        if rank:
            outputs = dict(reversed(list(outputs.items())))
        os.environ["VAP_PACKED_LOG_METRICS"] = "0"
        legacy = _collect(adapter, outputs, reduce)
        assert len(calls) == 31
        calls.clear()
        os.environ["VAP_PACKED_LOG_METRICS"] = "1"
        packed = _collect(adapter, outputs, reduce)
        assert packed == legacy and calls == [(31, 3)]
        os.environ["VAP_OUTPUT_METRICS"] = "minimal"
        calls.clear()
        minimal = _collect(adapter, outputs, reduce)
        minimal_keys = metrics.output_metric_keys(2, level="minimal")
        assert minimal == {k: v for k, v in legacy.items()
                           if k in minimal_keys or k == "unrelated_stat"}
        assert calls == [(12, 3)]
        os.environ["VAP_OUTPUT_METRICS"] = "full"
        for case in ("all_absent", "partial", "invalid"):
            values = _outputs(rank=rank)
            if case == "all_absent" or (case == "partial" and rank == 0):
                del values["video_loss"]
            if case == "invalid" and rank == 0:
                values["video_loss"] = torch.ones(2)
            if case == "all_absent":
                assert "video_loss" not in _collect(adapter, values, reduce)
            else:
                try:
                    _collect(adapter, values, reduce)
                except ValueError as exc:
                    assert "video_loss" in str(exc)
                else:
                    raise AssertionError("All ranks must reject inconsistent metrics")
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_real_two_rank_mean_and_mismatch_fail_fast(tmp_path):
    mp.spawn(_gloo_worker, args=(str(tmp_path / "store"),), nprocs=2, join=True)


@pytest.mark.parametrize("packed", ["0", "1"])
def test_minimal_schema_and_adapter(packed, monkeypatch):
    monkeypatch.setenv("VAP_OUTPUT_METRICS", "minimal")
    monkeypatch.setenv("VAP_PACKED_LOG_METRICS", packed)
    keys = metrics.output_metric_keys(2, level="minimal")
    assert len(keys) == 12
    assert set(keys) < set(metrics.output_metric_keys(2))
    outputs = {k: v for k, v in _outputs().items() if k in keys or k == "total_loss"}
    calls = []
    actual = _collect(_adapter(), outputs, lambda x: calls.append(tuple(x.shape)) or x)
    assert set(actual) == {*keys, "unrelated_stat"}
    assert calls == ([(12, 3)] if packed == "1" else [()] * 12)


def test_invalid_level_fails(monkeypatch):
    monkeypatch.setenv("VAP_OUTPUT_METRICS", "auto")
    with pytest.raises(ValueError, match="full or minimal"):
        _collect(_adapter(), _outputs(), lambda x: x)
