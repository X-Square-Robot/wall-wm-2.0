"""Public MFU result construction and adapter fallback contract."""
from types import SimpleNamespace

import pytest

from wall_x.trainer.metrics.mfu.common import (
    build_mfu_info,
    mfu_info_from_module_payload,
    normalize_mfu_info,
    resolve_mfu_info,
)
from wall_x.trainer.adapters.base_adapter import ModelAdapter
from wall_x.trainer.adapters.uni_model_adapter import UniAdapter
from wall_x.trainer.adapters.vap_base_adapter import VAPBaseAdapter
from wall_x.trainer.adapters.vga_model_adapter import VGAAdapter
from wall_x.trainer.fsdp_trainer.fsdp_trainer import FSDPTrainer
from wall_x.trainer.metrics.mfu.hardware import resolve_gpu_specs


@pytest.fixture
def clear_mfu_environment(monkeypatch):
    monkeypatch.delenv("WALLX_MFU_PEAK_TFLOPS", raising=False)
    monkeypatch.delenv("WALLX_MFU_MEM_BW_GBS", raising=False)


def test_gpu_specs_have_neutral_metadata_and_no_assumed_rates(
    monkeypatch, clear_mfu_environment,
):
    def fail_device_discovery(_index):
        raise AssertionError("device names must not be queried")

    monkeypatch.setattr("torch.cuda.get_device_name", fail_device_discovery)
    specs = resolve_gpu_specs()

    assert specs.gpu_name == "accelerator"
    assert specs.peak_flops == 0
    assert specs.mem_bw_gbs == 0
    assert specs.ops_byte_ratio == 0


def test_gpu_specs_accept_explicit_deployment_overrides(
    monkeypatch, clear_mfu_environment
):
    monkeypatch.setenv("WALLX_MFU_PEAK_TFLOPS", "500.5")
    monkeypatch.setenv("WALLX_MFU_MEM_BW_GBS", "4096")

    specs = resolve_gpu_specs("reference-device")

    assert specs.peak_flops == 500.5e12
    assert specs.mem_bw_gbs == 4096


@pytest.mark.parametrize(
    "name", ["WALLX_MFU_PEAK_TFLOPS", "WALLX_MFU_MEM_BW_GBS"]
)
@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "not-a-number"])
def test_gpu_specs_reject_invalid_overrides(
    monkeypatch, clear_mfu_environment, name, value
):
    monkeypatch.setenv(name, value)

    with pytest.raises(ValueError):
        resolve_gpu_specs("reference-device")


def test_build_mfu_info_has_stable_public_schema():
    result = build_mfu_info(
        training_flops=600e12,
        forward_flops=150e12,
        step_time_seconds=2.0,
        peak_flops=300e12,
        flops_scope="unit-test",
    )
    assert result["mfu"] == 1.0
    assert result["flops_per_step_T"] == 600.0
    assert result["flops_forward_T"] == 150.0
    assert result["total_flops"] == 600e12
    assert result["flops_scope"] == "unit-test"


def test_invalid_results_are_rejected_instead_of_raising():
    assert build_mfu_info(
        training_flops=0,
        forward_flops=0,
        step_time_seconds=1.0,
        peak_flops=300e12,
        flops_scope="zero",
    ) is None
    assert normalize_mfu_info({}) is None
    assert normalize_mfu_info({"mfu": 0.1}) is None
    assert normalize_mfu_info({"mfu": float("nan"), "flops_per_step_T": 1.0}) is None
    assert normalize_mfu_info(None) is None


def test_public_payload_is_the_preferred_provider():
    payload = {
        "totals": {
            "training_flops_estimated": 900e12,
            "forward_flops": 200e12,
            "step_time_s": 3.0,
            "flops_scope": "3x_forward_plus_measured_recompute_estimate",
        },
        "peak_tflops": 300.0,
        "modules": {},
    }
    result = mfu_info_from_module_payload(payload)
    assert result["mfu"] == 1.0
    assert result["flops_per_step_T"] == 900.0
    assert result["flops_forward_T"] == 200.0


def test_compiled_forward_falls_back_to_backward_estimate():
    payload = {
        "totals": {
            "training_flops_estimated": 1.0,
            "forward_flops": 0.1,
            "step_time_s": 2.0,
        },
        "peak_tflops": 2500.0,
        "modules": {
            "vap.blocks": {"forward_calls": {"mean": 0, "min": 0, "max": 0}, "backward_calls": {"mean": 30, "min": 30, "max": 30}, "backward_flops_estimated": {"mean": 400e12, "min": 400e12, "max": 400e12}},
            "vap.action_encoder": {"backward_flops_estimated": {"mean": 200e12, "min": 200e12, "max": 200e12}},
        },
    }
    result = mfu_info_from_module_payload(payload)
    assert result["flops_per_step_T"] == 900.0
    assert result["mfu"] == 0.18
    assert result["flops_scope"] == "1.5x_backward_hook_estimate"


def test_vga_missing_reference_rates_do_not_run_diagnostics(
    clear_mfu_environment,
):
    adapter = object.__new__(VGAAdapter)
    adapter._enable_module_mfu = True
    adapter._enable_gemm_mfu = False
    adapter._compute_flops_per_step = lambda model: (_ for _ in ()).throw(
        AssertionError("diagnostic FLOPs calculation must be skipped")
    )

    assert adapter.compute_mfu(object(), 1.0) is None


def test_module_setup_missing_reference_rates_does_not_register_hooks(
    monkeypatch, clear_mfu_environment,
):
    trainer = object.__new__(FSDPTrainer)
    trainer.module_performance_profiler = object()
    trainer.cfg = SimpleNamespace(
        debug=SimpleNamespace(module_metrics=True),
    )
    trainer.model_type = "test"
    trainer.model = object()
    trainer.device = "cpu"
    trainer.logger = None
    trainer.adapter = SimpleNamespace(
        get_module_performance_specs=lambda model: [
            SimpleNamespace(modules=(object(),)),
        ],
    )
    messages = []
    trainer.log = lambda message, level=None: messages.append((message, level))
    monkeypatch.setattr(
        "wall_x.trainer.metrics.module_performance.ModulePerformanceProfiler",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("profiler hooks must not be registered")
        ),
    )

    trainer._setup_module_performance()

    assert trainer.module_performance_profiler is None
    assert len(messages) == 1
    assert "module metrics disabled" in messages[0][0]


def test_adapter_analytical_fallback_and_missing_provider():
    adapter = SimpleNamespace(
        compute_mfu=lambda model, step: {
            "mfu": 0.25,
            "flops_per_step_T": 100.0,
        }
    )
    assert resolve_mfu_info(adapter, object(), 2.0)["mfu"] == 0.25
    assert resolve_mfu_info(SimpleNamespace(), object(), 2.0) is None
    assert resolve_mfu_info(adapter, object(), 2.0, {})["mfu"] == 0.25


def test_vap_and_uni_have_safe_default_without_analytical_override():
    for adapter_cls in (UniAdapter, VAPBaseAdapter):
        adapter = object.__new__(adapter_cls)
        assert adapter.compute_mfu(object(), 1.0) is None
