import torch
from torch import nn

from wall_x.config.infra_config import DebugConfig
from wall_x.trainer.metrics.module_performance import (
    ModulePerformanceProfiler,
    ModulePerformanceSpec,
    linear_flops,
    tensor_rows,
)


def _linear_flops(module, args, kwargs, output):
    del kwargs, output
    return linear_flops(module, tensor_rows(args[0]))


def test_module_profiler_measures_forward_backward_and_flops():
    module = nn.Linear(4, 3, bias=False)
    profiler = ModulePerformanceProfiler(
        [ModulePerformanceSpec("linear", (module,), flops_fn=_linear_flops,
                               flops_scope="forward_linear")],
        device="cpu", peak_flops=1e12,
    )
    assert profiler.registered_modules == 1
    assert profiler.begin(0)
    output = module(torch.randn(2, 5, 4, requires_grad=True)).sum()
    output.backward()
    payload = profiler.collect(step=0, step_time_seconds=2.0)
    assert payload is not None
    metric = payload["modules"]["linear"]
    assert metric["forward_calls"] == 1
    assert metric["backward_calls"] == 1
    assert metric["forward_flops"] == 2 * 10 * 12
    assert metric["backward_flops_estimated"] == 2 * metric["forward_flops"]
    assert metric["forward_ms"] >= 0
    assert metric["backward_ms"] >= 0
    assert metric["flops_scope"] == "forward_linear"
    assert payload["totals"]["forward_flops"] == metric["forward_flops"]
    assert payload["totals"]["training_flops_estimated"] == 720
    assert payload["totals"]["estimated_step_mfu"] == 720 / 2e12
    overall = profiler.flatten_overall(payload["totals"])
    assert overall["module_perf/overall/training_flops_estimated_T"] == 720e-12
    flat = profiler.flatten_metrics(payload["modules"])
    assert flat["module_perf/linear/forward_calls"] == 1
    assert "module_perf/linear/estimated_forward_mfu" in flat
    assert profiler.json_line(payload).startswith("[ModulePerf] ")
    profiler.close()


def test_module_profiler_separates_checkpoint_recompute():
    module = nn.Linear(4, 4, bias=False)
    profiler = ModulePerformanceProfiler(
        [ModulePerformanceSpec("linear", (module,), flops_fn=_linear_flops)],
        device="cpu", peak_flops=1e12,
    )
    profiler.begin(0)
    output = module(torch.randn(2, 4, requires_grad=True)).sum()
    profiler.start_backward()
    module(torch.randn(2, 4))  # Simulated checkpoint recompute in backward.
    output.backward()
    metric = profiler.collect(step=0)["modules"]["linear"]
    assert metric["forward_calls"] == 1
    assert metric["recompute_calls"] == 1
    assert metric["backward_calls"] == 1
    assert metric["forward_flops"] == 64
    assert metric["recompute_flops"] == 64
    assert metric["backward_flops_estimated"] == 192
    profiler.close()


def test_module_profiler_sampling_and_multi_call_aggregation():
    module = nn.Linear(4, 4, bias=False)
    profiler = ModulePerformanceProfiler(
        [ModulePerformanceSpec("linears", (module, module),
                               flops_fn=_linear_flops)],
        device="cpu", interval_steps=2, first_step=1, peak_flops=1e12,
    )
    assert not profiler.begin(0)
    assert profiler.collect(step=0) is None
    assert profiler.begin(1)
    module(torch.randn(2, 4))
    module(torch.randn(3, 4))
    metric = profiler.collect(step=1)["modules"]["linears"]
    assert metric["forward_calls"] == 2
    assert metric["forward_flops"] == 2 * (2 + 3) * 16
    profiler.close()


def test_module_metrics_debug_defaults_are_opt_in():
    cfg = DebugConfig()
    assert cfg.module_metrics is False
    assert cfg.module_metrics_interval_steps == 50
    assert cfg.module_metrics_first_step == 0
    assert cfg.module_metrics_include_backward is False
    assert cfg.module_metrics_aggregate_ranks is True
    assert cfg.module_metrics_max_modules == 192


def test_method_profiler_covers_non_forward_codec_entry():
    class Codec(nn.Module):
        def encode(self, value):
            return value * 2

    codec = Codec()
    profiler = ModulePerformanceProfiler(
        [ModulePerformanceSpec(
            "codec.encode", (codec,), backward=False, method_name="encode"
        )],
        device="cpu", peak_flops=1e12,
    )
    profiler.begin(0)
    assert codec.encode(torch.tensor(2.0)) == 4.0
    metric = profiler.collect(step=0)["modules"]["codec.encode"]
    assert metric["forward_calls"] == 1
    assert metric["backward_calls"] == 0
    profiler.close()
    assert "encode" not in codec.__dict__
