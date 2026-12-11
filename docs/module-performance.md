# Common module-level performance telemetry

## Ownership

`ModulePerformanceProfiler` owns module hooks, CUDA Event/wall timing, sampling,
rank aggregation, metric naming and JSON logging. Each model Adapter owns only
its module groups and FLOPs provider. The implementation is in
`wall_x/trainer/metrics/module_performance.py`; model providers live in the
corresponding Adapter.

`debug.enable_mfu` and `debug.module_metrics` now share the same public MFU
contract in `wall_x/trainer/metrics/mfu/common.py`. The trainer first translates
the sampled `ModulePerformanceProfiler` totals into the overall `mfu` metric.
If no valid sampled payload exists, it falls back to the model Adapter's
analytical `compute_mfu` implementation. Existing VGA/PI0/VLA analytical
overall/component/GEMM MFU remains available for compatibility.

VAP and uni intentionally have no private analytical formula:
VAP must not inherit VGA's FLOPs formula, and uni must not return an
empty mapping. For these models, enable both `debug.enable_mfu=true` and
`debug.module_metrics=true`. If no provider returns usable data, the trainer
emits one warning and continues training; malformed or empty results no longer
cause `KeyError`.

Compiled forwards can hide the forward hooks while backward hooks still observe
FLOPs. When the payload has `forward_calls=0` and `backward_calls>0`, the common
translation layer derives training FLOPs as `1.5x` measured backward FLOPs and labels the
scope `1.5x_backward_hook_estimate`, rather than reporting a near-zero MFU.
This is an offline diagnostic estimate. Production recipes should keep
`module_metrics_include_backward=false`; the ordinary forward-based total uses
`3x_forward_plus_measured_recompute_estimate`.

The infrastructure, result schema, validation, reference throughput and logging
are common. FLOPs accounting remains model-specific because sparse attention,
history/cache execution and different module boundaries do not have one exact
cross-model formula. MFU values must therefore be compared together with their
`flops_scope`; they are not claimed to be exactly equivalent across families.

## Configuration

Merge `configs/module-metrics-example.yaml` into a recipe or set:

```yaml
debug:
  module_metrics: true
  module_metrics_interval_steps: 50
  module_metrics_first_step: 0
  module_metrics_include_backward: false
  module_metrics_aggregate_ranks: true
  module_metrics_max_modules: 192
```

It is opt-in. No hooks are registered when `module_metrics=false`. Hooks are
registered once after FSDP/DMuon wrapping when enabled, but they record only on
sampled optimizer steps. Gradient accumulation groups all micro-step calls into
the same optimizer-step record. Rank collectives happen once at collection,
never inside a module hook.

Forward-only is the production default and avoids registering full-backward
hooks. `module_metrics_include_backward=true` is an offline diagnostic option:
two-node VGA controls showed growing loss/grad differences relative to the
forward-only run, so backward-hook mode is not claimed to be numerically
transparent and must not be enabled for precision-sensitive production runs.
The trainer's existing total backward StepTiming remains available in both
modes. Recompute forward events and overall backward-FLOPs estimates do not
require backward hooks.

## Registered model groups

| Model | Groups |
|---|---|
| VAP | `vap.blocks`, `vap.action_encoder`, `vap.action_head`, `vap.video_head`, `vap.vae.encode` when exposed by the VAE |
| uni | `uni.mot`, eager-mode self/cross-attention output projections and FFN for video/action, `uni.text_encoder`, `uni.vae.encode` when exposed |
| VGA | `vga.dit.blocks`, `vga.action.blocks` or `vga.action_transformer`, `vga.text_encoder`, `vga.vae.encode`, `vga.image_encoder` when exposed |

Blocks are aggregated by family rather than emitted as 30 independent metric
streams. uni's parent/child groups have `nested=true`; parent and child
metrics must not be summed.

When uni `compile_mot=true`, Inductor inlines the internal blocks. The
provider therefore registers the reliable outer `uni.mot` forward boundary
only, plus codec hooks; it does not emit zero-call child records or an invalid
parent backward MFU. Set `compile_mot=false` for eager module diagnostics to
measure the real cross-attention and FFN execution units forward/backward.
UniCore manually decomposes blocks for mixed attention, so profiling
`block(...)` containers would be incorrect in both compiled and eager modes.
With `fuse_qkv=true`, cross-attention is also decomposed; the provider times
its actual output projection rather than an uncalled container.
This changes only the profiling execution mode and is not presented as the
compiled recipe's steady-state performance.

## Output contract

Every sampled step emits one rank0 `[ModulePerf]` JSON record. The same numeric
values are merged into `module_perf/...` training metrics. Each module includes:

- measured forward/backward call counts;
- forward calls triggered by checkpoint recompute are separated into
  `recompute_calls`, `recompute_ms`, and `recompute_flops`;
- measured forward/backward time;
- model-provided forward FLOPs and achieved forward TFLOPS;
- estimated forward MFU;
- backward FLOPs estimated as 2x forward and estimated backward MFU;
- `flops_scope`, `nested`, and `estimated=true` semantics;
- rank mean/min/max when aggregation is enabled.

The payload field `backward_metrics_enabled` distinguishes disabled backward
collection from a module that genuinely received no backward call.

The `totals` section sums only non-nested groups and reports
`module_perf/overall/estimated_step_mfu` using the measured step time. Its
training-FLOPs scope is `3x_forward_plus_measured_recompute_estimate`. This is
an overall estimate, not a sum of per-module MFU values.

Backward FLOPs use the scope `2x_forward_plus_measured_recompute_estimate`:
the backward derivative estimate is combined with separately measured
activation-checkpoint recompute. Dense
attention formulas are estimates, especially for sparse VAP attention and
history/cache-aware uni execution. Timing and call counts are the
measurements; FLOPs and MFU must be interpreted with their declared scope.

Timing-only codec groups intentionally report zero FLOPs/MFU rather than
inventing convolutional FLOPs. Cache hits naturally produce no encoder call;
cache misses produce measured calls and elapsed time.
VAE `encode` and CLIP `encode_image` use common method-level hooks, covering
full-sequence and asynchronous frozen-prefetch paths that bypass a module's
ordinary `forward` method.
Asynchronous calls are attributed to the sampled overlap window, not to the
identity of the next data sample being prefetched.

The implementation does not add barriers or CUDA synchronization to individual
module hooks. Event results are read after optimizer completion on sampled
steps. For production monitoring, a 50-step interval is recommended; per-step
operator-level profiling remains a separate debug activity.
Module-boundary times can include FSDP collectives and are therefore effective
end-to-end module times, not isolated GEMM/attention kernel benchmarks.

Backward-hook mode remains an offline diagnostic rather than a production
precision guarantee. Record the reference peak and bandwidth alongside each
measurement. Set both `WALLX_MFU_PEAK_TFLOPS` and `WALLX_MFU_MEM_BW_GBS` before
enabling module metrics or MFU; no default peak rates or automatically queried
device names are embedded in the source distribution. If either rate is absent,
module metrics are disabled and analytical MFU returns no result; this does not
stop training or replace measured step time with a utilization estimate.
