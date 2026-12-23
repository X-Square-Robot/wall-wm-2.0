# Default training configurations

## Configuration layout

Shared configuration fragments live under `configs/`. Complete model-specific
recipes live under `configs/models/<family>/`; model Python packages do not
contain training YAML files.

| Model | Complete recipe | `model_type` |
|---|---|---|
| VAP | `configs/models/vap/optimized_infra.yaml` | `vap` |
| uni | `configs/models/uni/optimized_infra.yaml` | `uni` |
| VGA / Wan-MoT | `configs/models/vga/optimized_infra.yaml` | `wan` |
| VGA-35B | `configs/models/vga_35b/stage_a.yaml`, `configs/models/vga_35b/stage_b.yaml` | `vga_35b` |

Each recipe includes model, data, distributed, hyperparameter, checkpoint and
debug settings. Before running, set the model assets, data inputs and output
directory referenced by the recipe. Unknown fields are errors by default.
Validate a configuration without initializing training:

```bash
"$PYTHON" -m wall_x.config.cli config validate configs/models/vap/optimized_infra.yaml
"$PYTHON" -m wall_x.config.cli config validate configs/models/uni/optimized_infra.yaml
"$PYTHON" -m wall_x.config.cli config validate configs/models/vga/optimized_infra.yaml
"$PYTHON" -m wall_x.config.cli config validate configs/models/vga_35b/stage_a.yaml
"$PYTHON" -m wall_x.config.cli config validate configs/models/vga_35b/stage_b.yaml
```

If the runtime's scripts directory is on `PATH`, the installed `wallx` entry point
provides the same operation.

The production templates disable `enable_mfu`, `module_metrics` and backward
profiling by default. If MFU reporting is enabled, provide the deployment's
reference peak throughput and memory bandwidth with
`WALLX_MFU_PEAK_TFLOPS` and `WALLX_MFU_MEM_BW_GBS`. The distribution has no
assumed peak rates and does not record an automatically discovered device name.
If either rate is absent, utilization metrics are disabled and training
continues. Module timing currently uses the same explicit reference setting.

## VAP benchmark recipe

`configs/models/vap/benchmark_infra_test.yaml` uses synthetic data,
`max_steps=50`, a 50-step scheduler and benchmark checkpoint settings. The
production template uses the real data entry, a longer scheduler,
`max_steps=0`, periodic saving and dataset-state restoration.

For a new training run, keep `resume_from=null`. For an exact resume, use a
complete compatible checkpoint and set `require_training_state=true`. Do not
silently replace missing optimizer, scheduler or data state with a cold start.

## Default optimization namespaces

- **VAP**: Physical Attention, Text64, Flex block 64, public fused physical
  RoPE, block/VAE Inductor, channels-last and foreach AdamW.
- **uni**: MoT Inductor, fused QKV, prompt/VAE caches, two-worker prefetch,
  pinned memory, forward no-reshard, `full_shard`, BF16 reduction and
  checkpointed blocks.
- **VGA**: `full_shard`, FP32 reduction, checkpointed blocks, root no-reshard,
  checkpointed block reshard, fused pointwise, VAE38 cached temporal encoding
  and manual residual norm. MoT block compile and optional history-attention
  paths are disabled by default.

Changing an optimization requires numerical checks for that model. Do not infer
loss, gradient or checkpoint equivalence from the presence of a source flag,
and do not generalize a throughput measurement to another deployment.
