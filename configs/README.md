# 公共配置片段

`configs/` 根部只放置 VAP、uni、VGA 都可合并的公共 infra 片段，例如
`module-metrics-example.yaml`。模型结构、数据后端和模型专属配置统一放在
`configs/models/<family>/`，不散落到 Python 模型包中。

VAP、uni、VGA 的完整默认最优配置位于：

- `configs/models/vap/optimized_infra.yaml`（`model_type: vap`，生产 infra 模板）
- `configs/models/uni/optimized_infra.yaml`（`model_type: uni`）
- `configs/models/vga/optimized_infra.yaml`（`model_type: wan`）

VGA-35B 的两阶段训练配方位于 `configs/models/vga_35b/stage_a.yaml` 和 `stage_b.yaml`（`model_type: vga_35b`）。

这些文件均可由 `wall_x.config.loader.load_config` 单独加载。运行前按文件中的 `${...}`
设置模型资产、数据和输出目录环境变量。

VAP 的 50-step 合成数据性能测试单独使用
`configs/models/vap/benchmark_infra_test.yaml`。它与生产模板共享模型和分布式优化项，
但保留 benchmark 专用的数据、scheduler 和 checkpoint 语义，不能用于正式长训。

所有 `optimized_infra.yaml` 和 VAP benchmark 默认均关闭 `enable_mfu`、
`module_metrics` 和 `module_metrics_include_backward`。需要诊断时，显式合并
`configs/module-metrics-example.yaml`；不要在正式接续配置中隐式开启 backward hooks。
