# WALL-WM-2.0 统一训练架构

## 依赖方向

```text
recipe → typed config → model adapter → model-owned math/runtime
                       ↓
              one FSDPTrainer
                       ↓
 data / distribution / optimizer / scheduler / checkpoint / profiling
```

Trainer 只通过 Adapter 生命周期驱动模型。VAP、VGA、uni 的 mask、RoPE、
history KV、VAE 和 loss 仍归各自模型包所有。共享 ops 只有在契约、输出、梯度和
checkpoint 均证明一致后才能提取。

公共 `ModulePerformanceProfiler` 提供采样式模块 forward/backward 计时、调用
次数、rank 聚合和统一 JSON/W&B 指标。Adapter 只声明模块组与模型私有 FLOPs
估算；计时是实测，MFU 按 `flops_scope` 标记为估算。配置和输出契约见
`docs/module-performance.md`。

## 配置加载契约

`wall_x.config.loader` 是训练、checkpoint 恢复和推理配置的共同严格入口。顶层和嵌套
dataclass 的未知字段默认聚合为 `ConfigValidationError`，包含 YAML 来源、完整字段路径和
拼写建议；`model_type`、`dataset_type`、optimizer/scheduler discriminator 决定实际
schema。已知 distributed alias 先归一化再校验，新保存的配置带有 `config_version: 1`。

`wallx config validate`（源码等价入口 `"$PYTHON" -m wall_x.config.cli config validate`）复用
同一加载管线，不初始化训练。`unknown_fields="warn"` 只用于显式迁移盘点。插件若确实
从 `_raw_data` 消费动态字段，必须由自己的 Config 类局部声明
`__config_allow_extra__`，不能重新引入全局静默过滤。

## 训练 Adapter 注册与兼容边界

`wall_x.trainer.adapters.ADAPTER_REGISTRY` 是唯一的训练生命周期注册中心。
`wall_x.model.registry` 仅保留 deprecated 兼容 shim，不再维护第二张模型注册表。
所有新的训练 Adapter 必须放在 `wall_x/trainer/adapters/`，并由声明式
`ADAPTER_SPECS` 统一加载；旧模型包路径只做 re-export，不在 import 时自行注册。

VGA/PI0/Spirit 的 config/weight 工具位于各自的 `config_weight_io.py`。这些
`ConfigWeightIO` 工具显式导入和使用，不能注册为训练 Adapter。uni/VAP/QAct
的训练 Adapter 已统一迁入 trainer 目录，可选依赖错误按 model_type 隔离。

## Adapter 生命周期

1. `load_processor`：模型专有处理器或声明无处理器；
2. `build_model_config/create_model/load_weights`：构建与 strict 初始化；
3. 公共 DistributionStrategy 调用模型的 `convert_to_fsdp`；
4. 公共 optimizer/scheduler 管理可训练参数；
5. `load_dataset` 返回 dataset、loader、batch 数；
6. 公共 loop 执行 prefetch、forward、backward、GA、clip、step、logging；
7. 公共 checkpoint 保存模型/优化器/scheduler/RNG/进度和数据状态。

uni 的 `uniTrainModule` 保留冻结 codec 在训练 state 之外的源仓契约，
并在每轮 `train()` 后强制 codec 回到 eval。其 root FSDP 包装与源优化实现一致；
VAP/VGA 继续调用自己的分层包装逻辑。

## 数据与游标

X2Robot 继续使用现有 backend。uni 使用独立 `uni_npz`：

- 每个 global batch 按 rank 切成连续 shard，不改成 `DistributedSampler` 的交错语义；
- task route 由全局 sample offset 决定；
- CPU NPZ 解码/组批采用源仓兼容的有界线程预取；
- loader 可以读 ahead，但 dataset consumed 只在 optimizer 提交后前进；
- checkpoint 恢复要求相同 world size，并恢复 sample/task cursor。

## 优化开关

VAP/VGA 的兼容性环境变量读取点保留在模型内部，Adapter 启动时从
`model.optimizations` 做严格、一次性绑定。uni 使用 typed
`uniOptimizationConfig`。未知模型开关直接失败。

公共 infra（mesh、reduce dtype、prefetch、profiler）与模型专有优化分离。生产组合必须
沿用“数值/梯度等价 → 单变量吞吐消融 → 组合复测”的流程，不能把历史最佳开关默认
套给所有模型。
