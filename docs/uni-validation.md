# uni 验证入口

本文件只保留当前可执行的 uni 验证方式。

## Tiny 数据与 CPU/单进程检查

```bash
export PYTHON=/path/to/python
"$PYTHON" scripts/uni/make_demo.py \
  --output /tmp/uni-demo --height 32 --width 32 --action-dim 7
"$PYTHON" scripts/uni/smoke_cpu.py --action-dims 7
```

`smoke_cpu.py` 使用 `configs/models/uni/tiny.yaml`，覆盖模型构建、混合任务
forward/backward、条件敏感性、输入拒绝和权重保存/恢复。

## 两进程 FSDP 与恢复 smoke

```bash
export PYTHON=/path/to/python
bash scripts/uni/smoke_fsdp_resume.sh
```

该脚本使用 `configs/models/uni/tiny_gpu.yaml`，对比完整 4-step 与
`2 step → checkpoint → 新进程恢复 → 4 step` 的逐 tensor 一致性。

公共训练入口也可以使用：

```bash
UNI_DEMO=/tmp/uni-demo \
UNI_OUTPUT=/tmp/uni-output \
NPROC_PER_NODE=2 \
  bash scripts/train.sh configs/models/uni/tiny_gpu.yaml
```

## 完整默认 infra 配置

`configs/models/uni/optimized_infra.yaml` 是完整配置，包含
`model_type: uni`、`full_shard`、BF16 reduction、30 层 checkpoint、MoT 编译、
fused QKV、prompt/VAE cache 和数据预取。可独立加载：

```bash
UNI_ASSETS=/path/to/assets \
UNI_MANIFEST=/path/to/full.jsonl \
UNI_OUTPUT=/tmp/uni-optimized \
  "$PYTHON" -c 'from wall_x.config.loader import load_config; \
    c = load_config("configs/models/uni/optimized_infra.yaml"); \
    print(c.model_type, c.distributed.fsdp.sharding_strategy)'
```

## 验证入口与边界

- `docs/validation/DEFAULT_CONFIGS.md`：完整配置与严格加载方式；
- `docs/validation/TESTING.md`：离线回归命令与结果记录要求；
- `tests/uni/`：模型注册、数据游标、forward/backward、worker pickle 和旧格式
  容器读取回归（容器格式标签不参与加载校验）；旧格式测试使用临时合成 checkpoint。

本目录只包含当前验证入口，不包含性能或验收记录；其他记录不能作为当前 uni
revision 的新验证结果。

当前 uni 的基线防护变量为 `UNI_SDPA_BACKEND`；显式设为 `default` 时沿用默认
attention 路径。



Tiny smoke 不代表 5B 模型的真实吞吐、显存或训练质量。生产接续仍需保持相同 recipe、
world size、manifest 和完整 optimizer/RNG/dataset state。
