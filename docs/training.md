# 训练与恢复

## 环境与配置

`scripts/env.sh` 只设置当前进程的仓库路径和运行默认值。需要集群配置时，先显式加载自己的环境文件，再运行训练入口；仓库不自动读取相邻 checkout 的配置。

必须准备一致的共享目录、官方权重和数据挂载；多机训练还需要 NCCL/RDMA 环境。VGA 公开入口 `scripts/vga/train_prepared_mot.sh` 默认使用 `configs/models/vga/data_direct.yaml`，直接读取 `${DATA_ROOT}` 下的数据，不复制或删除源数据，也不需要存储 SDK。仓库内路径由脚本相对定位；数据、模型和输出位置通过环境变量显式提供。

需要 JuiceFS cache-group backend 时，设置 `DATA_TEMPLATE=configs/models/vga/data.yaml`，并提供 `JFS_TOKEN`、`JFS_VOLUME`、`JFS_CONSOLE_URL`、`JFS_CACHE_GROUP` 和 `JFS_FUSE_ROOT`。FUSE 目录名与 SDK volume 名不同的部署另设 `JFS_VOLUME_MAP`，例如 `'{"local-volume":"remote-volume"}'`；未列出的目录仍按原有的下划线转连字符规则转换。该 backend 需要带 `Client.warmup` API 的兼容客户端；PyPI 的 `juicefs==0.0.4` 不提供这个接口，不能视为已验证替代品。公开 `direct` 与 JuiceFS 的 I/O 路径不同，稳定性能必须分别实测，不能由配置等价推断。`NCCL_SOCKET_IFNAME`、`NCCL_IB_HCA`、`GLOO_SOCKET_IFNAME` 等由目标集群设置。仓库不包含任何部署的默认集群地址、个人目录或凭据。

VGA 的 AV-sync 配置使用 `AV_SYNC_SOURCE_ANCHORS`，其值是 canonical topic 前缀的绝对路径 JSON 列表，例如 `'["/path/to/primary-volume","/path/to/secondary-volume"]'`。这些前缀必须与外部 `av_sync.json` 表中的 key 一致，而不是默认等于 `${DATA_ROOT}`。启用 AV-sync 时必须显式配置，禁用该配置块则不要求此变量。列表参与 prepared recipe 的内容指纹；改变部署锚点会生成新缓存，不会复用旧锚点的 recipe。匹配和 fallback 算法不变。

| 变量 | 用途 |
| --- | --- |
| `PYTHON` | 目标环境的 Python，默认 `python3` |
| `WALLX_MODEL_ROOT` | 官方权重根目录 |
| `DATA_ROOT` | 数据挂载根目录；训练准备必须显式设置，无集群默认值 |
| `DATALIST_ROOT` | 外部训练资源包；包含 recipe manifest、来源清单、统计和 inventory，训练准备必须显式设置 |
| `AV_SYNC_SOURCE_ANCHORS` | VGA AV-sync canonical topic 前缀的绝对路径 JSON 列表；启用时必须显式设置 |
| `MASTER_FOLLOWER_EPISODE_TYPES` | VGA 数据模板中带 master/follower 双动作流的 dataset type JSON 列表，例如 `'["my_dataset_type"]'`；使用公开模板时必须显式设置，且须与动作统计的 provenance 一致 |
| `PROPRIO_DROP_DOMAINS` | VGA 训练时不使用 proprio 的 dataset type JSON 列表；使用公开模板时必须显式设置，没有此类 dataset type 时设为 `'[]'` |
| `FFPROBE` | 可选，公开 FFmpeg 的 `ffprobe` 可执行文件；VGA 默认元数据帧数检查需要它，默认从 `PATH` 查找 |
| `WALLX_QWEN_TOKENIZER` | 可选，运行 text-tower 测试时的 Qwen3 tokenizer 目录；缺省查找 `models/Qwen3-1.7B` |
| `VAP_WAN22_TOKENIZER_PATH` | VAP Wan2.2 UMT5 tokenizer 目录；也可由 `WALLX_MODEL_ROOT` 推导 |
| `VAP_ACTION_STATS` | VAP 配方中的动作归一化统计 JSON；synthetic benchmark 也需显式指定 |
| `PALIGEMMA_TOKENIZER_MODEL` | pi0/pi05 的 SentencePiece tokenizer；也可在数据配置中指定 |
| `WALLX_ASSET_ROOT` | 可选，第三方数据配置示例中的模型、归一化及报告资源根目录 |
| `X2ROBOT_HAND_REMAPS_PATH` | 可选，灵巧手原始关节到 22 维 canonical 布局的部署侧映射 JSON；未提供时灵巧手键会明确失败 |
| `X2ROBOT_ACTION_STATS_PATH` | 可选，部署侧动作归一化统计 JSON；未提供时默认统计为空，需要统计的路径必须显式提供 `customized_action_statistic_dof` |
| `X2ROBOT_DOMAIN_REGISTRY_PATH` | 可选，部署侧数据集/机器人域注册表 JSON；未提供时公开代码只包含公开数据集与通用机器人条目 |
| `RUN_ROOT` | 配置缓存和运行输出的根目录 |
| `SAVE_PATH` | 当前训练的新输出目录 |
| `NNODES`、`NPROC`、`NODE_RANK` | 节点数、每节点 GPU 数和节点序号 |
| `MASTER_ADDR`、`MASTER_PORT`、`RDZV_ID` | 多机 rendezvous |
| `JFS_TOKEN`、`JFS_VOLUME`、`JFS_CONSOLE_URL`、`JFS_CACHE_GROUP`、`JFS_FUSE_ROOT`、`JFS_VOLUME_MAP` | JuiceFS 访问及路径映射；别名映射为 JSON object |
| `VGA_CONDA_ENV` | 可选的 Python 环境前缀；留空使用 `PYTHON` 或 `python3` |
| `VGA_RDMA_LIB` | 可选的部署 RDMA 库路径，不设置则不修改 `LD_LIBRARY_PATH` |

启用 `model.action_as_condition` 时，必须在 `model.action_calib_json_path` 中显式提供该部署的相机校准 JSON（含 `calibration.gripper_in_eef`，即夹爪末端在末端执行器坐标系下的 xyz 偏移）；未启用该分支时不需要此文件。该分支还依赖外部 `x2robot_tokenizer` 实现；当前公开 PyPI 未找到相应发行包，因此它不属于已验证可公开安装的训练路径。三模型正式 recipe 不启用该分支。

`configs/models/vga/optimized_infra.yaml` 为正式 Wan2.2-TI2V-5B 配方，`configs/models/vga/data_direct.yaml` 为默认公开数据模板，`configs/models/vga/data.yaml` 保留 JuiceFS 部署模板。

## 默认参数

全局batch256 = 64 GPU × bs1 × GA4；AdamW峰值LR2e-5、betas(0.9,0.95)、weight decay0.01、gradient clip1.0。Warmup2000后cosine衰减至200000步，最低LR2e-6。

从官方 Wan2.2-TI2V-5B 权重初始化时，action tower 使用 DiT 投影初始化，action head 零初始化，optimizer/scheduler 从0开始。VGA 加载器默认把 T5 重定向到 Wan2.1-T2V-1.3B，tokenizer 也默认取该模型；WALLX_MODEL_ROOT 需同时包含 Wan2.2-TI2V-5B 的 DiT/VAE38 与 Wan2.1-T2V-1.3B 的 T5/google tokenizer。FSDP2 full shard、BF16、`optimized_infra.yaml` 设置18层 gradient checkpointing 和 `fused_pointwise=true`，Wan VAE native spatial padding 开启；`scripts/env.sh` 的独立环境开关 `WALLX_FUSED_POINTWISE` 默认为0，不能用后者推断配置字段被关闭。

`NNODES=1` 可运行单机，启动器会用 `NPROC` 推导实际world size；默认学习率是针对64 GPU全局batch256的正式配方。入口在 torchrun 后再次校验实际world size，防止少节点运行。

## Checkpoint

每1000个optimizer更新保存完整状态，保留最近2份周期 checkpoint。恢复目录需具备 model、optimizer、scheduler、global step、epoch、world size、seed、RNG与训练配置，预检拒绝缺失或空文件。

```bash
RESUME_CHECKPOINT=/path/to/checkpoint_directory \
SAVE_PATH=/path/to/new_run \
NNODES=8 NPROC=8 NODE_RANK=0 MASTER_ADDR=training-master \
bash scripts/train.sh
```

恢复时保持原模型结构、分辨率、batch/GA和LR日程。`require_training_state=true`，`rebase_learning_rate=false`；当前数据服务重新发现/调度样本，`restore_dataset_state=false`。模型和优化器恢复并不表示底层 streaming 调度逐样本重放。
对 DMuon 正式接续，当前模型与 checkpoint 的 dedicated optimizer FQN 必须完整匹配；存在缺失、意外参数或 owner state 未恢复时训练会中止，禁止静默冷启动部分动量。VAP/VAP 从 packed-QKV Wan 基座转换时保留独立 Q/K/V 参数，以维持原 DMuon 更新语义和 checkpoint 兼容性。

模型 warm start 使用 `INIT_CHECKPOINT` 指向 `model.safetensors`，不加载 optimizer/scheduler。两种恢复方式互斥。输出目录不能与输入 checkpoint 相互包含；已有训练输出不会被覆盖。

## 周期推理

每1000个optimizer更新调用原生 MoT visualize：seed10235、20步去噪、当前训练batch。配置最多2行，bs1时实际1行。

`vis/` 中每组产物包括 `step*_row*.mp4`、`*_actions.npz`、`*_sample.json`、`*_actions.png` 和 `*_actions_physical.png`。视频为GT/预测对比；NPZ保留动作mask，PNG由单个CPU进程在完整样本落盘后生成。手动补绘使用：

```bash
source scripts/env.sh
"$PYTHON" -m tools.render_action_curves --vis-dir /path/to/run/vis --once
```

视频、曲线和 dataset snapshot 不包含可恢复的模型训练状态；续训使用完整 checkpoint 目录。

## VGA-35B

VGA-35B 分两阶段训练：阶段 A 用 `configs/models/vga_35b/stage_a.yaml` 训练视频 LoRA；阶段 B 用 `stage_b.yaml`，在阶段 A 导出的视频 LoRA 之上训练动作专家。英文说明见根 README 的 [Train VGA-35B](../README.md#5-train-vga-35b)。

### 环境与资产

训练环境中还需安装 `wm-infer` 及其 `fa4` 依赖，因为训练代码导入共享的 VGA-35B 模型代码。在仓库根目录下执行：

```bash
"$PYTHON" -m pip install './wm-infer[fa4]'
```

`scripts/train.sh` 使用 `$PYTHON` 运行，需设为训练环境的解释器，例如根 README [安装训练环境](../README-zh.md#2-安装训练环境) 中的 `export PYTHON=.venv/bin/python`。训练需要大显存 GPU；显存占用随 recipe 中的 `max_tokens_per_pack` 变化，显存不足时调小。

| 变量 | 用途 |
| --- | --- |
| `VGA_35B_ASSETS` | `<asset-root>`：含 MiniMax-H3 快照的 `FL2VA/` 目录、`silence_audio_latents.safetensors` 和 `action_stats.json`，后两者格式与权重目录中的相同 |
| `VGA_35B_MANIFEST` | 事件清单 |
| `VGA_35B_VIDEOS` | 视频根目录；清单中的视频路径相对于它 |
| `VGA_35B_OUTPUT` | 当前阶段的输出目录 |
| `VGA_35B_STAGE_A` | 阶段 B 使用的阶段 A 导出目录 |

按 [VGA-35B 推理指南](../wm-infer/docs/vga-35b.zh-CN.md#准备权重和配套文件) 下载权重和 FL2VA 文件后，把 `checkpoints/vga_35b/` 中的 `silence_audio_latents.safetensors` 和 `action_stats.json` 复制到 `assets/minimax-h3/`，即可把 `assets/minimax-h3` 的绝对路径作为 `<asset-root>`。

### 阶段 A

```bash
export VGA_35B_ASSETS=<asset-root>
export VGA_35B_MANIFEST=<event-manifest>
export VGA_35B_VIDEOS=<video-root>
export VGA_35B_OUTPUT=<stage-a-output>
NPROC_PER_NODE=<gpus-per-node> bash scripts/train.sh configs/models/vga_35b/stage_a.yaml --log_to_file
```

将阶段 A 检查点的 EMA 权重导出为 fp32 视频 LoRA：

```bash
"$PYTHON" -m wall_x.model.vga_35b.export --checkpoint <stage-a-checkpoint> --ema --dtype fp32 --out <stage-a-export>
```

### 阶段 B

使用相同的资产启动。`VGA_35B_MANIFEST` 指向的行须带有[事件清单](#事件清单)中所述的阶段 B 字段。

```bash
export VGA_35B_STAGE_A=<stage-a-export>
export VGA_35B_OUTPUT=<stage-b-output>
NPROC_PER_NODE=<gpus-per-node> bash scripts/train.sh configs/models/vga_35b/stage_b.yaml --log_to_file
```

### 续训

检查点保存可训练权重以及优化器、EMA 和数据状态；冻结权重始终从 `VGA_35B_ASSETS` 读取，阶段 B 还从 `VGA_35B_STAGE_A` 读取。继续训练某个阶段时，在该阶段 recipe 的 `checkpoint:` 下加 `resume_from: <checkpoint-dir>`，指向它的某个检查点目录，而不是单个模型文件。

### 导出

两个阶段导出到同一个推理权重目录：视频 LoRA 来自阶段 A，动作专家、`config.yaml`、统计参数和静音 latent 来自阶段 B。

```bash
"$PYTHON" -m wall_x.model.vga_35b.export --checkpoint <stage-a-checkpoint> --ema --out <my-weights-dir>
"$PYTHON" -m wall_x.model.vga_35b.export --checkpoint <stage-b-checkpoint> --ema --out <my-weights-dir>
```

未指定 `--sigma-star-seed` 时，阶段 B 导出的 `config.yaml` 中 `sigma_star_seed` 为 0；发布的权重使用另一个值，见其 `config.yaml`。推理时用 `--weights` 传入该目录。

### 事件清单

清单每行描述一个训练事件，字段见 `wall_x/data/backends/vga_35b/build.py` 的文档字符串。其中 `skip` 是片段在保留帧中的取帧间隔（为 1 时取第 0、1、2、3…帧，为 2 时取第 0、2、4、6…帧），`text_tokens` 是打包成本中的文本部分。阶段 B 的行必须使用 `skip` 2，这是推理时的取帧间隔；取其他值时阶段 B 训练会报错停止。阶段 B 的行还给出 `embodiment`（取 `embodiment_0`、`embodiment_1`、`embodiment_2` 或 `embodiment_3`）、`actions` 和 `gripper_range`。训练时每只手的夹爪读数按 `gripper_range` 中该手的 `[lo, hi]` 映射到 [-1, 1]，所以推理所用 `action_stats.json` 中的夹爪列（从 0 计数，左手第 9 列、右手第 19 列）的 `min` 须等于该手的 `lo`，`delta` 须等于该手的 `hi - lo`。recipe 的 `sources` 列出清单，每个清单带有采样权重。
