# VGA-35B

[英文版](vga-35b.md) · [快速启动](quickstart.zh-CN.md#vga-35b)

## 安装

VGA-35B 需要一张 CUDA GPU 和 Python 3.10 或更高版本。默认 64 帧时，一次预测的显存峰值约为 144 GB（`nvidia-smi` 读数）；158 帧时最高约 163 GB。

VGA-35B 使用 FlashAttention 4，因此还需安装 `fa4` 依赖，该依赖面向 CUDA 13 环境。从源码安装时，进入仓库的 `wm-infer/` 或解压后的源码包根目录。从 `.whl` 安装时，在工作目录保留同版本源码中的 `examples/` 和 `docs/examples/`，目录结构照原样复制。后续命令都在同一工作目录运行。

### 从源码安装

```bash
python -m pip install '.[vga_35b,fa4]'
```

### 从 .whl 安装

请把示例文件名替换为下载的 wheel 文件路径。

```bash
python -m pip install './wm_infer-0.1.0-py3-none-any.whl[vga_35b,fa4]'
```

## 准备权重和配套文件

从 Hugging Face 下载 VGA-35B 权重，保存到 `checkpoints/vga_35b/`：

```bash
hf download x-square-robot/wall-wm-2.0 --include 'vga_35b/*' --local-dir checkpoints
```

```text
checkpoints/vga_35b/
├── config.yaml                        # LoRA 强度与采样设置
├── video_lora.safetensors             # 视频 LoRA，与底座权重分开保存
├── action_expert.safetensors          # 动作专家
├── action_stats.json                  # 各机型的动作换算参数
├── silence_audio_latents.safetensors  # 静音音频 latent
├── LICENSE                            # MiniMax H3 Community License Agreement
└── NOTICE
```

使用 `--weights checkpoints/vga_35b` 传入该目录。如果使用自己训练的权重，按[训练](#训练)中的步骤导出到一个包含同样五个模型文件的目录，并传入该目录。

MiniMax-H3 FL2VA 文件约占 134 GiB 磁盘空间。下载命令如下：

```bash
hf download MiniMaxAI/MiniMax-H3 --include 'FL2VA/*' \
  --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc --local-dir assets/minimax-h3
```

`--revision` 是读取文件所用的 Hugging Face commit，已固定为 `12253298adb81e36757eabebb81d2ba1c0cc70cc`（2026-11-24 的快照）；只有换成同样包含 `FL2VA/` 文件的其它 commit 时才需要修改。使用 `--asset-dir assets/minimax-h3/FL2VA` 传入。VGA-35B 读取其中分片保存的 `transformer/`、`text_encoder/` 中的 Qwen3-VL-32B 文本编码器、`processor/` 和 `video_vae/source/model.safetensors`。

### 许可

`vga_35b/` 下的权重是 MiniMax-H3 的衍生模型（Model Derivative），适用 MiniMax H3 Community License Agreement，`LICENSE` 和 `NOTICE` 在同一目录。MiniMax-H3 FL2VA 文件适用同一许可证，其中的文本编码器 Qwen3-VL-32B 适用 Apache 2.0 许可证。该许可证仅在适用地域（Applicable Territory）内有效，即全球范围，但不包括欧盟、英国、大韩民国和美利坚合众国。再分发时须随附许可证副本和 NOTICE 文件。再分发还须满足许可证第 III 节的其他要求；商业使用须遵守第 IV 节的附加条款，其中年收入超过 2000 万美元的商业产品和服务须事先取得 MiniMax 的书面授权。使用这些权重及其输出时，须遵守许可证第 V 节的使用限制和附件 A 的可接受使用政策（Acceptable Use Policy）。

## 运行 VGA-35B

先生成一份示例观测，再从中预测一个事件。每次运行都使用新的输出目录。

```bash
python examples/generate_observations.py vga_35b vga-35b-observations --windows 1
wm-infer run --config vga_35b --weights checkpoints/vga_35b \
  --asset-dir assets/minimax-h3/FL2VA \
  --dataset-type embodiment_0 \
  --instruction 'Place the cup on the tray' \
  --input vga-35b-observations/window-0.npz \
  --output vga-35b-output
```

每次调用根据一条指令和一份观测预测一个事件：该事件的视频，以及按开环方式执行的动作序列。

`--dataset-type` 选择机型，必须是 `embodiment_0`、`embodiment_1` 或 `embodiment_2`。`--frames` 设置视频帧数，取值 13 到 158，默认 64；视频自编码器无法精确解码的值会向上取到下一个支持的长度。`--seed` 设置采样噪声（视频、音频和 C 块）的种子，默认 1；`--action-seed` 设置动作采样器的种子，默认 2。`--frames` 和 `--action-seed` 会在 `wm-infer run --config vga_35b --help` 中列出。

传入多个 `--input` 文件时，每个文件单独预测，互不影响，结果依次写入输出目录下的 `window-0000/`、`window-0001/` 等子目录。

## 观测与输出

每次预测需要一条指令，以及同一时刻采集的图像和手臂数据。`views` 按正面、左腕、右腕的顺序保存三张 RGB `uint8` 图像。三张图会拼成一张 576 × 512 的拼图：正面画面（384 × 512）在上，两路腕部画面（各 192 × 256）在下方并排；尺寸不同的图像会缩放到对应位置的大小。

`state` 的前 10 个值对应左臂，后 10 个值对应右臂。每条手臂依次填入 XYZ 位置（米）、旋转矩阵前两行的六个数，以及按权重约定单位记录的夹爪读数。模型相对于该位姿预测动作，`action.npy` 再把它们换回 `state` 的坐标系。

指令按训练文本的方式规范化：下划线换成空格，去掉开头的帧范围（如 `Frames 10-40:`）和 HTML 标签，`<Cup>`、`*Cup*`、`**Cup**` 这类标题标记去掉标记、保留文字，并去掉末尾的 `.`、`;`、`,` 和 `:`。为 `N/A` 或不含字母和数字、含 CJK 或全角字符、或提及帧号的指令会被拒绝。

输出目录包含 `action.npy`、`normalized_action.npy`、`local_action.npy` 和 `video.npy`，三个动作文件均为 float32。`action.npy` 保存双臂的目标位姿，与输入 `state` 处于同一坐标系，每个动作步占一行，形状为 `[2 × (frames − 1), 20]`，其中 frames 是取整后的帧数。默认 64 帧时为 126 行。

`normalized_action.npy` 是裁剪到 [-1, 1] 的模型输出，`local_action.npy` 是数值换算后、相对于 `state` 中位姿的同一输出。`video.npy` 保存预测的帧，为 `uint8` RGB 图像，形状为 `[frames, 576, 512, 3]`。

### 动作的数值换算

`action_stats.json` 保存每个机型的数值换算参数。`--dataset-type` 选择其中一组，且必须指定。每组给出模型使用的机型编号 `id`，并对每个动作步、20 列中的每一列给出最小值 `min` 和范围 `delta`；模型在 [-1, 1] 内的输出线性映射到 `min` 到 `min + delta`。使用 `--stats-file` 可读取其他统计文件。

## 在 Python 中预测

每次 `predict` 调用处理一个事件，因此 VGA-35B 不需要保存前一次预测的状态。请在生成 `vga-35b-observations/` 的目录中运行以下示例。

```python
import numpy as np

from wm_infer import create_pipeline

with create_pipeline("vga_35b", weights="checkpoints/vga_35b", asset_dir="assets/minimax-h3/FL2VA",
                     dataset_type="embodiment_0") as pipeline:
    with np.load("vga-35b-observations/window-0.npz", allow_pickle=False) as observation:
        request = dict(observation)
    request["instruction"] = "Place the cup on the tray"
    result = pipeline.predict(request)

print(result["action"].shape, result["video"].shape)
```

默认 64 帧时，示例输出为 `(126, 20) (64, 576, 512, 3)`。结果中还包含 `normalized_action`、`local_action` 和 `latents`。

## 训练

训练在仓库的训练环境中进行，并需要把 `wm-infer` 及其 `fa4` 依赖安装到该环境中，因为训练代码会导入共享的 VGA-35B 模型代码。在仓库根目录下安装：

```bash
python -m pip install './wm-infer[fa4]'
```

`scripts/train.sh` 使用 `$PYTHON` 运行；请把它设为训练环境的解释器，例如仓库 README 中的 `export PYTHON=.venv/bin/python`。

训练需要大显存 GPU。显存占用随配方中的 `max_tokens_per_pack` 变化，显存不足时可以调小。

训练分两个阶段。阶段 A 使用 `configs/models/vga_35b/stage_a.yaml` 训练视频 LoRA。阶段 B 使用 `stage_b.yaml`，在阶段 A 导出的视频 LoRA 之上训练动作专家。先设置配方读取的变量，再启动阶段 A。`<asset-root>` 下放快照的 `FL2VA/` 目录、`silence_audio_latents.safetensors` 和 `action_stats.json`，后两者的格式与权重目录中的相同。按上文下载后，把 `checkpoints/vga_35b/` 中的 `silence_audio_latents.safetensors` 和 `action_stats.json` 复制到 `assets/minimax-h3/`，并以 `assets/minimax-h3` 作为 `<asset-root>`。清单中的视频路径相对于 `<video-root>`：

```bash
export VGA_35B_ASSETS=<asset-root>
export VGA_35B_MANIFEST=<event-manifest>
export VGA_35B_VIDEOS=<video-root>
export VGA_35B_OUTPUT=<stage-a-output>
NPROC_PER_NODE=<gpus-per-node> bash scripts/train.sh configs/models/vga_35b/stage_a.yaml --log_to_file
```

将阶段 A 检查点的 EMA 权重导出为 fp32 视频 LoRA：

```bash
python -m wall_x.model.vga_35b.export --checkpoint <stage-a-checkpoint> --ema --dtype fp32 --out <stage-a-export>
```

检查点保存可训练权重以及优化器、EMA 和数据状态；冻结的权重始终从 `VGA_35B_ASSETS` 读取，阶段 B 还从 `VGA_35B_STAGE_A` 读取。继续训练某个阶段时，在该阶段配方的 `checkpoint:` 下加 `resume_from: <checkpoint-dir>`，指向它的某个检查点目录，而不是单个模型文件。

然后使用相同的资源启动阶段 B。`VGA_35B_MANIFEST` 指向的行须带有下文所述的阶段 B 字段。

```bash
export VGA_35B_STAGE_A=<stage-a-export>
export VGA_35B_OUTPUT=<stage-b-output>
NPROC_PER_NODE=<gpus-per-node> bash scripts/train.sh configs/models/vga_35b/stage_b.yaml --log_to_file
```

将两个阶段导出到同一个推理用的权重目录中。视频 LoRA 来自阶段 A，动作专家、`config.yaml`、统计参数和静音 latent 来自阶段 B：

```bash
python -m wall_x.model.vga_35b.export --checkpoint <stage-a-checkpoint> --ema --out <my-weights-dir>
python -m wall_x.model.vga_35b.export --checkpoint <stage-b-checkpoint> --ema --out <my-weights-dir>
```

未指定 `--sigma-star-seed` 时，阶段 B 导出的 `config.yaml` 中 `sigma_star_seed` 为 0；发布的权重使用另一个值，见其 `config.yaml`。

事件清单的每一行描述一个训练事件，字段见 `wall_x/data/backends/vga_35b/build.py` 的文档字符串。其中 `skip` 是片段在保留帧中的取帧间隔，`text_tokens` 是打包成本中的文本部分。阶段 B 的行还给出 `embodiment`（取 `embodiment_0`、`embodiment_1`、`embodiment_2` 或 `embodiment_3`）、`actions` 和 `gripper_range`。训练时每只手的夹爪读数按 `gripper_range` 中该手的 `[lo, hi]` 映射到 [-1, 1]，所以推理所用 `action_stats.json` 中的夹爪列（从 0 计数，左手为第 9 列，右手为第 19 列）的 `min` 须等于该手的 `lo`，`delta` 须等于该手的 `hi - lo`。配方的 `sources` 列出清单，每个清单带有采样权重。
