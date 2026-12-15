# Uni 推理

[英文版](uni.md) · [快速启动](quickstart.zh-CN.md#uni)

## 安装

准备一张 CUDA GPU 和 Python 3.10 或更高版本。从源码安装时，进入仓库的 `wm-infer/` 或解压后的源码包根目录。从 `.whl` 安装时，在工作目录保留同版本源码里的 `examples/` 和 `docs/examples/`，目录结构照原样复制。后续命令都在同一工作目录运行。

如需新建环境，在工作目录创建并激活。

```bash
python3 -m venv .venv
. .venv/bin/activate
```

### 从源码安装

```bash
python -m pip install '.[uni]'
```

### 从 .whl 安装

将示例中的文件名换成下载的 `.whl` 路径，保留 `[uni]` 以安装 Uni 所需依赖。

```bash
python -m pip install './wm_infer-0.1.0-py3-none-any.whl[uni]'
```

### 检查 BF16 支持

Uni 权重需要 GPU 在硬件上执行 BF16 运算。在装好依赖的环境中运行检查，输出 `True` 表示当前 GPU 满足要求。

```bash
python -c "import torch; print(torch.version.cuda is not None and torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False))"
```

## 准备权重和配套文件

从 Hugging Face 下载 [Uni 权重和配置](https://huggingface.co/x-square-robot/wall-wm-2.0/tree/main/uni)。命令会把 `model.safetensors` 和 `config.yml` 放到 `checkpoints/uni/`。

```bash
hf download x-square-robot/wall-wm-2.0 --include 'uni/*' --local-dir checkpoints
```

将目录传给 `--weights`，程序会自动读取这两个文件。如果只有原来的权重文件，直接传入文件路径即可使用内置模型配置。

用下面的命令准备 Wan 视频编解码器 `assets/wan/Wan2.2_VAE.pth`、文本编码器 `assets/wan/models_t5_umt5-xxl-enc-bf16.pth` 和 `assets/wan/google/umt5-xxl/` 下的分词器。已为 VGA 下载同一套文件时，可以直接共用。 [Wan 文件列表](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/921dbaf3f1674a56f47e83fb80a34bac8a8f203e)

```bash
python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    "Wan-AI/Wan2.2-TI2V-5B",
    revision="921dbaf3f1674a56f47e83fb80a34bac8a8f203e",
    allow_patterns=["Wan2.2_VAE.pth", "models_t5_umt5-xxl-enc-bf16.pth", "google/umt5-xxl/*"],
    local_dir="assets/wan",
)
PY
```

配套文件放在其他目录时，运行推理时用 `--asset-dir` 指定该目录。

## 运行示例

示例脚本把预先拼接好的三路相机画面和任务开始时的历史标记写入输入文件。示例输入生成一次即可，每次预测使用新的输出目录。

```bash
python examples/generate_observations.py uni uni-observations
wm-infer run --config uni --weights checkpoints/uni \
  --instruction 'Place the cup on the tray' \
  --input uni-observations/window-0.npz \
  --output uni-output
```

Uni 默认用 10 步去噪，同时预测动作和视频。`uni-output/video.mp4` 保存预测的 9 帧视频。`uni-output/action.npy` 原样保存模型预测值，形状为 `[32, 26]`，每行对应一步动作。要将这些数值换算成机器人使用的单位，需要所用权重对应的列定义和换算规则。

![Uni 的视频和动作分支在 10 步联合去噪中交换信息，结果分别保存为 video.mp4 和 action.npy](figures/uni-inference.png)

## 观测格式

使用 `--config uni` 时，将三路相机图像拼成一张当前画面，以 NumPy `float32` 数组或 `.npy` 文件传入，形状为 `[384, 320, 3]`，RGB 像素值范围为 `[-1, 1]`。将五张历史画面从早到晚堆叠到 `history_frames`，形状为 `[5, 384, 320, 3]`。

如果当前画面是第 `p` 帧，分别向前取 `160`、`128`、`96`、`64` 和 `32` 帧。这些是录像中的实际帧号。模型另用 `[0, 8, 16, 24, 32]` 表示五个历史位置。

例如，录像从第 `0` 帧编号，当前画面是第 `160` 帧，可以这样填写。

| 字段 | 示例值 |
| --- | --- |
| `history_current_episode_position` | `160` |
| `history_episode_positions` | `[0, 32, 64, 96, 128]` |
| `history_temporal_ids` | `[0, 8, 16, 24, 32]` |
| `history_valid` | `[True, True, True, True, True]` |

如果某个历史位置在第 `0` 帧之前，用录像首帧填充，并把该位置的 `history_valid` 设为 `False`。使用 `--input` 时，把当前画面 `image` 和五个历史字段放在同一个 `.npz` 文件里。分开存储时，用 `--image` 传当前画面，用 `--history-npz` 传历史文件。

## 使用自己的相机

上面的示例脚本会生成可直接传给 Uni 的输入。使用自己的相机时，已有符合[观测格式](#观测格式)的拼接图可以直接使用。

从原始相机图像准备输入时，可以参考下面的流程。取同一时刻的正面、左腕、右腕三张 RGB 图。尺寸均为高 × 宽。

1. 将每张 `uint8` 图像缩放到 240 × 320。
2. 转为 `float32` 后，将正面图缩放到 256 × 320，左右腕图各缩放到 128 × 160。
3. 上方放正面图，下方从左到右放左腕图、右腕图。用 `rgb / 255.0 * 2.0 - 1.0` 将像素换算到 `[-1, 1]`，以 NumPy `float32` 保存，保留第二次缩放得到的小数。每张历史画面也按这三步处理。

参考流程在 CPU 上完成第一次缩放，在 GPU 上完成第二次。两次都用带抗锯齿的双线性插值，第二次设置 `align_corners=False` 和 `antialias=True`。

从录像开头预测时，在 `history_valid` 中将五个位置都标为无效。从录像中途开始时，按上面的帧号填入已有的历史画面。

## 使用其他 Uni 权重

要切换预测任务，请使用自定义推理配置。将兼容的单个权重文件 `model.safetensors` 和配套模型配置 `model-config.yaml` 放到 `checkpoints/uni-custom/`。把下面的推理配置保存为 `checkpoints/uni-custom/recipe.yaml`，并把这个路径传给 `--config`。`weights` 或命令行的 `--weights` 指向权重文件或完整导出目录。`model_config` 指向描述模型的配套配置文件。

```yaml
model_type: uni
weights: model.safetensors
model_config: model-config.yaml
asset_dir: ../../assets/wan
```

如果配套文件为 `config.json`，将 `model_config` 写为 `config.json`，`weights` 指向 `model.safetensors`。完整导出的目录包含 `model.safetensors`、`config.json`、`provenance.json`、`sha256.json` 和 `COMPLETE`。加载完整导出时，把 `weights` 指向目录，并省略 `model_config`。

### 查看生效配置

检查推理配置，并查看应用额外参数后的设置。

```bash
wm-infer config validate --config checkpoints/uni-custom/recipe.yaml --dump-effective
```

推理配置里的相对路径以该 YAML 文件所在目录为基准。命令行和 Python 参数可以覆盖 YAML 中的设置，它们传入的相对路径以当前工作目录为基准。`--dump-effective` 也以当前工作目录为基准打印路径。配套模型配置中引用的 Wan 文件以该配置文件所在目录为基准。

### 准备观测

准备 `uni-custom-observations/window-0.npz`。`image` 是一张 RGB `uint8` 图像，尺寸由配套模型配置指定。查看同一配置的 `model.num_history_frames`。值为 `5` 时，还要提供五帧历史画面。值为 `0` 或未填写时，只需当前画面。

需要历史时，按 `model.history_sampling` 填写上面列出的五个历史字段。`sparse` 按间隔取帧，`anchor_recent` 用首帧搭配近期帧。使用 `--input` 时，将这些字段与 `image` 存在同一份 `.npz` 文件。分开存储时，用 `--image` 传当前画面，用 `--history-npz` 传历史文件。在 Python 中，把历史字典或 `.npz` 路径放在请求的 `history` 字段。 [历史字段示例](#观测格式)

### 选择预测任务

```bash
wm-infer run --config checkpoints/uni-custom/recipe.yaml --mode ti2va \
  --instruction 'Place the cup on the tray' \
  --input uni-custom-observations/window-0.npz \
  --output uni-custom-joint
```

用 `--mode` 选择任务，用 `--output` 指定新的输出目录。Python 中可给 `predict` 传入 `mode`。

| 任务 | 输出 | 额外输入 |
| --- | --- | --- |
| `ti2va` | 同时预测动作和视频 | — |
| `ti2a` | 预测动作 | — |
| `ti2v` | 预测视频 | — |
| `tia2v` | 根据给定动作预测视频 | `--condition-action` |
| `tiv2a` | 根据给定视频预测动作 | `--condition-video` |
| `tiav` | 先预测动作，再根据动作预测视频 | — |
| `tiva` | 先预测视频，再根据视频预测动作 | — |

### 给定动作或视频再预测

第一条命令使用上一步生成的动作文件。传入自己的动作时，数组形状为 `[32, D]`，`D` 取自配套模型配置中的 `model.action_dim`。每列的顺序和单位按所用权重的动作格式填写。如果模型配置了动作数值换算，程序会对输入应用这些规则。第二条命令需要将 9 帧符合配置尺寸的 RGB `uint8` 图像保存到 `uni-custom-observations/video.npy`。

```bash
wm-infer run --config checkpoints/uni-custom/recipe.yaml --mode tia2v \
  --instruction 'Place the cup on the tray' \
  --input uni-custom-observations/window-0.npz \
  --condition-action uni-custom-joint/action.npy \
  --output uni-custom-video

wm-infer run --config checkpoints/uni-custom/recipe.yaml --mode tiv2a \
  --instruction 'Place the cup on the tray' \
  --input uni-custom-observations/window-0.npz \
  --condition-video uni-custom-observations/video.npy \
  --output uni-custom-actions
```

两条命令的输出分别是 `uni-custom-video/video.mp4` 和 `uni-custom-actions/action.npy`。`tiv2a` 也可以用条件视频首帧作为当前图像。

Python API 根据任务返回 `uint8` 视频帧或浮点动作数组，联合任务返回两者。模型配置了动作数值换算时，程序会将结果还原到动作单位。使用 `identity` 时直接返回模型数值。命令行将相应结果写入 `action.npy`、`video.npy` 和 `video.mp4`，并将运行设置写入 `run.json`。每次运行请使用新的输出目录。

`run.json` 中的路径以启动命令时的工作目录为基准。其中模型配置快照里的路径以对应配置文件所在目录为基准。

### 查看模型中间结果

沿用上面的自定义配置和示例输入，选择只接收当前画面的权重，即 `model.num_history_frames` 为 `0` 或未设置。示例直接调用 `pipeline.model.sample`，读取模型动作数值和每次去噪记录的中间结果。

```python
import numpy as np
import torch

from wm_infer import create_pipeline

with create_pipeline("checkpoints/uni-custom/recipe.yaml") as pipeline, torch.no_grad():
    model = pipeline.model
    with np.load("uni-custom-observations/window-0.npz", allow_pickle=False) as observation:
        image = torch.from_numpy(observation["image"]).permute(2, 0, 1).unsqueeze(0)
    image = image.to(device=model.device, dtype=torch.float32) / 255.0 * 2.0 - 1.0
    context, mask = model.encode_prompt("Place the cup on the tray")
    action_positions = torch.zeros(1, 32, 3)
    action_positions[0, :, 0] = torch.arange(1, 33).float() / 4.0
    result = model.sample(
        input_image=image,
        context=context,
        context_mask=mask,
        video_temporal_position_ids=torch.tensor([[0, 4, 8]]),
        action_rope_position_ids=action_positions,
        mode="ti2va",
        num_inference_steps=pipeline.config.steps,
        seed=pipeline.config.seed,
        tiled=pipeline.config.tiled,
        return_trace=True,
    )

print(tuple(result["action"].shape))
print(len(result["trace"]))
```

输出的第一行是 `(1, 32, D)`，第二行是 `result["trace"]` 保存的去噪记录条数。
