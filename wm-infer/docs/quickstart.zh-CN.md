# 快速启动

准备一张 CUDA GPU 和 Python 3.10 或更高版本。选择一个模型，按下文下载它的权重和配套文件。示例脚本会生成包含相机画面和其他所需数据的 `.npz` 文件。

各模型都把动作保存为 NumPy 数组 `action.npy`。每一行对应一步动作，每列的含义由所用模型决定。

## 安装

从源码安装时，进入仓库的 `wm-infer/` 目录或解压后的源码包根目录。使用 `.whl` 安装包时，从同版本源码复制 `examples/` 和 `docs/examples/` 到工作目录，保留相对路径。

如需新建 Python 环境，在工作目录中创建并激活。

```bash
python -m venv .venv
. .venv/bin/activate
```

### 从源码安装

在源码目录中执行对应模型的命令。方括号里的名称用来选择该模型所需的依赖。

| 模型 | 安装命令 |
| --- | --- |
| Uni | `python -m pip install '.[uni]'` |
| VAP | `python -m pip install '.[vap]'` |
| VGA | `python -m pip install '.[vga]'` |
| VGA-35B | `python -m pip install '.[vga_35b,fa4]'` |

### 从 .whl 安装

传入下载好的 `.whl` 安装包路径。加上 `[uni]`、`[vap]`、`[vga]` 或 `[vga_35b,fa4]` 以安装对应模型的依赖。

```bash
python -m pip install './wm_infer-0.1.0-py3-none-any.whl[uni]'
```

安装后留在同一工作目录。如果 Hugging Face 要求登录，请先运行 `hf auth login`，使用有读取权限的账号登录。示例输入只需生成一次，每次预测都使用新的输出目录。

## Uni

发布的 Uni 权重要求 CUDA GPU 能在硬件上执行 BF16 运算。安装依赖后，在同一 Python 环境运行下面的检查。输出 `True` 表示当前 CUDA 显卡满足这项要求。

```bash
python -c "import torch; print(torch.version.cuda is not None and torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False))"
```

从 Hugging Face 下载 [Uni 权重和配置](https://huggingface.co/x-square-robot/wall-wm-2.0/tree/main/uni)。命令会把 `model.safetensors` 和 `config.yml` 放到 `checkpoints/uni/`。

```bash
hf download x-square-robot/wall-wm-2.0 --include 'uni/*' --local-dir checkpoints
```

接着将 [Wan 配套文件](#下载-wan-配套文件)下载到 `assets/wan/`。如果已为 VGA 下载过，可直接共用。

### 给一份观测，同时预测动作和视频

脚本会生成一张由三路相机画面拼成的示例图，并填好任务刚开始时的历史字段。运行一次就能得到动作和视频。

```bash
python examples/generate_observations.py uni uni-observations
wm-infer run --config uni --weights checkpoints/uni \
  --instruction 'Place the cup on the tray' \
  --input uni-observations/window-0.npz \
  --output uni-output
```

打开 `uni-output/video.mp4` 查看预测的 9 帧视频。`uni-output/action.npy` 直接保存模型预测的 32 步动作，每步有 26 个值。 [Uni 输入与输出格式](uni.zh-CN.md)

## VAP

从 Hugging Face 下载 [VAP 权重、配置和动作统计文件](https://huggingface.co/x-square-robot/wall-wm-2.0/tree/main/vap)，保存到 `checkpoints/vap/`。

```bash
hf download x-square-robot/wall-wm-2.0 --include 'vap/*' --local-dir checkpoints
```

再将 [Qwen 文本编码器和分词器](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a)下载到 `checkpoints/vap/qwen/`。

```bash
hf download Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a \
  --local-dir checkpoints/vap/qwen
```

### 用当前观测预测接下来 32 步动作

第一份输入包含三路相机画面，以及双臂当前的位置、朝向和夹爪读数。

```bash
python examples/generate_observations.py vap vap-observations
wm-infer run --config vap/ar --weights checkpoints/vap \
  --instruction 'Place the cup on the tray' \
  --input vap-observations/window-0.npz \
  --output vap-output
```

读取 `vap-output/action.npy` 查看预测的双臂目标，数组形状为 `[32, 20]`。位置和朝向使用与输入位姿相同的坐标系。

### 拿到下一组观测后，继续预测动作

使用上一步生成的两份文件。第二份还包含两次预测之间采集的画面和双臂实测位姿。命令依次读取两份文件，并保留第一份输入供下一轮使用。

```bash
wm-infer run --config vap/ar --weights checkpoints/vap \
  --instruction 'Place the cup on the tray' \
  --input vap-observations/window-0.npz \
  --input vap-observations/window-1.npz \
  --output vap-sequence
```

第二次预测的 32 步动作保存在 `vap-sequence/window-0001/action.npy`。 [观测格式和逐次传入数据的 Python 示例](vap.zh-CN.md)

## VGA

从 Hugging Face 下载 [VGA 模型文件](https://huggingface.co/x-square-robot/wall-wm-2.0/tree/main/vga)。命令会把权重、配置以及位姿和动作的统计文件放到 `checkpoints/vga/`。

```bash
hf download x-square-robot/wall-wm-2.0 --include 'vga/*' --exclude 'vga/*/*' --local-dir checkpoints
```

接着将 [Wan 配套文件](#下载-wan-配套文件)下载到 `assets/wan/`。如果已为 Uni 下载过，可直接共用。

### 生成第一个视频计划，并预测动作

先生成四份连续输入供示例使用。下面的命令读取第一份。VGA 先预测接下来的场景画面，把这份预测作为视频计划来指导 32 步动作。

```bash
python examples/generate_observations.py vga vga-observations --windows 4
wm-infer run --config vga --weights checkpoints/vga \
  --instruction 'Place the cup on the tray' \
  --input vga-observations/window-0.npz \
  --output vga-output
```

读取 `vga-output/action.npy` 查看预测的双臂目标，数组形状为 `[32, 20]`。位置和朝向使用与输入位姿相同的坐标系。

### 继续预测，观察模型何时重新规划

这条命令在同一个会话中依次读取四份文件。每轮预测都会返回 32 步动作，示例文件按执行前 24 步后发起下一轮的方式准备。后续文件包含这 24 步期间采集的画面和第 24 步结束时的双臂位姿。

```bash
wm-infer run --config vga --weights checkpoints/vga \
  --instruction 'Place the cup on the tray' \
  --input vga-observations/window-0.npz \
  --input vga-observations/window-1.npz \
  --input vga-observations/window-2.npz \
  --input vga-observations/window-3.npz \
  --output vga-sequence
```

每次预测都会生成一组新动作。

| 预测顺序 | 使用的观测 | 视频计划 | 动作文件 |
| --- | --- | --- | --- |
| 第一次 | `window-0.npz` | 建立第一个计划 | `vga-sequence/window-0000/action.npy` |
| 第二次 | `window-1.npz` | 沿用第一个计划 | `vga-sequence/window-0001/action.npy` |
| 第三次 | `window-2.npz` | 沿用第一个计划 | `vga-sequence/window-0002/action.npy` |
| 第四次 | `window-3.npz` | 根据新观测重新规划 | `vga-sequence/window-0003/action.npy` |

用 `cat vga-sequence/window-*/run.json` 查看每轮的 `replanned` 字段。值为 `true` 表示模型在这一轮重新预测了后续画面。 [使用自己的观测和数值换算参数](vga.zh-CN.md)

## VGA-35B

VGA-35B 需要一张 CUDA GPU，并需安装 `vga_35b` 和 `fa4` 依赖。默认 64 帧时，一次预测的显存峰值约为 144 GB（`nvidia-smi` 读数）。

从 Hugging Face 下载 [VGA-35B 权重和配置](https://huggingface.co/x-square-robot/wall-wm-2.0/tree/main/vga_35b)，保存到 `checkpoints/vga_35b/`。

```bash
hf download x-square-robot/wall-wm-2.0 --include 'vga_35b/*' --local-dir checkpoints
```

接着将 MiniMax-H3 FL2VA 底座文件下载到 `assets/minimax-h3/`，约占 134 GiB 磁盘空间。

```bash
hf download MiniMaxAI/MiniMax-H3 --include 'FL2VA/*' \
  --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc --local-dir assets/minimax-h3
```

两者都适用 MiniMax H3 Community License Agreement，FL2VA 文件中的文本编码器 Qwen3-VL-32B 除外，它适用 Apache 2.0 许可证；详见[推理指南的许可说明](vga-35b.zh-CN.md#许可)。

### 预测一个事件

先生成一份示例观测，再从中预测一个事件：该事件的视频，以及按开环方式执行的动作序列。

```bash
python examples/generate_observations.py vga_35b vga-35b-observations --windows 1
wm-infer run --config vga_35b --weights checkpoints/vga_35b \
  --asset-dir assets/minimax-h3/FL2VA \
  --dataset-type embodiment_0 \
  --instruction 'Place the cup on the tray' \
  --input vga-35b-observations/window-0.npz \
  --output vga-35b-output
```

读取 `vga-35b-output/action.npy` 查看预测的双臂目标。默认 64 帧时，数组形状为 `[126, 20]`。位置和朝向使用与输入位姿相同的坐标系。`vga-35b-output/video.npy` 保存预测的 64 帧画面。 [机型、帧数和输出文件](vga-35b.zh-CN.md)

## 下载 Wan 配套文件

Uni 和 VGA 共用 Wan 视频编解码器、UMT5 文本编码器和分词器。安装任意一个模型的依赖后，按需要下载一次。分词器文件会位于 `assets/wan/google/umt5-xxl/`。 [Wan2.2-TI2V-5B 文件列表](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/921dbaf3f1674a56f47e83fb80a34bac8a8f203e)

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

如果文件放在其他目录，运行 Uni 或 VGA 时用 `--asset-dir` 指定该目录。
