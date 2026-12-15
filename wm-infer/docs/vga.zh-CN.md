# VGA 推理

[英文版](vga.md) · [快速启动](quickstart.zh-CN.md#vga)

## 安装

准备一张 CUDA GPU 和 Python 3.10 或更高版本。从源码安装时，进入仓库的 `wm-infer/` 或解压后的源码包根目录。从 `.whl` 安装时，在工作目录保留同版本源码里的 `examples/` 和 `docs/examples/`，目录结构照原样复制。后续命令都在同一工作目录运行。

如需新建环境，在工作目录创建并激活。

```bash
python3 -m venv .venv
. .venv/bin/activate
```

### 从源码安装

```bash
python -m pip install '.[vga]'
```

### 从 .whl 安装

将示例中的文件名换成下载的 `.whl` 路径，保留 `[vga]` 以安装 VGA 所需依赖。

```bash
python -m pip install './wm_infer-0.1.0-py3-none-any.whl[vga]'
```

## 准备权重和配套文件

从 Hugging Face 下载 [VGA 模型文件](https://huggingface.co/x-square-robot/wall-wm-2.0/tree/main/vga/teacher)。命令会把权重、配置以及位姿和动作的统计文件放到 `checkpoints/vga/teacher/`。

```bash
hf download x-square-robot/wall-wm-2.0 --include 'vga/teacher/*' --local-dir checkpoints
```

保留下载后的目录结构。`mot_chunk_relative_stats_manifest.json` 中的 `resolved_stats_file` 指向配套的统计文件，相对路径以权重目录为基准。

用下面的命令准备 Wan 视频编解码器 `assets/wan/Wan2.2_VAE.pth`、文本编码器 `assets/wan/models_t5_umt5-xxl-enc-bf16.pth` 和 `assets/wan/google/umt5-xxl/` 下的分词器。已为 Uni 下载同一套文件时，可以直接共用。 [Wan 文件列表](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/921dbaf3f1674a56f47e83fb80a34bac8a8f203e)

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

## 运行 VGA 发布版权重

下面的命令使用 `vga/teacher`。先生成四份连续观测，供首次预测、沿用计划和重新规划的示例使用。示例输入生成一次即可，每次预测使用新的输出目录。

```bash
python examples/generate_observations.py vga vga-observations --windows 4
```

VGA 先预测接下来的相机画面，把这份预测作为视频计划来指导动作预测。发布版配置用 20 次去噪计算生成新计划。每轮动作预测用 20 次去噪计算，返回 32 步动作。每条命令从新会话开始，按顺序读取 `--input` 指定的文件。默认一份视频计划用于三轮动作预测，生成计划的那轮也计入其中。

![VGA 用一份视频计划指导三轮动作预测，然后根据新观测重新规划](figures/vga-planning.png)

示例模拟每轮执行前 24 步后发起下一轮预测。后续输入包含这 24 步期间的相机画面和第 24 步结束时的双臂位姿。

### 建立第一个视频计划

使用 32 GB 显卡时，可在下面的推理命令末尾加上 `--cpu-offload`，或在 Python 中给 `create_pipeline` 传入 `cpu_offload=True`。VGA 会把文本编码器和视频计划缓存放在系统内存中，按需传到显卡。除程序本身的内存外，本例的编码器约需 11 GiB，每份正在使用的视频计划约需 14 GiB。传输数据可能增加预测耗时。

```bash
wm-infer run --config vga/teacher --weights checkpoints/vga/teacher \
  --instruction 'Place the cup on the tray' \
  --input vga-observations/window-0.npz \
  --output vga-output
```

首批 32 步动作保存在 `vga-output/action.npy`。

### 沿用视频计划

```bash
wm-infer run --config vga/teacher --weights checkpoints/vga/teacher \
  --instruction 'Place the cup on the tray' \
  --input vga-observations/window-0.npz \
  --input vga-observations/window-1.npz \
  --input vga-observations/window-2.npz \
  --output vga-reuse
```

第二、三次预测沿用第一个计划，各自生成一组新动作。两组动作分别保存在 `vga-reuse/window-0001/action.npy` 和 `vga-reuse/window-0002/action.npy`。

### 根据新观测重新规划

```bash
wm-infer run --config vga/teacher --weights checkpoints/vga/teacher \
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

查看每轮的运行记录。字段 `replanned` 为 `true` 表示模型生成了新计划，四轮的值依次为 `true`、`false`、`false`、`true`。

```bash
cat vga-sequence/window-*/run.json
```

在支持 FlashAttention 4 的 CUDA 13 环境中，从源码或 `.whl` 安装包安装时，可用 `[vga,fa4]` 安装可选的加速依赖。

## 观测与输出

每次预测需要一条任务指令，以及同一时刻采集的相机画面和手臂数据。`views` 按正面、左腕、右腕的顺序保存三张 RGB `uint8` 图像。`state` 的前 10 个值对应左臂，后 10 个值对应右臂。每条手臂依次填入世界坐标下的 XYZ 位置（米）、旋转矩阵前两行的六个数，以及按权重约定单位记录的夹爪读数。

查看预测的双臂目标时，读取 `action.npy`，在 Python 中则读取 `result["action"]`。位置和朝向使用与输入 `state` 相同的坐标系。每个结果数组的形状都是 `[32, 20]`，每行对应一步预测动作。

`normalized_action` 保存模型尺度下的输出值。`local_action` 保存数值换算后的中间结果，坐标系由权重决定。对于用机器人机体为参考系描述动作变化的权重，VGA 会先把这些变化转换到世界坐标系，再计算最终的目标位姿。

### 位姿和动作的数值换算

权重附带的统计文件提供实测位姿和预测动作的数值换算参数。发布版权重会自动选择默认组。其他权重可以在清单中用 `default_dataset_type` 指定默认组。只有一组时会自动使用它。要切换到另一组，或程序无法自动选择时，从清单的 `dataset_types` 中选择名称，用命令行 `--dataset-type` 或 Python 参数 `dataset_type` 传入。这会同时选择位姿和动作的换算参数。如果权重附带夹爪标定，统计文件的 `_provenance.gripper_ratio_by_domain` 记录夹爪闭合和张开时的读数。

## 在 Python 中连续预测

观测陆续到达时，可以在 Python 中复用同一个会话。请在生成 `vga-observations/` 的工作目录中运行以下示例。它会读取前两份观测。

```python
import numpy as np

from wm_infer import create_pipeline

with create_pipeline("vga/teacher", weights="checkpoints/vga/teacher") as pipeline:
    session = pipeline.new_session(seed=42)
    for index in range(2):
        with np.load(f"vga-observations/window-{index}.npz", allow_pickle=False) as observation:
            request = dict(observation)
        request["instruction"] = request["instruction"].item()
        request["window_index"] = request["window_index"].item()
        result = pipeline.predict(request, session=session)

print(result["action"].shape)
```

最后一行打印第二次预测的动作数组形状 `(32, 20)`。

每轮都返回 32 步动作。示例输入按执行其中前 24 步后发起下一轮预测的方式准备。把第 2、4、…、22 步采集的 11 组三路相机画面放在 `recent_views`，把第 24 步的三张图和手臂数据放在 `views` 和 `state`。如果实际执行的步数不同，在创建推理实例时传入 `execution_steps`。开始新任务时创建新会话。
