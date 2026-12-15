# VAP 推理

[英文版](vap.md) · [快速启动](quickstart.zh-CN.md#vap)

## 安装

准备一张 CUDA GPU 和 Python 3.10 或更高版本。从源码安装时，进入仓库的 `wm-infer/` 或解压后的源码包根目录。从 `.whl` 安装时，在工作目录保留同版本源码里的 `examples/` 和 `docs/examples/`，目录结构照原样复制。后续命令都在同一工作目录运行。

如需新建环境，在工作目录创建并激活。

```bash
python3 -m venv .venv
. .venv/bin/activate
```

### 从源码安装

```bash
python -m pip install '.[vap]'
```

### 从 .whl 安装

将示例中的文件名换成下载的 `.whl` 路径，保留 `[vap]` 以安装 VAP 所需依赖。

```bash
python -m pip install './wm_infer-0.1.0-py3-none-any.whl[vap]'
```

## 准备权重和配套文件

从 Hugging Face 下载 [VAP 权重、配置和动作统计文件](https://huggingface.co/x-square-robot/wall-wm-2.0/tree/main/vap)，保存到 `checkpoints/vap/`。

```bash
hf download x-square-robot/wall-wm-2.0 --include 'vap/*' --local-dir checkpoints
```

下载 Qwen 后，目录中会包含以下文件。

```text
checkpoints/vap/
├── model.safetensors
├── config.yml
├── action_stats.json
├── normalizer_action.pth
└── qwen/
```

用下面的命令下载示例使用的 Qwen 文件。确认随权重提供的 `config.yml` 指向上面的 Qwen 目录和动作统计文件。 [Qwen 文件列表](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) · [配套文件路径](#配套文件路径)

```bash
hf download Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a \
  --local-dir checkpoints/vap/qwen
```

## 用命令行运行

生成两份观测供下面的示例使用。第一份包括三路相机画面和当前双臂状态。第二份还包括两次预测之间的历史观测。示例输入生成一次即可，每次预测使用新的输出目录。

```bash
python examples/generate_observations.py vap vap-observations --windows 2
```

### 用一份观测做单帧预测

用 `vap/single_frame` 根据当前相机画面和双臂位姿预测 32 步动作。结果保存在 `vap-single/action.npy`。

```bash
wm-infer run --config vap/single_frame --weights checkpoints/vap \
  --instruction 'Place the cup on the tray' \
  --input vap-observations/window-0.npz \
  --output vap-single
```

### 开始连续预测

用 `vap/ar` 在同一个任务中连续预测。第一次只需传入当前观测，动作保存在 `vap-ar-first/action.npy`。

```bash
wm-infer run --config vap/ar --weights checkpoints/vap \
  --instruction 'Place the cup on the tray' \
  --input vap-observations/window-0.npz \
  --output vap-ar-first
```

### 在同一个会话中预测两次

在同一条命令中按顺序传入两份观测。命令保留第一次的观测供下一次使用。第二份还包含两次预测之间移动时采集的画面和双臂实测位姿。

![VAP 根据当前观测预测第一段动作，再结合实测历史预测第二段动作](figures/vap-continuous-inference.png)

图中的 A0 和 A1 分别对应第一次和第二次动作预测。

```bash
wm-infer run --config vap/ar --weights checkpoints/vap \
  --instruction 'Place the cup on the tray' \
  --input vap-observations/window-0.npz \
  --input vap-observations/window-1.npz \
  --output vap-sequence
```

两次预测的动作分别保存在 `vap-sequence/window-0000/action.npy` 和 `vap-sequence/window-0001/action.npy`。

## 观测与输出

每次预测需要一条任务指令，以及同一时刻采集的相机画面和手臂数据。`views` 按正面、左腕、右腕的顺序保存三张 RGB `uint8` 图像。`state` 的前 10 个值对应左臂，后 10 个值对应右臂。每条手臂依次填入世界坐标下的 XYZ 位置（米）、旋转矩阵前两行的六个数，以及按权重约定单位记录的夹爪读数。

查看预测的双臂目标时，读取 `action.npy`，在 Python 中则读取 `result["action"]`。位置和朝向使用与输入 `state` 相同的坐标系。每个结果数组的形状都是 `[32, 20]`，每行对应一步预测动作。

`normalized_action` 保存模型尺度下的输出值。`local_action` 保存数值换算后的中间结果，位置和旋转表示相对于当前位姿的变化。

## 在 Python 中连续预测

每次启动命令行都会新建会话。观测陆续到达时，可以在 Python 中复用同一个会话。请从包含 `vap-observations/` 的目录运行以下示例，它会读取前面生成的两份观测。

```python
import numpy as np

from wm_infer import create_pipeline

with create_pipeline("vap/ar", weights="checkpoints/vap") as pipeline:
    session = pipeline.new_session()
    for index in range(2):
        with np.load(f"vap-observations/window-{index}.npz", allow_pickle=False) as observation:
            request = dict(observation)
        request["instruction"] = request["instruction"].item()
        request["window_index"] = request["window_index"].item()
        result = pipeline.predict(request, session=session)

print(result["action"].shape)
```

最后一行打印第二次预测的动作数组形状 `(32, 20)`。

第一次预测使用当前画面和双臂位姿。同一个任务的后续预测复用会话，并传入上一次预测后实际采集的数据。相机顺序与 `views` 一致，时间按从早到晚排列。

| 字段 | 形状 | 填写内容 |
| --- | --- | --- |
| `history_views` | `[3, 16, H, W, 3]` | 3 路相机，每路 16 张 RGB 图。`H` 和 `W` 是图像高和宽。每路最后一张要与 `views` 中该相机的当前图像一致。 |
| `history_states` | `[32, 20]` | 实际执行的 32 步手臂数据。每步填入位置、朝向和夹爪读数，最后一行要与当前的 `state` 一致。 |

第一次预测用 `window_index=0`。后续各轮依次传 `1`、`2`、……。重发最近一次成功的编号会返回已保存的结果副本。更换指令前先重置会话。单帧预测使用同样的当前输入。

## 配套文件路径

权重附带的动作统计文件提供模型数值和动作数值之间的换算参数。只有一组时，VAP 会自动使用它。有多组时，从 `action_stats.json` 中选择与数据匹配的组名，通过命令行 `--normalizer-key` 或 Python 参数 `normalizer_key` 传入。一组下还有多套参数时，用 `组名/配置名`。

按示例目录摆放文件时，`config.yml` 里的 `model.qwen35_model_path` 应为 `qwen`，`data.normalizer_config.customized_action_statistic_dof` 应为 `action_stats.json`。相对路径以 `config.yml` 所在目录为基准。如果文件放在其他位置，用命令行参数 `--qwen-dir` 或 `--stats-file`，或 Python 参数 `qwen_dir` 或 `stats_file` 指定路径。

## 显存

如果第二次预测时显存不足，在命令末尾加上 `--engine off` 后重新运行。该参数会关闭 CUDA Graph 加速。
