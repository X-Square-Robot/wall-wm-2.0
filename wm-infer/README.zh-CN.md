# wm-infer

[英文版](README.md)

在本地用 Uni、VAP、VGA 和 VGA-35B 预测动作或视频。通过 Python 或命令行加载权重、传入数据并获取预测结果。运行模型需要 CUDA GPU。

选择一个模型，按照[快速启动](docs/quickstart.zh-CN.md)下载权重、生成示例输入并完成首次预测。

| 模型 | 权重与配置 | 推理配置 | 单次预测输出 |
| --- | --- | --- | --- |
| [Uni](docs/quickstart.zh-CN.md#uni) | [Hugging Face](https://huggingface.co/x-square-robot/wall-wm-2.0/tree/main/uni) | `uni` | 32 步动作（每步 26 个模型输出值）和 9 帧 RGB 视频 |
| [VAP](docs/quickstart.zh-CN.md#vap) | [Hugging Face](https://huggingface.co/x-square-robot/wall-wm-2.0/tree/main/vap) | `vap/single_frame`（单次）、`vap/ar`（连续） | 32 步双臂动作 |
| [VGA](docs/quickstart.zh-CN.md#vga) | [Hugging Face](https://huggingface.co/x-square-robot/wall-wm-2.0/tree/main/vga) | `vga` | 32 步动作，以及本轮是否重新预测了后续画面 |
| [VGA-35B](docs/quickstart.zh-CN.md#vga-35b) | [Hugging Face 的 `vga_35b/`](https://huggingface.co/x-square-robot/wall-wm-2.0/tree/main/vga_35b) 与 [MiniMax-H3 FL2VA](docs/vga-35b.zh-CN.md#准备权重和配套文件) 底座文件 | `vga_35b` | 整段事件的动作步（每步 20 个值），以及生成的视频帧 |

在 Python 中，从 Uni 快速启动生成的 `.npz` 输入文件读取当前画面和历史画面。

```python
import numpy as np
from wm_infer import create_pipeline

with create_pipeline("uni", weights="checkpoints/uni") as pipeline:
    with np.load("uni-observations/window-0.npz", allow_pickle=False) as obs:
        result = pipeline.predict({"image": obs["image"], "history": obs, "instruction": "Place the cup on the tray"})
```

`--config` 接受 `uni` 这样的内置推理配置名，也接受 YAML 文件路径。 [自定义配置示例](docs/uni.zh-CN.md#使用其他-uni-权重)

各模型的实现位于 `wm_infer/models/{uni,vap,vga,vga_35b}/`，共用 `wm_infer/wan/` 中的组件。每个 Python 推理实例加载一次权重。VAP 和 VGA 在同一个任务中连续预测时，复用会话以保留前几轮的输入。开始新任务前，可以调用 `pipeline.reset(session)` 清除会话状态。

- [Uni 推理指南](docs/uni.zh-CN.md)
- [VAP 推理指南](docs/vap.zh-CN.md)
- [VGA 推理指南](docs/vga.zh-CN.md)
- [VGA-35B 推理指南](docs/vga-35b.zh-CN.md)
- [第三方声明](THIRD_PARTY_NOTICES.md)

安装模型依赖和 `pytest` 后，在此目录运行 `python -m pytest tests` 检查本地推理包。
