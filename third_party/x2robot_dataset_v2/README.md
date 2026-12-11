# Dataset runtime

此目录是本仓库统一管理的数据读取组件，源码包为 `x2robot_dataset_v2`。

Streaming scheduler、lease client、窗口过滤、视频解码、caption/动作处理和collate共同实现 `configs/models/vga/data.yaml` 的数据契约。组件不拥有模型结构或训练学习率配置。

安装、数据资源、质量过滤及测试命令见仓库根README和[数据说明](../../docs/data.md)。
