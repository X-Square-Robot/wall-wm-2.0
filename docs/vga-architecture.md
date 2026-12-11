# 模型架构

## 视频与动作分支

视频 backbone 为 Wan2.2-TI2V-5B：DiT width3072、FFN14336、30 层、24 heads。冻结的 VAE38 来自 Wan2.2-TI2V-5B，T5 与 tokenizer 默认来自 Wan2.1-T2V-1.3B，分别提供48通道视觉 latent 和文本条件；该实现不使用 CLIP 图像条件。

action tower 使用 hidden1536、FFN7168、30 层和24 heads，继承 DiT 的初始化与投影缩放逻辑，输出头零初始化。动作监督和真机输出契约为 EE20 linear200；视频 backbone 的宽度不会改变动作维度。

## 输入

- 相机图像：face、left wrist、right wrist，各自先 bilinear resize 到 H240×W320，再组成 H384×W320 的 `top_320x384` mosaic。
- 文本：任务或事件 caption；训练数据生成对应模板，服务根据所用指令模式选择相同模板。
- Proprio：双臂 xyz、rotation6D 和 gripper，共20维，使用独立的 proprio 统计。
- 历史：rolling context；17帧 latent 历史与当前窗口的时间、RoPE 和有效性掩码按训练契约构造。

VAE38 生成48通道 latent，时序压缩率为4。TI2V DiT 的输入和输出均为48通道，不使用 Wan2.1 的 CLIP 图像 token、额外时序 mask 或条件 latent 拼接通道。当前观测 latent 保留为 clean 首帧，训练采用 per-token timestep modulation：首帧 timestep 为0，其余 latent 为待预测帧。video loss 不包含首帧；每个 scheduler step 后推理恢复当前 clean 首帧。

Action 的观测投影使用48通道 VAE38 latent，经2×2空间 patch 后为192维；历史 clip 不拼接 clean action prefix，而由真实 rolling context 提供。content-memory 中每个 action chunk 只读取对应的 context、视频计划和自身 chunk。

## 输出

- 视频：视频分支预测 latent；VAE 解码用于训练可视化或显式请求的视频输出。
- 动作：模型预测128×20的归一化动作，按32步 chunk 组织；policy 缓存当前计划并在需要时重新去噪。
- 物理动作：按 checkpoint 内嵌统计反归一化；chunk-relative 位姿与当前观测锚点组合为世界坐标 EE20。

20维顺序是左臂 xyz(3)、rotation6D(6)、gripper(1)，再右臂相同10维。位置曲线的物理显示为相对位移毫米，rotation6D 无量纲，gripper 为开度比例。模型输出本身不是 robot transport 字段。

## 核心实现

| 位置 | 职责 |
| --- | --- |
| `wall_x/model/vga/mot/i2v_conditioning.py` | 训练与推理共享 I2V 条件 |
| `wall_x/model/vga/mot/build_training_inputs.py` | 图像、历史、文本和时间坐标 |
| `wall_x/model/vga/mot/forward.py`、`loss.py` | 联合前向与视频/action loss |
| `wall_x/model/vga/mot/policy.py` | 动作计划、缓存、重规划和 reset |
| `wall_x/model/vga/mot/visualize.py` | 周期视频/action 开环推理 |
| `third_party/harrix/python/harrix/model_executors/vga_mot/` | checkpoint 加载、session 和模型到硬件的转换 |

FSDP2、BF16 和最多30层视频/action block 的 gradient checkpointing 控制训练显存，正式配方启用其中18层。冻结输入可在独立 CUDA stream 预取；全坏批标记绕过该编码路径，并在模型 collective 前由所有 rank 投票处理。
