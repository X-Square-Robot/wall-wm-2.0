# VAP、VGA、uni、VGA-35B 四种训练范式对比

后续四个训练范式严格定义为：

1. **VAP**：`model_type=vap`，Causal Interleaved Video–Action Modeling；
2. **VGA**：`model_type=wan`，Video-Guided Action Prediction；
3. **uni**：`model_type=uni`，Joint Video–Action Prediction；
4. **VGA-35B**：`model_type=vga_35b`，在 MiniMax-H3 视频 DiT 上分两阶段训练视频 LoRA 和逐层配对的动作专家。

凡涉及 legacy VAP 的 **T5、1536 动作宽度、旧 text cross-attention、旧 VAP checkpoint 和 legacy prefix-KV decode**，都不混入 VAP 的讨论。

---

# 一、先给出最核心的区别

可以用四句话概括：

- **VAP 研究的是：文本、历史、初始条件和交错视频—动作阶段，如何在同一个 joint-attention 序列中相互读取。**
- **uni 研究的是：不同条件生成任务如何路由到 Video/Action 双专家，以及每个任务允许哪些跨模态信息可见。**
- **VGA 研究的是：长时程机器人控制中，视频未来预测、rolling history 和 128 步动作计划如何联合工作。**
- **VGA-35B 研究的是：把 VGA 中动作逐层读取视频 K/V 的做法放到 MiniMax-H3 视频 DiT 上，一次生成整个事件的视频和动作。**

## 总览对比

| 维度 | VAP | uni | VGA | VGA-35B |
|---|---|---|---|---|
| 核心范式 | 统一文本/记忆/视频/动作 joint-attention IVAVA | 任务路由式 Video/Action Flow | 视频世界模型 + 长时程动作 Policy | 视频 LoRA + 逐层配对的动作专家，单事件视频→动作 |
| 视频基座 | Wan2.2-TI2V-5B | Wan2.2-TI2V-5B | Wan2.2-TI2V-5B | MiniMax-H3 视频 DiT（冻结，训练 rank 384 LoRA） |
| 文本编码器 | **冻结 Qwen3.5 + 可训练 projector** | 冻结 T5 | 冻结 T5 | 冻结 Qwen3-VL（50 层，读关键帧图像和指令） |
| 视频 Expert | width 3072、FFN 14336、30 层、24 heads | width 3072、FFN 14336、30 层、24 heads | width 3072、FFN 14336、30 层、24 heads | width 5376、FFN 14336、50 层、56 heads |
| 动作 Expert | **width 1024**，30 层、24 heads | **width 1024、FFN 4096**，30 层、24 heads | width 1536、FFN 7168、30 层、24 heads | **width 1024、FFN 2731**，50 层、56 heads |
| 文本进入方式 | **直接进入统一 joint self-attention，并逐层更新** | 作为 Video/Action 的 context 条件 | T5 context；不使用 CLIP | projector + 2 层 refiner 后成为事件序列成员，参与 joint self-attention 并逐层更新 |
| 跨模态结构 | Text/Memory/I/A/V 同一 joint sequence | Video/Action 双专家，按 task role 混合 K/V | Video DiT + Action Tower 的 MoT | 视频块 i 与动作块 i 逐层配对：动作读同层视频 K/V，视频不读动作 |
| 训练轨迹组织 | `[Text; Memory; I; A0; V0; A1; V1]` | `ti2a/ti2va/ti2v/tia2v/tiv2a` | 当前视频/历史 + 128 步动作计划 | 单事件序列 `[text; C; audio; video]`，阶段 B 另有动作 slot |
| 动作 horizon | 继承 IVAVA recipe，常见 64 或 80 | 固定 32 | 固定 128，即 4×32 chunks | 随事件帧数 F 变化，`2×(F−1)` 步 |
| 当前动作维度 | 由 task DOF 决定，当前机器人配方通常 20 | 当前正式配方 26 | EE20 | EE20，相对片段首帧末端位姿 |
| 历史机制 | 可选 prefix Memory/I | 5 帧 history、interval 32、独立 KV cache | 17 帧 latent rolling history | 无 history，每个事件独立 |
| 多相机方式 | 多视角 token + 显式 `view_ids` | 模型就绪的 NPZ 视频输入 | 三相机拼接为单个 mosaic | 三相机拼接为 576×512 mosaic |
| 数据任务配比 | 以 paired IVAVA 轨迹为主，无 uni 式 task_mix | **`ti2va:ti2v=4:1`** | 联合视频+动作样本为主，数据源配比由独立 data recipe 控制 | 事件清单按 `sources` 权重抽样；阶段 A 只训视频，阶段 B 只训动作 |
| 主要应用 | 新一代统一视频—动作预训练范式 | 多任务条件生成与固定 H32 控制 | 长时程机器人控制与动作规划 | 一条指令生成整个事件的视频和开环动作 |

---

# 二、模型结构的详细差异

## 1. VAP：统一 Text/Memory/I/A/V Joint Attention

VAP 最重要的不是“legacy VAP 改了一点 attention”，而是**重写了文本、历史和视频—动作条件的组织结构**。

其逻辑序列为：

```text
[Text; Memory; I; A0; V0; A1; V1]
```

其中：

- `Text`：Qwen3.5 文本表示；
- `Memory`：可选历史记忆；
- `I`：初始图像/初始条件；
- `A0`：初始动作阶段；
- `V0`：第一段视频阶段；
- `A1/V1`：后续动作和视频阶段。

### 1.1 文本不是外挂 context，而是序列中的一类 token

VAP 使用：

```text
冻结 Qwen3.5
    ↓
可训练 TextInputProjector
    ↓
Text tokens
    ↓
与 Memory/I/A/V 一起做统一 joint self-attention
```

这与 uni/VGA 的 T5 context 有本质区别：

- uni 的 T5 主要提供 context 和 mask；
- VGA 的 T5 主要提供文本条件；当前配方 DiT/VAE38 来自 Wan2.2-TI2V-5B，T5 与 tokenizer 默认从 Wan2.1-T2V-1.3B 加载，不使用 CLIP 图像条件；
- VAP 的 Text 是正式序列成员，有自己的 Q/K/V/O、AdaLN 和 FFN 路径。

VAP 的 Text 还有以下特点：

- Text Q/K/V/O 从 Wan self-attention 初始化；
- Text 使用 Video 宽度的 FFN；
- Text 使用固定 clean-time 的 Video AdaLN；
- Text hidden states 是每个 block 的显式输出；
- 下一层继续使用更新后的 Text hidden states；
- **没有额外的文本生成 loss。**

因此 VAP 的文本并不是静态地“送入 cross-attention 一次”，而是会随 joint blocks 逐层更新。

### 1.2 不再有 legacy 文本 cross-attention 和额外 self-attention

VAPBlock 的计算是：

```text
Text/Video/Action
    ↓
一次 JointTextIVAVAAttention
    ↓
Text + Video 共享 Video FFN
Action 使用自己的 Action FFN
```

它不再保留 legacy VAP 的：

- 独立 text cross-attention；
- text bridge；
- GlobalTimeAnchor；
- condition-joint 后再接一层 legacy self-attention 的结构。

所以 VAP 是“统一一次 joint-attention”，不是“视频动作 joint 后，再让文本 cross-attention 一次”。

### 1.3 条件前缀与生成标签的可见性

VAP 将：

```text
Text / 有效 Memory / I
```

组织为双向条件前缀，同时约束：

- 条件前缀内部可以双向读取；
- 生成的 Video/Action 分支可以读取有效 Text；
- 条件前缀 query 不能读取任何生成标签；
- A0 的 clean/noisy/robust 路由保持原有复杂规则；
- 不是简单使用一个下三角 causal mask。

这使 VAP 的结构重点变成：**每类 token 在每一阶段应该看到谁、不能看到谁。**

### 1.4 VAP 的 RoPE 和 Text 位置

VAP 使用 4D RoPE：

```text
(chunk_start, local_time, height, width)
```

文本位置为：

```text
(-N,0,0,0), ..., (-1,0,0,0)
```

这里表示的是**符号化、有序的文本 lane**，不是物理历史时间戳。

同时：

- Camera identity 仍由独立 embedding 表达；
- RoPE 坐标不等同于相机坐标；
- 文本坐标允许与 Memory age 在数值上重叠；
- 模态身份由 projector、类型 embedding 和独立投影共同区分；
- padding 位置置零并 mask；
- Text position 由真实有效文本长度决定。

这也是 Text64 能删除无效 padding 计算的结构基础。

### 1.5 VAP 的 Action Expert

VAP 固定：

- `action_expert_dim=1024`
- 30 层、24 heads
- Action FFN 按 1024/3072 的比例从 Video FFN 做投影缩放

因此，legacy VAP 的：

- `action_expert_dim=1536`
- Action FFN 7168

**不适用于 VAP。**

虽然 VAP 和 uni 的 Action width 都是 1024，但它们并不因此相同：

- VAP 的 Action 在 Text/Memory/I/A/V 联合序列里训练；
- uni 的 Action 在 task-role 控制的双专家 MoT 里训练；
- uni Action FFN 明确为 4096；
- 两者的 mask、历史、loss route 和动作 horizon 均不同。

### 1.6 VAP 的 checkpoint 和推理边界

VAP：

- 从 Wan2.2 base 初始化；
- 不要求 legacy VAP pretrain checkpoint；
- legacy VAP/hybrid-v1 checkpoint 不是同架构精确恢复；
- 同版本 VAP checkpoint 才能按严格契约 resume。

另外：

- legacy action prefix-KV capture/decode API 不受支持；
- VAP 当前要求 full-forward sampling；
- 旧 VAP 的 cached decode 不能直接迁移；
- XM/SOAR 和 legacy open-loop validation 也不能默认认为兼容。

这意味着 VAP 当前首先是**新的训练范式和模型结构**，不是旧 VAP serving 的直接替代品。

---

## 2. uni：任务路由控制的 Video/Action 双专家

uni 与 VAP 使用相近的 Wan2.2 视频基座，但它没有把所有模态统一到一个序列中。

### 2.1 双 Expert 结构

uni：

- Video Expert：3072/14336，30 层、24 heads；
- Action Expert：1024/4096，30 层、24 heads；
- `uniCore` 组织混合注意力；
- 视频和动作是否交换 K/V 由 task role 决定。

它支持：

| 任务 | 预测视频 | 预测动作 | 视频读取动作 | 动作读取完整视频 |
|---|---:|---:|---:|---:|
| `ti2a` | 否 | 是 | 否 | 否 |
| `ti2va` | 是 | 是 | 是 | 是 |
| `ti2v` | 是 | 否 | 否 | 否 |
| `tia2v` | 是 | 否 | 是 | 是 |
| `tiv2a` | 否 | 是 | 否 | 是 |

因此，uni 的统一性来自：

> **一个模型支持多种任务，但每种任务有独立的信息可见性和 loss route。**

而 VAP 的统一性来自：

> **所有条件与生成阶段在同一个 joint-attention 序列里组织。**

### 2.2 T5 context 与 VAP Text token 的区别

uni 使用冻结 T5：

- 输出 context/context_mask；
- Video/Action expert 通过 context attention 使用文本；
- 文本不是与 A/V 并列更新的第三类生成 token；
- 没有 VAP 的 Text hidden state 逐层回传；
- 没有 VAP 的负坐标文本 RoPE lane。

所以 uni 虽然名字里有 MLLM，但它不是文本自回归 LLM，核心仍是视频/动作 DiT + Flow。

### 2.3 uni 的 History Cache

uni 当前正式配置：

- `num_history_frames=5`
- `history_interval=32`
- `history_attention_mode=causal`
- `history_sampling=sparse`
- `history_trainable=false`

它有独立的：

- history prefill；
- history KV cache；
- history key valid mask；
- 当前视频/动作对 history 的读取规则。

这与 VAP 的 prefix Memory 不同：

- VAP 的 Memory 是统一序列中的条件前缀；
- uni 的 history 是独立 KV cache，供双专家按任务读取；
- VGA 则是 rolling latent history，且当前默认不 detach history KV。

---

## 3. VGA：大视频 Backbone、独立 Action Tower 和 Rolling History

VGA 的视频和动作规模都更大。

### 3.1 视频 backbone

- Wan2.2-TI2V-5B；
- DiT width 3072；
- FFN 14336；
- 30 层、24 heads。

视觉和文本条件包括：

- VAE38 的48通道 latent（Wan2.2-TI2V-5B）；
- T5 文本（默认从 Wan2.1-T2V-1.3B 加载）；
- 首帧 clean latent 条件；
- rolling context。

TI2V DiT 输入和输出均为48通道，不使用旧 I2V 的 CLIP、时序 mask 或条件 latent 拼接通道。首帧采用 timestep 0 的 per-token modulation，且不进入 video loss；每个 scheduler step 后推理恢复当前 clean 首帧。未来目标图像不会进入观测条件，避免标签泄露。

### 3.2 Action Tower

- hidden 1536；
- FFN 7168；
- 30 层、24 heads；
- 从 DiT 初始化并做动作维度投影缩放；
- action head 零初始化；
- 输出 128×20。

动作组织为：

```text
128 steps = 4 × 32-step chunks
```

这比 uni 的 H32 和 VAP 常见的 64/80 更强调长时程规划。

### 3.3 三相机 Mosaic 与 VAP 多视角 Token 的区别

VGA：

- face、left wrist、right wrist 各自 resize 到 240×320；
- 再组成 384×320 的单个 `top_320x384` mosaic；
- 当前配置 `multi_views=false`、`num_views=1`，因为已经拼成一张图。

VAP：

- 保留多视角 token；
- 使用显式 `view_ids`；
- Camera identity 是独立 embedding；
- 不是简单把三个相机拼成一张图。

uni 则直接使用 NPZ 中已经准备好的视频张量，不在线执行 VGA/VAP 式 X2Robot 图像处理。

### 3.4 Rolling History

VGA 使用：

- 17 帧 latent history；
- rolling context；
- history clip；
- history stride；
- content-memory RoPE；
- `mot_detach_history_kv=false`。

它更关注长时程连续控制，而不是 uni 那种固定 5 帧、interval 32 的 history cache，也不是 VAP 的统一 prefix Memory。

## 4. VGA-35B：MiniMax-H3 视频 DiT、逐层配对 Action Expert 和单事件序列

VGA-35B 保留 VGA "动作读取视频 K/V" 的思路，但视频底座、文本条件、视频 K/V 的来源和时间组织都与 VGA 不同。

### 4.1 视频 backbone 与文本条件

- MiniMax-H3 视频 DiT，不是 Wan2.2-TI2V-5B；
- DiT width 5376、FFN 14336；
- 50 层、56 heads（head dim 128）；
- 24 通道 VAE latent；
- 基座冻结，只训练 LoRA。

每个事件组成一段序列：

```text
[text | C | audio | video]
```

- text：冻结的 Qwen3-VL（50 层）编码关键帧图像和指令，经 projector 与 2 层 token refiner 后进入序列，并逐层更新；
- C：关键帧的 clean latent，作为独立条件块；
- audio：静音 latent 按单独采样的 audio timestep 加噪后输入，不计 loss；
- video：加噪的视频 latent。

段内是非因果 joint self-attention，每个事件的 RoPE 时间从 0 开始；多个事件打包进同一 varlen 序列，但彼此不可见。与 VGA 相比，文本不是 T5 context，而是序列成员，这一点更接近 VAP。

### 4.2 Action Expert：逐层配对读取视频 K/V

- hidden 1024；
- FFN 2731；
- 50 层，与视频块一一配对；
- 注意力 56 heads × 128，与视频块相同；
- 输出 20 维；
- embodiment embedding（4 类）与动作 timestep 一起作为条件。

```text
第 i 层 = 视频块 i + 动作块 i
动作块 i 读取：动作自身 K/V + 视频块 i 使用的 K/V
视频块不读取动作 token
```

动作块 i 由视频块 i 合并阶段 A LoRA 后的权重缩放初始化，输出 head 和 embodiment 表零初始化。VGA 的 Action Tower 是 width 1536、30 层，与 Video DiT 同步去噪；VGA-35B 的视频侧在阶段 B 冻结，只提供 K/V。

### 4.3 三相机拼图与 History

- face 384×512 在上，左右腕各 192×256 在下，拼成 576×512 画布（VGA 为 384×320）；
- 不使用 history：每个事件独立成段，推理不保存会话状态；
- 动作输入没有 proprio token，follower 末端位姿只作为相对动作的锚点。

---

# 三、训练数据和配比的详细差异

## 1. 先区分四种“配比”

讨论四者时，必须分别说明：

1. **任务类型配比**：例如 `ti2va:ti2v=4:1`；
2. **样本是否同时具有视频与动作标签**；
3. **视频/动作 loss 权重**；
4. **底层机器人 episode/topic 数据源配比**。

其中：

- `video_loss_weight=action_loss_weight=1` 不代表数据 1:1；
- synthetic benchmark 的样本数不代表生产数据配比；
- batch size/GA 也不代表任务配比。

## 2. VAP：沿用 IVAVA 配对轨迹，不引入 uni 式 Task Mix

VAP 的数据和 loss shape contract 沿用 IVAVA 数据体系，但模型文本侧变成 Qwen context + 显式有效 mask。

在 paired IVAVA 下，一条样本通常包含：

- 多视角图像序列；
- 对应的动作轨迹；
- 文本条件；
- 视频/动作有效 mask；
- 可选 Memory/I；
- 动作统计和归一化信息；
- Qwen context 及 `text_valid_mask`。

一条轨迹被组织成：

```text
A0、V0、A1、V1
```

这些是**同一轨迹的阶段**，不是四类数据集，也不是每类占 25%。

因此：

- VAP 没有 uni 式的 `task_mix`；
- paired IVAVA 样本以视频—动作配对轨迹为主；
- `video_only` 是另一种独立训练模式，不应与 paired 配方混写；
- VAP 架构升级本身不会自动把数据变成某种固定任务比例。

### VAP 与 legacy VAP 数据契约的区别

虽然图像、动作和 IVAVA 轨迹基本相同，但文本输入不同：

- Legacy VAP 主要使用 T5 text context；
- VAP 使用 Qwen3.5 online 或 versioned raw cache；
- VAP 必须提供显式 `text_valid_mask`；
- 至少要有有效 EOS；
- Text position 由实际有效长度计算；
- padding token 不应参与有效 attention。

因此，**视频/动作数据可以复用，不代表文本 cache 和 checkpoint 可以不加审计地复用。**

## 3. uni：当前正式配比是 80% 联合任务 + 20% 视频任务

uni 当前正式配置：

```yaml
task_mix:
  ti2va: 4
  ti2v: 1
```

对应每 5 个全局 sample route：

```text
ti2va、ti2va、ti2va、ti2va、ti2v
```

长期比例为：

- **80% `ti2va`**：视频和动作联合生成，双向跨模态读取；
- **20% `ti2v`**：只训练视频生成。

当前配方没有加入：

- action-only 的 `ti2a`；
- `tia2v`；
- `tiv2a`。

虽然模型结构支持这些任务，但它们不在当前正式 task_mix 中。

### uni 配比是确定性路由，不是简单随机抽样

uni 的任务由全局 sample offset 决定：

- global batch 先确定；
- 再按 rank 切成连续 shard；
- task route 随全局 cursor 前进；
- checkpoint 恢复 sample/task cursor；
- 多节点和 resume 保持确定的任务顺序。

这对长训练非常重要：不会仅因为 world size 或恢复训练就改变任务配比和样本语义。

### uni 数据格式

当前正式数据契约：

- NPZ manifest；
- 9 帧视频；
- 32 步动作；
- 26 维动作；
- 图像尺寸 384×320；
- prompt/context；
- history 和 valid mask；
- `action_normalization=identity`。

它更像“模型就绪的数据包”，而不是 VAP/VGA 那样在训练时执行完整 X2Robot processor。

## 4. VGA：联合视频—动作样本为主，底层数据源比例由独立 Data Recipe 决定

VGA 的主要训练输入同时构造：

- 视频 latent 和 video flow target；
- 128×20 动作及 action flow target；
- rolling history；
- T5 文本；
- 首帧 clean latent 条件（不使用 CLIP）；
- proprio；
- 有效 mask 和时序 mask。

所以 VGA 不是：

```text
一部分纯视频样本 + 一部分纯动作样本
```

而是主要以**联合视频—动作样本**训练。

`video_loss_weight=1` 和 `action_loss_weight=1` 只表示 loss 权重，不表示样本比例。

VGA 的底层数据来源比例由独立 X2Robot data recipe 决定，包括：

- episode/topic 来源；
- 数据质量过滤；
- static window/takeover；
- caption 来源；
- task/event 文本；
- 动作筛选；
- 归一化统计；
- streaming scheduler。

因此不能简单给 VGA 写一个固定的“视频:动作=1:1 数据配比”。

## 5. VGA-35B：事件清单 + `sources` 权重，两阶段分别监督视频和动作

VGA-35B 不使用 VGA 的 data recipe，而是读取事件清单（`dataset_type=vga_35b_events`），每行一个事件，字段见 `wall_x/data/backends/vga_35b/build.py`。

```yaml
sources:
  - {manifest: "${VGA_35B_MANIFEST}", weight: 1.0}
```

- 每个事件先按 `weight` 选清单，再在清单内均匀抽一行；当前 recipe 只有一个清单；
- 事件帧数 13–158，更长的随机裁剪；
- 按 token 预算打包：阶段 A 每包 36344 token，阶段 B 每包 65000 token，每包最多 16 个事件；
- caption 从事件的 `text_pool` 中抽取；阶段 A 的文本 dropout 为 0.05，阶段 B 为 0。

样本组织与 VGA 的关键区别是：

- 阶段 A 只有视频目标；
- 阶段 B 只对带动作标签的事件计算动作 loss；
- 不存在 VGA 那种每条样本同时训练视频和动作的联合 loss。

阶段 B 的动作标签：

- 要求 `skip=2`，共 `2×(F−1)` 个动作 slot；
- 20 维：双臂各 3 维位置、6 维 rot6D、1 维夹爪，位置和旋转都相对片段首帧的 follower 末端位姿；
- 按 embodiment 的逐 slot `min`/`delta` 归一化到 [-1, 1]，夹爪按 `gripper_range` 归一化；
- embodiment 共 4 类（`embodiment_0`–`embodiment_3`）；`embodiment_3` 允许部分动作元素缺失，只在有效元素上计 loss；推理只接受 `embodiment_0`–`embodiment_2`。

---

# 四、训练方式的详细差异

## 1. VAP：统一 Joint Block 中的 Parallel Teacher Forcing

VAP 延续 IVAVA 的轨迹目标：

- Video/Action 独立 flow timestep；
- 独立 noise；
- 独立 AdaLN；
- paired A0/V0/A1/V1；
- parallel teacher forcing；
- 一次 masked trajectory pass 训练所有阶段。

但与 legacy VAP 不同的是，这些阶段现在通过统一 joint block 计算：

```text
Text/Memory/I/A/V
    ↓
统一 joint self-attention
    ↓
Text/Video/Action hidden states 同时更新
    ↓
分别计算 Video/Action flow loss
```

文本没有额外生成 loss，但文本表示会参与后续层条件建模。

VAP 的训练基础体系仍可复用：

- DMuon；
- BF16；
- gradient checkpointing；
- FSDP/DMuon owner 调度；
- paired IVAVA 数据 pipeline。

但具体 LR、batch、训练步数应由所选择的 VAP recipe 决定，不能把 legacy VAP 的 YAML 原样当成 VAP 专属超参数。

### VAP 不支持 legacy 的简化训练/推理解释

不能对 VAP 直接套用：

- legacy action prefix-KV cached decode；
- legacy cross-attention Anchor Bank；
- legacy text position；
- legacy VAP checkpoint resume；
- legacy XM/SOAR/open-loop validation。

这些都属于需要单独审计的边界，而不是“名称相同所以兼容”。

## 2. uni：Task-conditioned Noise、Mask 和 Loss

uni 根据 task route 决定：

- 视频是否加噪；
- 动作是否加噪；
- 视频是否保留 clean condition；
- 动作是否保留 clean condition；
- 视频是否读取动作；
- 动作是否读取视频；
- 哪一路 loss 生效。

例如：

- `ti2v`：只把视频作为生成目标；
- `ti2a`：只把动作作为生成目标；
- `ti2va`：视频和动作都作为生成目标；
- `tia2v/tiv2a`：一种模态作为另一种模态的条件。

在 `ti2va` 中，视频和动作使用共享的 `u` 构造相关噪声时间；非联合任务则使用独立采样。

Loss 计算：

- 视频首帧保留 clean condition；
- 后续视频帧计算生成误差；
- 动作按 valid DOF、valid action mask 和时间权重归一化；
- 两路 head 都保留在计算图中；
- 最终只按任务 role 聚合有效 loss。

当前正式优化配置：

- AdamW；
- LR 2e-5；
- betas 0.9/0.95；
- weight decay 0.01；
- batch/GPU 8、GA1；
- warmup 5000；
- 800000 steps；
- min LR 2e-6；
- FP32 master trainable parameters；
- BF16 gradient reduction；
- FSDP2；
- T5/VAE 冻结；
- history 当前不可训练。

## 3. VGA：同步去噪、长时程动作计划和 Rolling Context

VGA 的训练核心是：

- `mot_synchronous_denoising=true`
- 128 步动作；
- 每 32 步一个 chunk；
- `mot_action_train_timestep_mode=per_chunk`
- rolling history；
- action chunk causal；
- content-memory RoPE；
- 视频和动作联合 forward/loss。

训练正则与历史策略包括：

- `mot_context_dropout=0.15`
- `mot_proprio_dropout=0.3`
- `mot_video_pure_noise_prob=0.1`
- `mot_detach_history_kv=false`
- `mot_history_clip=true`
- 可选 action continuity 辅助约束。

当前正式优化配置：

- AdamW；
- LR 2e-5；
- betas 0.9/0.95；
- weight decay 0.01；
- warmup 2000；
- 200000 steps；
- min LR 2e-6；
- batch/GPU 1；
- 基础 pretrain GA4，formal 配方 GA16；
- FP32 gradient reduction；
- FSDP2 full shard。

性能测试的 GA1 不是 formal 训练语义，比较性能时必须同时说明 world size 和 global batch。

## 4. VGA-35B：先训视频 LoRA，再在冻结视频上训动作专家

阶段 A（`stage: video_lora`）：

- 在 2 层 token refiner 和 50 个视频块上注入 rank 384 LoRA，只训练 LoRA；
- 视频 timestep 按 shift 12.0 采样，目标为 `eps − x0`，按事件计算视频 MSE；
- 可选区域加权，当前 recipe 中腕部区域 ×2.0、夹爪区域 ×1.5；
- 没有动作分支和动作 loss。

阶段 B（`stage: action_expert`）：

- 载入阶段 A 导出的 LoRA（`lora_strength=0.7`），视频 DiT 冻结，视频侧前向不求梯度，只为动作提供每层 K/V；
- 视频不做完整去噪训练，每个事件的视频噪声水平在 `video_sigma` 区间 [0.2833, 0.3833] 内采样；
- 每个事件一个动作 timestep（shift 12.0），目标为 `eps − a0`，只在受监督的有效元素上计算 MSE；
- 没有视频 loss。

与 VGA 的对比：

- VGA 是 `mot_synchronous_denoising=true`，视频和动作联合 forward/loss；VGA-35B 是两个阶段分别训练视频和动作；
- VGA 的动作按 4×32 chunk 设 timestep（`per_chunk`）；VGA-35B 每个事件一个动作 timestep，动作长度随事件变化；
- VGA 有 rolling history 和 context/proprio dropout；VGA-35B 没有 history，也没有 proprio 输入。

推理同样分两段：先在无动作 token 的情况下去噪视频，再把结果重新加噪到 `video_sigma` 区间中点，缓存一次每层视频 K/V，动作专家在这份缓存上去噪动作。

当前优化配置：

| 项目 | 阶段 A | 阶段 B |
|---|---|---|
| 优化器 | AdamW | AdamW |
| LR | 1e-4 | 8.978034e-5 |
| betas | 0.9/0.95 | 0.95/0.999 |
| weight decay | 0.01 | 0.01 |
| grad clip | 1.0 | 3.0 |
| warmup / steps | 500 / 60000，cosine | 400 / 20000，cosine |
| EMA | 0.9999 | 0.999 |
| batch/GPU、GA | 1 pack、GA1 | 1 pack、GA1 |
| gradient checkpointing | 33 层 | 关 |

两阶段都使用 FSDP2 `hybrid_shard`、BF16、FP32 gradient reduction，可训练参数保存 FP32 master，不支持 DMuon；checkpoint 的模型权重只含可训练参数及其 EMA，另存 optimizer、scheduler 和数据状态；冻结权重在启动和恢复时重新加载。

## 5. 四者 History 训练语义对比

| 模型 | History 结构 | 当前训练方式 |
|---|---|---|
| VAP | 可选 prefix Memory/I，进入统一 joint sequence | 按 prefix 有效性和生成隔离规则参与 joint attention；不是 uni 式独立 KV cache |
| uni | 5 帧 history、interval 32、独立 prefill/KV cache | 当前 `history_trainable=false` |
| VGA | 17 帧 latent rolling history | `mot_detach_history_kv=false`，历史路径参与当前 MoT 计算图 |
| VGA-35B | 无 history；每个事件单独成段，RoPE 从 0 开始，同一 pack 内的事件互不可见 | 不涉及 history |

所以“都能使用历史”只是表面相似，实际的：

- 历史长度；
- 历史表示；
- 是否 detach；
- 是否 prefill；
- 是否进入统一序列；
- 是否参与反向传播；

都不一样。

---

# 五、应用场景的详细差异

## 1. VAP：下一代统一视频—动作预训练范式

VAP 更适合：

- 研究文本、历史、初始图像和交错视频—动作阶段的统一建模；
- 需要文本作为 joint sequence 一部分，而不是静态 context；
- 需要 paired IVAVA 预训练/微调；
- 需要多视角视频—动作轨迹学习；
- 需要统一处理 Memory/I/A/V 的可见性；
- 研究 Physical Attention、Text64、Flex64 等物理布局优化。

它当前不应被理解为：

- legacy VAP 的无缝 checkpoint 升级；
- legacy cached action decode 的直接替代；
- 已完成所有 serving 兼容性的生产 Policy。

它更准确的价值是：

> **提供一种新的统一训练结构和轨迹语义，而不仅是旧 VAP 的 kernel 优化版本。**

## 2. uni：多任务条件生成和固定 H32 机器人任务

uni 更适合：

- 一个模型支持多种视频/动作条件生成；
- 需要显式 `ti2va/ti2v` 任务路由；
- 需要固定 32 步动作控制；
- 需要 history cache/prefill；
- 需要严格恢复 sample/task cursor 的长期训练；
- 视频-only、动作-only、联合生成共存的训练体系；
- real-robot SFT 和多 route 推理。

它的核心优势是：

> **任务路径清晰，数据配比显式，推理路由明确。**

## 3. VGA：长时程机器人控制和视频世界模型

VGA 更适合：

- 双臂机器人长时程控制；
- 128 步动作计划；
- rolling context 连续控制；
- 视频预测辅助动作决策；
- 动作计划缓存、重规划和 reset；
- 开环视频/动作可视化；
- EE20 物理动作输出和真机执行。

它的核心优势是：

> **视频预测不只是生成结果，也是长时程 Policy 的世界建模信号。**

## 4. VGA-35B：单事件的视频—动作生成

VGA-35B 更适合：

- 一条指令加当前三视角图像，一次生成整个事件的视频和动作；
- 动作长度随事件帧数变化，按开环方式执行；
- 在大视频底座上用 LoRA 适配机器人视频，再单独训练动作专家；
- 同时需要预测视频和动作：推理返回视频、latent，以及归一化、相对锚点位姿和与输入 `state` 同坐标系的三种动作。

它当前不应被理解为：

- 带 rolling history 的连续闭环控制：每次调用是一个独立事件，不保存会话状态；
- VGA checkpoint 或数据 recipe 的扩展：底座、文本编码器、动作表示和数据格式都不同。

它更准确的价值是：

> **先用大视频底座生成事件级视频，再让动作专家逐层读取该视频的 K/V，得到整个事件的动作。**

---

# 六、VAP 与 uni 最容易混淆的地方

这两者的 Video/Action width 很接近：

| 项目 | VAP | uni |
|---|---:|---:|
| Video width | 3072 | 3072 |
| Video layers/heads | 30/24 | 30/24 |
| Action width | 1024 | 1024 |
| Action layers/heads | 30/24 | 30/24 |

但它们仍然不是同一模型，原因是：

1. **VAP 用 Qwen3.5，uni 用 T5。**
2. **VAP 把 Text 放进统一序列，uni 把文本作为 context。**
3. **VAP 是 Text/Memory/I/A/V joint-attention，uni 是 task-role 双专家 MoT。**
4. **VAP 的 Action FFN 按 Video 比例缩放，uni 明确为 4096。**
5. **VAP 以 IVAVA 阶段组织轨迹，uni 以任务 route 组织样本。**
6. **VAP 常见 horizon 64/80，uni 固定 32。**
7. **VAP 使用 prefix Memory，uni 使用独立 history KV cache。**
8. **VAP 是 paired IVAVA 数据语义，uni 当前是 80% ti2va + 20% ti2v。**

所以不能因为宽度相同，就共享：

- Action head；
- Text projector；
- checkpoint；
- history cache；
- task router；
- 数据配方。

---

# 七、最终选择结论

| 需求 | 更匹配的范式 |
|---|---|
| 文本、Memory、初始条件和 IVAVA 阶段需要统一进入一个 joint-attention 序列 | **VAP** |
| 需要 Qwen 文本表示并逐层更新 Text hidden states | **VAP** |
| 需要 paired IVAVA 视频—动作轨迹预训练 | **VAP** |
| 需要显式 `ti2va/ti2v` 任务配比和多任务条件生成 | **uni** |
| 固定 H32、26 维动作、独立 history KV cache | **uni** |
| 需要 Wan2.2-TI2V-5B 视频模型、长时程 rolling memory | **VGA** |
| 需要 128×20 长动作计划和真机 Policy | **VGA** |
| 需要视频世界模型辅助长期动作规划 | **VGA** |
| 需要 MiniMax-H3 视频底座，分阶段训练视频 LoRA 和动作专家 | **VGA-35B** |
| 一条指令生成整个事件的视频和开环动作，不需要 history | **VGA-35B** |

最凝练地说：

> **VAP 的重点是“统一序列中的模态与阶段关系”；uni 的重点是“任务路由与信息可见性”；VGA 的重点是“长时程历史、视频未来和动作计划”。**
>
> **VGA-35B 的重点是“大视频底座上的单事件生成，以及逐层读取视频 K/V 的动作专家”。**
