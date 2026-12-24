<div align="center">

<img src="assets/readme/xsquare-logo.png" alt="XSquare logo" width="260">

# WALL-WM 2.0

##### Unified Video–Action World Models

`VAP · Unified Joint Attention`　✦　`UNI · Task-Routed Dual Experts`　✦　`VGA · Long-Horizon World Policy`

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-FSDP2%20%7C%20BF16-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Inference](https://img.shields.io/badge/wm--infer-Uni%20%7C%20VAP%20%7C%20VGA%20%7C%20VGA--35B-6C5CE7?style=for-the-badge)](wm-infer/README.zh-CN.md)
[![License](https://img.shields.io/badge/License-Apache--2.0-2E8B57?style=for-the-badge)](LICENSE)

**中文** · [English](README.md) · [项目主页](https://x-square-robot.github.io/wall-wm-2.0/) · [🤗 Hugging Face](https://huggingface.co/x-square-robot/wall-wm-2.0)

[项目全景](#-项目全景) · [模型对比](#-四模型速览) · [VAP](#-vap统一文本记忆与视频动作联合建模) · [UNI](#-uni任务路由的视频动作双专家) · [VGA](#-vga长时程视频世界模型与动作策略) · [VGA-35B](#-vga-35b把视频先验扩展到-33b-开放权重基础模型) · [快速开始](#-快速开始) · [统一训练](#-统一训练wm-train) · [本地推理](#-本地推理)

</div>

![WALL-WM 2.0 首页主视觉：VAP、UNI、VGA 与双臂机器人](assets/readme/00-首页主视觉.png)


## 🌌 项目全景

WALL-WM 2.0 是面向视频—动作世界模型的统一开源代码仓。它将三种不同的建模范式接入同一个训练生命周期，同时保留各模型独立且显式的注意力、RoPE、历史、损失与 checkpoint 语义。

![WALL-WM-2.0 项目全景：统一训练、三模型 Adapter、Checkpoint 与推理](assets/readme/01-项目全景.png)

公共 Trainer 只依赖 **Adapter 生命周期**；模型专有的 mask、RoPE、history、loss 与权重布局仍由各模型包负责。这种隔离让基础设施复用不以“统一掉算法差异”为代价。

<table>
<tr>
<td width="33%" valign="top">

### 🧬 VAP

**统一序列，联合建模**

Qwen3.5 文本不再只是静态条件，而是与 Memory、初始图像、视频和动作一起进入 joint self-attention，并逐层更新。

</td>
<td width="33%" valign="top">

### 🧩 UNI

**任务路由，双专家协作**

Video / Action 双专家按任务角色交换 K/V，以明确的信息可见性支持视频生成、动作预测与联合生成。

</td>
<td width="33%" valign="top">

### 🎬 VGA

**世界模型，长时程控制**

Wan 视频 DiT 与 Action Tower 同步去噪，以 rolling history、视频计划和 128 步动作规划服务连续机器人控制。

</td>
</tr>
</table>

**一套公共底座，三种算法表达：**

- **统一训练生命周期**：模型构建、数据加载、forward/backward、梯度累积、optimizer、scheduler、validation 与 checkpoint。
- **可扩展分布式训练**：FSDP2 / HSDP、DMuon / AdamW、BF16、单节点与多节点 `torchrun`。
- **可恢复的范围**：完整 checkpoint 覆盖 model、optimizer、scheduler、RNG、progress，以及后端支持的 dataset state。
- **严格的配置边界**：typed config 与 strict schema；未知字段和模型优化开关直接报错，不做静默 reshape、截断或配置忽略。
- **工程级可观测性**：loss、梯度、学习率、StepTiming、模块级耗时、FLOPs 与 MFU。
- **独立推理栈**：`wm-infer` 通过统一的 Python API 和 CLI 在本地运行 Uni、VAP、VGA 和 VGA-35B。


## 🧭 四模型速览

| 维度 | **VAP** | **UNI** | **VGA / Wan-MoT** | **VGA-35B** |
| --- | --- | --- | --- | --- |
| 一句话定位 | 文本、记忆、初始条件与交错视频—动作阶段的统一联合建模 | 多任务条件生成与固定 H32 控制 | 视频世界模型驱动的长时程动作策略 | 33B 开放权重视频基础模型上的事件级视频与动作生成 |
| 视频基座 | Wan2.2-TI2V-5B | Wan2.2-TI2V-5B | Wan2.2-TI2V-5B | MiniMax-H3 FL2VA（33B） |
| 文本条件 | **冻结 Qwen3.5 + 可训练 projector** | 冻结 T5 context | 冻结 T5 context | **冻结 Qwen3-VL-32B（前 50 层）** + 2 层 token refiner |
| 视频 Expert | 3072 width · 14336 FFN · 30 层 · 24 heads | 3072 width · 14336 FFN · 30 层 · 24 heads | 3072 width · 14336 FFN · 30 层 · 24 heads | 5376 width · 14336 FFN · 50 层 · 56 heads |
| 动作 Expert | **1024 width** · 30 层 · 24 heads | **1024 width · 4096 FFN** · 30 层 · 24 heads | **1536 width · 7168 FFN** · 30 层 · 24 heads | **1024 width · 2731 FFN** · 50 层 · 56 heads |
| 跨模态方式 | Text / Memory / I / A / V 同一 joint sequence | 按 task role 混合 Video / Action K/V | Action Tower 逐层读取视频 K/V | 动作第 i 层读取视频第 i 层 K/V；视频不读取动作 |
| 轨迹组织 | `[Text; Memory; I; A0; V0; A1; V1]` | `ti2a / ti2va / ti2v / tia2v / tiv2a` | 当前视频 + rolling history + 4 个动作 chunks | 一个事件：关键帧 + 视频 + 视频时间轴上的 2(F − 1) 个动作槽 |
| 动作输出 | 当前生产模板：64 × 20；每次推理返回 32 × 20 | 固定 32 × 26 | 128 × 20，按 4 × 32 组织；每次调用返回 32 × 20 | 每次调用一个事件：2(F − 1) × 20，F 为视频帧数（向上取到支持的长度）；默认 64 帧为 126 × 20，最多 314 × 20 |
| 历史机制 | 可选 prefix Memory / I | 5 帧 history · interval 32 · 独立 KV cache | 17 帧 latent rolling history · stride 2 | 无，每次调用是独立事件 |
| 多相机方式 | 多视角 token + 显式 `view_ids` | 模型就绪的 NPZ 视频输入 | 三相机拼成单个 384 × 320 mosaic | 三相机拼成单个 576 × 512 mosaic |
| 默认优化器 | DMuon + AdamW | AdamW | AdamW | AdamW（阶段 A 视频 LoRA，阶段 B 动作专家） |
| 推理 recipe | `vap/single_frame`、`vap/ar` | `uni`（TI2VA，10 步） | `vga` | `vga_35b`（视频 10 步、动作 50 步） |
| 更适合研究 | 模态与阶段的统一可见性、联合预训练 | 多任务路由、条件生成、H32 机器人任务 | 长时程规划、滚动记忆、世界模型辅助控制 | 大规模视频先验、一条指令生成整个事件的视频与动作 |

> **选择提示**：想研究“所有模态如何在一个序列里相互读取”，选 **VAP**；想研究“不同任务如何显式路由信息与损失”，选 **UNI**；想研究“视频未来、长期历史与动作计划如何共同控制机器人”，选 **VGA**；想研究“33B 开放权重视频基础模型如何由一条指令生成整个事件的视频与动作”，选 **VGA-35B**。

> **VGA-35B** 把 VGA 中逐层读取视频模型 K/V 的动作专家用到 33B 开放权重的 MiniMax-H3 基础模型上；每次调用预测一个完整事件，分两个阶段训练。详见 [VGA-35B](#-vga-35b把视频先验扩展到-33b-开放权重基础模型)。


## 🧬 VAP：统一文本、记忆与视频—动作联合建模

> **核心问题**：文本、历史、初始条件与交错 A/V 阶段，如何在同一个 attention 序列中相互读取，同时避免条件分支读取生成标签？

### 1. 模型结构

![VAP 模型结构：文本、记忆、视频与动作进入统一联合序列](assets/readme/02-VAP-模型结构.png)

**结构要点：**

- Text 是正式序列成员，拥有独立 Q/K/V/O、归一化与逐层更新的 hidden states；**没有额外的文本生成 loss**。
- Text 与 Video 共享同一个 Video-width FFN，即使用同一组权重逐 Token 计算；Action 使用独立 `action_ffn`。跨模态信息交互发生在 Joint Attention，而不是共享 FFN。
- Text 使用固定 clean-time `0` 的 Video AdaLN，Video / Action 保留各自的 diffusion-time modulation。
- 每个 block 只有一次 `JointTextIVAVAAttention`，不再串联 legacy text cross-attention、text bridge、GlobalTimeAnchor 或额外的 legacy self-attention。
- 多相机身份由独立 camera embedding 与 `view_ids` 表达，而不是把相机编号误当作 RoPE 坐标。

### 2. 一个 VAP Block 内部发生什么？

![VAP Block 内部：联合注意力、4D RoPE、Text 与 Video 共享 FFN 及 Action 独立 FFN](assets/readme/03-VAP-Block内部.png)

### 3. 条件前缀与可见性

```text
逻辑序列
┌──────────────────────┬─────────────────────────────────────────┐
│ Text · Memory · I    │ A0 · V0 · A1 · V1                       │
│ 双向 clean prefix    │ 按 IVAVA / robust-A0 规则组织的生成阶段 │
└──────────────────────┴─────────────────────────────────────────┘
```

| Query ↓ / Key → | 有效 Text | 其他有效 Memory / I | 生成阶段 A / V |
| --- | ---: | ---: | ---: |
| Text | ✅ 双向读取 | ✅ 双向读取 | ❌ 不读取 |
| Memory / I | ✅ | ✅ | ❌ 不读取 |
| 生成阶段 A / V | ✅ | 遵循原 IVAVA layout 与有效 mask | 遵循原 IVAVA / robust-A0 mask |

这套结构**不是简单的下三角 causal mask**：条件 query 不能读取任何生成标签，A0 的 clean / noisy / robust 路由也保持独立语义。无效文本与 history key 不参与 attention；无效 query 仅保留避免空 softmax 的自连接，随后输出被置零。

**Text 的 4D 位置编码：**

```text
普通位置轴：  (chunk_start, local_time, height, width)
N 个有效文本：(-N, 0, 0, 0), …, (-1, 0, 0, 0)
```

负时间 lane 只表达**有序的符号位置**，不是物理历史时间。padding 位置置零并 mask，实际位置由有效文本长度（含 EOS）决定。

### 4. 训练链路：Parallel Teacher Forcing

![VAP 训练链路：Parallel Teacher Forcing 与分阶段 Flow MSE](assets/readme/04-VAP-训练链路.png)

当前 `optimized_infra.yaml` 使用 `paired_ivava`、两个 interleave chunks、64 步动作 horizon，视频与动作 loss 权重均为 `1.0`，`ar_loss_scale=2.0`。一条轨迹中的 A0 / V0 / A1 / V1 是**阶段**，不是四类数据，也不表示 25% 的数据配比。

### 5. 推理链路：从 A0 到实测历史驱动的 A1

![VAP 连续推理：A0、实测历史与 A1 动作生成](assets/readme/05-VAP-连续推理.png)

`vap/ar` 的 session 使用**真实执行的观测与位姿**构造后续窗口，而不是假设上一段预测被完整执行。重复提交最后成功的 `window_index` 会返回保存结果；更换 instruction 或开始新尝试前应 reset session。


## 🧩 uni：任务路由的视频—动作双专家

> **核心问题**：一个模型如何支持多种视频 / 动作条件生成任务，同时让每种任务拥有明确的跨模态可见性、加噪方式与损失路径？

### 1. 双专家结构

![uni 双专家结构：Video Expert、Action Expert 与历史 KV](assets/readme/06-uni-双专家结构.png)

每一层分别计算 Video 与 Action 的 Q/K/V，再由 task role 决定双方可以读取哪些跨专家 K/V。两路专家随后各自执行文本 cross-attention 与 FFN。文本是条件 context，**不是与 A/V 并列、逐层回传的第三类生成 token**。正式 recipe 的 `action_video_read_mode=history_current` 还让 Action 查询与 Video 查询一样读取 History K/V；跨专家可见性仍由 task role 单独控制。

### 2. 五种任务角色，一张可见性协议

| Task | 预测视频 | 预测动作 | 视频读取动作 | 动作读取完整视频 | 典型含义 |
| --- | :---: | :---: | :---: | :---: | --- |
| `ti2a` | — | ✅ | — | — | 文本 + 初始图像 → 动作 |
| `ti2va` | ✅ | ✅ | ✅ | ✅ | 文本 + 初始图像 → 视频 + 动作 |
| `ti2v` | ✅ | — | — | — | 文本 + 初始图像 → 视频 |
| `tia2v` | ✅ | — | ✅ | ✅ | 以动作序列为条件生成视频 |
| `tiv2a` | — | ✅ | — | ✅ | 以完整视频为条件生成动作 |

![uni 确定性任务路由与信息可见性](assets/readme/07-uni-任务路由.png)

### 3. 当前训练配方：80% 联合生成 + 20% 视频生成

```text
task_mix: { ti2va: 4, ti2v: 1 }

全局 sample cycle
┌────────┬────────┬────────┬────────┬────────┐
│ ti2va  │ ti2va  │ ti2va  │ ti2va  │ ti2v   │
│ joint  │ joint  │ joint  │ joint  │ video  │
└────────┴────────┴────────┴────────┴────────┘
        按 global sample offset 确定性循环
```

任务路由不是简单随机抽样：global batch 先确定，再按 rank 切成**连续 shard**；sample / task cursor 随全局进度前进，并在 checkpoint 中恢复。这样可保持长训与 resume 的任务顺序和数据语义。

**训练细节：**

- `ti2va` 中视频与动作使用共享的 `u` 构造相关噪声时间；非联合任务独立采样。
- 视频首帧始终保留 clean condition，视频 loss 只计算后续帧。
- 动作误差按 valid DOF、valid action mask 与时间权重归一化。
- 两个 head 都保留在计算图中，最终只按任务 role 聚合有效 loss：`L = L_video + L_action`。
- 当前正式配置使用 AdamW、峰值 LR `2e-5`、5000-step warmup、800k-step cosine schedule、FP32 master trainable parameters、BF16 gradient reduction 与 FSDP2。

### 4. History：独立 KV Cache，而非统一前缀

![uni 历史 KV Cache 的生成与读取](assets/readme/08-uni-历史KV缓存.png)

当前正式 recipe 固定 `num_history_frames=5`、`history_interval=32`、`history_attention_mode=causal`、`history_sampling=sparse`、`history_trainable=false`。History 由 Video Expert prefill；Video 查询读取这份独立缓存，Action 查询在 `action_video_read_mode=history_current` 下也读取它。它与 VAP 的统一 prefix Memory、VGA 的 rolling latent history 是三种不同契约。

### 5. 推理任务

内置的 `uni` 使用五帧历史和 10 步去噪，同时生成视频和动作（`ti2va`）。自定义 checkpoint 可通过 CLI 的 `--mode` 或 Python 请求的 `mode` 字段选择下列七种任务。 [Uni 推理说明](wm-infer/docs/uni.zh-CN.md)

| 推理模式 | 执行路径 | 输出 |
| --- | --- | --- |
| `ti2v` | 单阶段视频去噪 | 9 帧 RGB 视频 |
| `ti2a` | 单阶段动作去噪 | 32 步动作 |
| `ti2va` | 视频与动作联合去噪 | 视频 + 32 步动作 |
| `tia2v` | 给定 `[32,D]` 条件动作生成视频 | 视频 |
| `tiv2a` | 给定 9 帧条件视频生成动作 | 动作 |
| `tiav` | **`ti2a → tia2v`** | 先动作，再以动作生成视频 |
| `tiva` | **`ti2v → tiv2a`** | 先视频，再以视频生成动作 |

## 🎬 VGA：长时程视频世界模型与动作策略

> **核心问题**：机器人如何利用滚动观测历史与预测视频未来，生成可缓存、可重规划、可连续执行的 128 步动作计划？

### 1. 从三相机到单一世界输入

![VGA 三相机 Mosaic 与 VAE38 输入构造](assets/readme/10-VGA-三相机拼接.png)

虽然输入来自三个相机，拼接后模型看到的是**一个视觉流**，因此当前配置为 `multi_views=false`、`num_views=1`。缺失视角可通过显式 spatial valid mask 从视频 loss 中排除，而不是把黑色 padding 当作真实监督。

### 2. Video DiT + Action Tower：逐层世界信息注入

![VGA Video DiT 与 Action Tower 的逐层 KV 注入](assets/readme/11-VGA-双塔结构.png)

Action Tower 从 DiT 初始化并进行动作宽度投影缩放。视频分支提供世界动态表示，动作分支逐层读取当前去噪步骤的视频 K/V；这不是只在最后拼接一次视频特征。正式 recipe 使用 `mot_action_rope=content_memory`：Video 自注意力仍使用旋转后的 Q/K，但向 Action 导出的是 **RoPE 前的 content K 与 V**；Action 以未旋转的 content query 读取视频／rolling memory，以局部 RoPE query 读取自身 chunk。该配置同时设置 `mot_action_cross_attn=false`，动作条件来自 content memory 与 token-add proprio，而非文本 CrossAttention。

两个 Tower 使用各自独立的 FFN：Video FFN 维度为 14336，Action FFN 维度为 7168。Video Tower 在文本 CrossAttention 后执行 `Norm2 + AdaLN → FFN → gated residual`；Action Tower 在 content-memory attention 与门控残差后绕过文本 CrossAttention，直接进入自己的 `Norm2 + AdaLN → FFN → gated residual`。

**EE20 动作契约：** 左臂 `xyz(3) + rotation6D(6) + gripper(1)`，随后右臂同样的 10 维，共 20 维。模型内部输出归一化、chunk-relative 动作；部署时按 checkpoint 内嵌统计反归一化，并用当前观测位姿锚定到世界坐标。

### 3. 长时程组织：128 步计划与 Rolling History

```text
动作计划：128 env steps
┌─────────────┬─────────────┬─────────────┬─────────────┐
│ Chunk 0     │ Chunk 1     │ Chunk 2     │ Chunk 3     │
│ 32 × EE20   │ 32 × EE20   │ 32 × EE20   │ 32 × EE20   │
└─────────────┴─────────────┴─────────────┴─────────────┘
       每个 chunk 独立 flow timestep；chunk-causal 可见性

历史记忆：17 latent frames，history stride = 2
┌────┬────┬────┬────┬────┬────┬────┬────┬────┬────┬────┬────┬────┬────┬────┬────┬────┐
│ h0 │ h1 │ h2 │ h3 │ h4 │ h5 │ h6 │ h7 │ h8 │ h9 │h10 │h11 │h12 │h13 │h14 │h15 │h16 │
└────┴────┴────┴────┴────┴────┴────┴────┴────┴────┴────┴────┴────┴────┴────┴────┴────┘
       rolling context + event-zero RoPE rebase + valid mask
```

当前 `history_clip=true` 时，历史片段对应上一窗口；Action 的 content-memory 路径让每个动作 chunk 只读取对应 context、视频计划和自身 chunk。训练默认 `mot_detach_history_kv=false`，历史路径参与当前 MoT 计算图。

### 4. 训练链路：同步去噪，而非共享同一个噪声水平

![VGA 同步去噪训练链路](assets/readme/12-VGA-同步去噪训练.png)

“同步”绑定的是两个 tower 的**步骤索引**：Action step `i` 读取 Video step `i` 的 content K/V；视频与动作仍可有各自的噪声水平、schedule 与 timestep。首帧在训练与推理中都恢复为 clean 观测，且不计入 video loss，避免把观测当生成目标。

### 5. 推理策略：视频预填充 + 逐步 K/V 重放

![VGA 动作规划与逐步 KV 重放](assets/readme/13-VGA-动作规划与KV重放.png)

VGA 的视频和动作各去噪 20 步。每次返回 32 步动作，默认调用方执行前 24 步（`execution_steps=24`），连续三次预测共用一个视频计划（`chunks_per_plan=3`）。每个动作去噪步读取对应视频步的 content K/V。

## 🎬 VGA-35B：把视频先验扩展到 33B 开放权重基础模型

VGA-35B 把 VGA 中“动作专家逐层读取视频模型 K/V”的做法用到 MiniMax-H3 上。MiniMax-H3 是 33B 开放权重的基础模型。VGA-35B 每次调用预测一个完整事件，视频 LoRA 和动作专家分两个阶段训练。参数口径：35B = 33B video foundation (MiniMax-H3) + 2B action expert。

- **更大的视频先验**：视频分支运行在 MiniMax-H3 FL2VA 的 transformer 上，并训练 LoRA 适配器。动作专家是叠加在其上的独立模块。
- **Qwen3-VL-32B 文本条件**：指令由 Qwen3-VL-32B 编码，它是 MiniMax-H3 FL2VA 快照的一部分。
- **两阶段训练**：先训练视频 LoRA，再在导出的视频 LoRA 之上训练动作专家。
- **一个事件，一次生成**：一条指令加上当前的三路相机画面，生成该事件的视频和完整动作序列，动作序列按开环方式执行。

[VGA-35B 指南](wm-infer/docs/vga-35b.zh-CN.md)介绍安装、权重准备和推理。[训练 VGA-35B](#5-训练-vga-35b) 介绍两阶段训练、续训和导出；训练配方位于 [`configs/models/vga_35b/`](configs/models/vga_35b/)。

## 🚀 快速开始

### 1. 环境要求

| 项目 | 推荐 / 要求 |
| --- | --- |
| 训练参考环境 | Linux + Python 3.11；项目包本身声明 Python `>=3.10` |
| GPU 训练 | 与所选 PyTorch CUDA wheel 兼容的 NVIDIA GPU / 驱动；正式模型通常需要多卡 BF16 环境 |
| 核心训练能力 | PyTorch、FSDP2、Safetensors、Transformers、Diffusers、AV 等，见 `requirements.txt` |
| VGA 数据检查 | FFmpeg `ffprobe` 在 `PATH` 中，或通过 `FFPROBE` 显式指定 |
| 推理 | `wm-infer` 按模型提供独立 extras；建议为不同模型创建独立环境，避免 torch / transformers 版本互相覆盖 |

### 2. 安装训练环境

```bash
cd WALL-WM-2.0
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  -r requirements.txt
.venv/bin/python -m pip install --no-deps .

export PYTHON=.venv/bin/python
export WALLX_MODEL_ROOT=models
export RUN_ROOT=runs
source scripts/env.sh
```

以上是源码仓的公开安装入口。需要完全锁定 wheel、SHA256 与离线构建流程时，请按 [公开依赖与可移植训练](docs/dependencies.md) 执行，不要临时升级依赖解析结果。

### 3. 准备资源

```bash
# 按所选 recipe 设置；不要期待训练自动联网下载模型
export DATA_ROOT=/path/to/training-data
export DATALIST_ROOT=/path/to/authorized-training-resources
export SAVE_PATH=/path/to/new-run
```

| 变量 | 用途 |
| --- | --- |
| `WALLX_MODEL_ROOT` | Wan、Qwen、tokenizer 等模型资产根目录 |
| `DATA_ROOT` | 原始或预处理后训练数据挂载根目录 |
| `DATALIST_ROOT` | 外部授权资源包：manifest、统计、质量清单、inventory 等 |
| `RUN_ROOT` / `SAVE_PATH` | 配置缓存与本次训练的新输出目录 |
| `UNI_ASSETS` / `UNI_MANIFEST` / `UNI_OUTPUT` | uni 正式 recipe 的资产、NPZ manifest 与输出 |
| `VAP_DATA_CONFIG` / `VAP_ACTION_STATS` / `VAP_TEXT_FEATURE_CACHE_PATH` / `VAP_OUTPUT` | VAP 正式模板所需数据、统计、Qwen cache 与输出 |
| `VGA_35B_ASSETS` / `VGA_35B_MANIFEST` / `VGA_35B_VIDEOS` / `VGA_35B_OUTPUT` / `VGA_35B_STAGE_A` | VGA-35B recipe 的资产、事件清单、视频根目录、输出与阶段 A 导出 |

配置中的 `${NAME}` 会展开为环境变量；未定义变量会立即报错，不会回退到私有默认路径。

### 4. 校验配置，再启动正式 recipe

```bash
# 已安装项目命令时
"$PYTHON" -m wall_x.config.cli config validate /path/to/training.yaml

# 直接运行源码的等价方式；查看补全默认值后的有效配置
"$PYTHON" -m wall_x.config.cli config validate \
  /path/to/training.yaml --dump-effective

# 单节点 8 卡
NPROC_PER_NODE=8 \
  bash scripts/train.sh /path/to/training.yaml --log_to_file

# 仅检查 launcher，不真正训练
DRY_RUN=1 NPROC_PER_NODE=8 \
  bash scripts/train.sh /path/to/training.yaml --log_to_file
```

两节点、每节点 8 卡时，在 node 0 与 node 1 分别运行：

```bash
# node 0
NNODES=2 NPROC_PER_NODE=8 NODE_RANK=0 \
MASTER_ADDR=node0.example.internal MASTER_PORT=29500 RDZV_ID=my-training \
  bash scripts/train.sh /path/to/training.yaml --log_to_file

# node 1
NNODES=2 NPROC_PER_NODE=8 NODE_RANK=1 \
MASTER_ADDR=node0.example.internal MASTER_PORT=29500 RDZV_ID=my-training \
  bash scripts/train.sh /path/to/training.yaml --log_to_file
```

启动器会检查 `WORLD_SIZE = NNODES × NPROC_PER_NODE`。多节点还需按集群配置 NCCL / RDMA 网卡和共享存储。VGA 的 prepared 数据入口及 direct / JuiceFS backend 选择见 `scripts/vga/train_prepared_mot.sh` 与 [训练与恢复](docs/training.md)。

### 5. 训练 VGA-35B

VGA-35B 分两个阶段训练。阶段 A 使用 `configs/models/vga_35b/stage_a.yaml` 训练视频 LoRA。阶段 B 使用 `stage_b.yaml`，在阶段 A 导出的视频 LoRA 之上训练动作专家。

**环境与资产。** 训练在上文的训练环境中进行，并需要把 `wm-infer` 及其 `fa4` 依赖安装到该环境中，因为训练代码会导入共享的 VGA-35B 模型代码。在仓库根目录下安装：

```bash
"$PYTHON" -m pip install './wm-infer[fa4]'
```

`scripts/train.sh` 使用 `$PYTHON` 运行；请把它设为训练环境的解释器，例如 [安装训练环境](#2-安装训练环境) 中的 `export PYTHON=.venv/bin/python`。训练需要大显存 GPU。显存占用随配方中的 `max_tokens_per_pack` 变化，显存不足时可以调小。

`<asset-root>` 下放 MiniMax-H3 快照的 `FL2VA/` 目录、`silence_audio_latents.safetensors` 和 `action_stats.json`，后两者的格式与权重目录中的相同。按 [VGA-35B 指南](wm-infer/docs/vga-35b.zh-CN.md#准备权重和配套文件) 下载后，把 `checkpoints/vga_35b/` 中的 `silence_audio_latents.safetensors` 和 `action_stats.json` 复制到 `assets/minimax-h3/`，并以 `assets/minimax-h3` 的绝对路径作为 `<asset-root>`。

**阶段 A。** 先设置配方读取的变量，再启动阶段 A。清单中的视频路径相对于 `<video-root>`：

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

**阶段 B。** 使用相同的资产启动阶段 B。`VGA_35B_MANIFEST` 指向的行须带有下文事件清单中所述的阶段 B 字段。

```bash
export VGA_35B_STAGE_A=<stage-a-export>
export VGA_35B_OUTPUT=<stage-b-output>
NPROC_PER_NODE=<gpus-per-node> bash scripts/train.sh configs/models/vga_35b/stage_b.yaml --log_to_file
```

**续训。** 检查点保存可训练权重以及优化器、EMA 和数据状态；冻结的权重始终从 `VGA_35B_ASSETS` 读取，阶段 B 还从 `VGA_35B_STAGE_A` 读取。继续训练某个阶段时，在该阶段配方的 `checkpoint:` 下加 `resume_from: <checkpoint-dir>`，指向它的某个检查点目录，而不是单个模型文件。

**导出推理权重。** 将两个阶段导出到同一个推理用的权重目录中。视频 LoRA 来自阶段 A，动作专家、`config.yaml`、统计参数和静音 latent 来自阶段 B：

```bash
"$PYTHON" -m wall_x.model.vga_35b.export --checkpoint <stage-a-checkpoint> --ema --out <my-weights-dir>
"$PYTHON" -m wall_x.model.vga_35b.export --checkpoint <stage-b-checkpoint> --ema --out <my-weights-dir>
```

未指定 `--sigma-star-seed` 时，阶段 B 导出的 `config.yaml` 中 `sigma_star_seed` 为 0；发布的权重使用另一个值，见其 `config.yaml`。推理时用 `--weights` 传入该目录。

**事件清单。** 事件清单的每一行描述一个训练事件，字段见 `wall_x/data/backends/vga_35b/build.py` 的文档字符串。其中 `skip` 是片段在保留帧中的取帧间隔（为 1 时取第 0、1、2、3…帧，为 2 时取第 0、2、4、6…帧），`text_tokens` 是打包成本中的文本部分。阶段 B 的行必须使用 `skip` 2，这是推理时的取帧间隔；取其他值时阶段 B 训练会报错停止。阶段 B 的行还给出 `embodiment`（取 `embodiment_0`、`embodiment_1`、`embodiment_2` 或 `embodiment_3`）、`actions` 和 `gripper_range`。训练时每只手的夹爪读数按 `gripper_range` 中该手的 `[lo, hi]` 映射到 [-1, 1]，所以推理所用 `action_stats.json` 中的夹爪列（从 0 计数，左手为第 9 列，右手为第 19 列）的 `min` 须等于该手的 `lo`，`delta` 须等于该手的 `hi - lo`。配方的 `sources` 列出清单，每个清单带有采样权重。


## ⚡ 统一训练：wm-train

WALL-WM-2.0 的训练融合不是把各个模型硬塞进同一个 `forward`，而是把它们归一化到同一个**训练生命周期**：共享 Runtime 负责启动、分布式、优化、观测与恢复；ModelAdapter 负责模型插件边界；数据、预取、精度、优化器和遥测等能力按配置与钩子组合；每个模型继续拥有自己的 recipe 和算法语义。


![训练、Checkpoint 与恢复：Config、Train、Checkpoint、Resume、Infer，以及 Warm start 与 Exact resume 的区别](assets/readme/15-公共训练与恢复链路.png)

![统一训练 wm-train 的 L0 启动层、L1 控制面、L2 配置面、L3 执行面与 L4 模型面](assets/readme/16-统一训练-L0-L4分层.png)

### 1. L0–L4：从启动命令到模型算法

| 分层 | 真实代码入口 | 核心职责 |
| --- | --- | --- |
| **L0 · 启动层** | `scripts/train.sh`、`tools/train.py` | 读取训练 YAML，组织 `torch.distributed.run` / `torchrun`；处理单节点与多节点 rendezvous、world size、NCCL 超时和 launcher 环境，再进入统一训练主函数。 |
| **L1 · 控制面** | `wall_x/trainer/fsdp_trainer/train_fsdp.py`、`FSDPTrainer.fit()` | 初始化 CUDA / NCCL 与 SP 进程组，加载 typed config，设置日志与 W&B，构造 `FSDPTrainer` 并驱动 `fit()`；训练结束后清理分布式资源。 |
| **L2 · 配置面** | `wall_x/config/loader.py`、`train_config.py`、`registry.py`、`infra_config.py`、`hyperparams_config.py` | 展开环境变量并构造 `TrainConfig`；按 `model_type`、`dataset_type`、`hyperparams.algorithm` 路由模型、数据与算法配置；strict schema 默认拒绝未知字段，保存 checkpoint 时写回完整有效配置。 |
| **L3 · 执行面** | `wall_x/trainer/fsdp_trainer/`、`wall_x/trainer/optimizer/`、`wall_x/trainer/metrics/` | 共享 Runtime：模型初始化编排、FSDP2 / HSDP / DMuon / DDP、BF16、梯度累积与同步、optimizer / scheduler、数据预取、validation、checkpoint / resume、StepTiming、模块耗时、FLOPs / MFU。 |
| **L4 · 模型面** | `wall_x/trainer/adapters/`、`wall_x/model/{vap,uni,vga,vga_35b}/`、`configs/models/` | 通过 Adapter 实现模型构建、数据、forward 与 loss；各模型包继续拥有自己的 attention、RoPE、history、任务路由、蒸馏和权重恢复语义，recipe 独立配置。 |

这五层是一条明确的依赖链：**L0 启动进程，L1 编排生命周期，L2 提供强类型配置，L3 提供共享执行能力，L4 注入模型算法**。

### 2. 融合核心：Runtime + ModelAdapter + 可组合能力 + 模型 recipe

#### 共享 Runtime：只写一次公共训练生命周期

`DistributedTrainer` / `FSDPTrainer` 统一负责 epoch 与 step 调度、混合精度上下文、gradient accumulation、跨 rank 梯度同步、梯度裁剪、optimizer / scheduler step、指标记录、验证和 checkpoint。标准训练 step 通过 `self._adapter_forward(...)` 与 `adapter.extract_loss(...)` 进入模型实现，而不是在每个 micro-batch 中扩散 `model_type` 特判。

#### ModelAdapter：公共控制面与模型私有算法之间的隔离边界

`wall_x/trainer/adapters/__init__.py` 将 `vap`、`uni`、`wan`、`vga_35b` 分别解析为 `VAPAdapter`、`UniAdapter`、`VGAAdapter`、`VGA35BAdapter`。基类 `ModelAdapter` 定义必须实现的生命周期，以及可按需覆盖的能力钩子。

#### 可组合能力：由配置选择，由 Adapter 声明模型是否支持

“可组合”不是另外发明一套通用算法插件框架，而是两类既有机制的组合：

- **配置级组合**：`distributed.backend` 选择 FSDP2 / DMuon / DDP，配置 HSDP、混合精度、CPU offload、activation checkpoint；`hyperparams.optimizer` 与 `scheduler` 选择优化和学习率策略；`data.dataset_type` 选择数据后端。
- **能力级组合**：Adapter 可覆盖 frozen-input prefetch、VAP 自有 VAE lookahead、参数分组、梯度 / 参数范数、模块性能、validation 等钩子；不支持某项能力的模型不会被公共 Runtime 强行套用。
- **恢复级组合**：公共 checkpoint 保存模型、优化器、scheduler、progress、world size、seed 与 RNG；数据 cursor、DMuon owner state、任务 cursor 或 staged 多网络状态仍按模型与后端契约恢复。
- **算法级扩展**：需要多网络、多优化器或多阶段更新时，Adapter 通过 `build_training_components()` 与 `training_stages()` 进入 staged 分支，而不是扭曲普通单模型 step。

#### 每个模型自己的 recipe：差异显式留在 YAML 与模型包中

`configs/models/*/optimized_infra.yaml` 声明模型结构、数据组织、history、loss、优化器、分布式后端和模型优化开关。修改 recipe 不需要复制公共 Trainer；修改公共 Runtime 也不要求重写各个模型。


## ⚡ 本地推理

`wm-infer` 提供统一的 `create_pipeline(...)` Python API 和 `wm-infer run` 命令，在本地 CUDA GPU 上运行 Uni、VAP、VGA 和 VGA-35B。VAP AR 和 VGA 通过显式会话保留观测历史。按[快速启动](wm-infer/docs/quickstart.zh-CN.md)的步骤下载所选模型、生成示例输入并完成首次预测。

| 模型 | 权重与配置 | 推理指南 |
| --- | --- | --- |
| Uni | [Hugging Face](https://huggingface.co/x-square-robot/wall-wm-2.0/tree/main/uni) | [Uni 推理指南](wm-infer/docs/uni.zh-CN.md) |
| VAP | [Hugging Face](https://huggingface.co/x-square-robot/wall-wm-2.0/tree/main/vap) | [VAP 推理指南](wm-infer/docs/vap.zh-CN.md) |
| VGA | [Hugging Face](https://huggingface.co/x-square-robot/wall-wm-2.0/tree/main/vga) | [VGA 推理指南](wm-infer/docs/vga.zh-CN.md) |
| VGA-35B | [Hugging Face](https://huggingface.co/x-square-robot/wall-wm-2.0/tree/main/vga_35b)，配合 MiniMax-H3 FL2VA 底座文件 | [VGA-35B 推理指南](wm-infer/docs/vga-35b.zh-CN.md) |

在仓库根目录创建推理环境并查看 Uni 配方。

```bash
python -m venv .venv-infer
. .venv-infer/bin/activate
python -m pip install './wm-infer[uni]'
wm-infer config validate --config uni --dump-effective
```

## 🗺️ 代码导航

```text
WALL-WM-2.0/
├── tools/
│   ├── train.py                       # 统一训练入口与实际 world-size 检查
│   ├── prepare_training.py            # VGA 数据 / recipe 准备与资源校验
│   └── convert_uni_resume.py          # uni DCP 完整状态转换
├── scripts/
│   ├── train.sh                       # 单节点 / 多节点统一 torchrun 启动器
│   └── vga/train_prepared_mot.sh       # VGA prepared 数据训练入口
├── wall_x/
│   ├── config/                        # typed config、strict schema、registry、validate CLI
│   ├── data/backends/                 # x2robot_v2、uni、vga_35b、synthetic_vap、lerobot 及 legacy 后端
│   │   └── vga_35b/                    # VGA-35B 事件清单数据后端（vga_35b_events）
│   ├── trainer/
│   │   ├── adapters/                  # 各模型的训练生命周期适配
│   │   │   └── vga_35b_model_adapter.py # VGA-35B 两阶段 forward 与逐事件 loss
│   │   ├── fsdp_trainer/              # 公共 loop、分布式、checkpoint、恢复
│   │   └── metrics/                   # 模块耗时、FLOPs、MFU
│   └── model/
│       ├── vap/                       # joint-v2 模型、mask、4D RoPE、训练与采样
│       ├── uni/                       # 双专家 runtime、task roles、五帧历史观测
│       ├── vga/mot/                   # MoT forward / loss / policy / rolling history
│       └── vga_35b/                    # VGA-35B 训练模块、LoRA / 动作专家初始化、loss、导出
├── wm-infer/
│   ├── wm_infer/models/uni/           # uni 推理 pipeline 与多 route 采样
│   ├── wm_infer/models/vap/           # VAP 单帧 / AR 推理与 action decode
│   ├── wm_infer/models/vga/           # VGA 视频规划与动作预测
│   ├── wm_infer/models/vga_35b/        # VGA-35B 事件推理管线与共享模型核心
│   └── wm_infer/configs/models/       # 内置推理 recipes
├── configs/models/                    # 各模型训练 recipes
│   └── vga_35b/                        # VGA-35B 阶段 A（视频 LoRA）与阶段 B（动作专家）训练 recipe
├── third_party/                       # 随仓数据/runtime 组件、DMuon、可选 Harrix 与许可证
├── assets/readme/                     # README 图片
├── workspace/                         # 最小示例配置值
├── tests/                             # 公共与模型专属测试
└── docs/                              # 架构、数据、训练、恢复、服务与验证文档
```

### 想读核心算法，从这里开始

| 主题 | 源码入口 |
| --- | --- |
| VAP 逐层 Text 更新 | `wall_x/model/vap/model.py`、`block.py` |
| VAP 联合 Q/K/V 与 attention | `wall_x/model/vap/joint.py` |
| VAP 条件前缀与有效 mask | `wall_x/model/vap/layout.py` |
| VAP 训练 / 采样 | `wall_x/model/vap/runtime/training.py`、`runtime/sampling.py` |
| UNI 任务角色与混合 K/V | `wall_x/model/uni/runtime/uni.py` |
| UNI 确定性 task cycle | `wall_x/model/uni/runtime/core/tva_tasks.py` |
| VGA 联合前向与逐层 K/V | `wall_x/model/vga/mot/forward.py`、`inference.py` |
| VGA 训练输入与 mosaic | `wall_x/model/vga/mot/build_training_inputs.py` |
| VGA 计划缓存 / 重规划 / reset | `wall_x/model/vga/mot/policy.py` |
| VGA-35B 逐层配对的动作专家与视频 K/V 读取 | `wm-infer/wm_infer/models/vga_35b/model.py` |
| VGA-35B 事件采样：先视频、后动作 | `wm-infer/wm_infer/models/vga_35b/sampler.py`、`pipeline.py` |
| VGA-35B 两阶段训练、loss 与 Adapter | `wall_x/model/vga_35b/`、`wall_x/trainer/adapters/vga_35b_model_adapter.py` |
| VGA-35B 事件数据与动作槽 | `wall_x/data/backends/vga_35b/events.py`、`build.py` |
| VGA-35B 训练 recipe | `configs/models/vga_35b/stage_a.yaml`、`stage_b.yaml` |
| 各模型统一推理 API | `wm-infer/wm_infer/api.py`、`wm-infer/wm_infer/models/` |

## ✅ 验证与质量边界

```bash
# 公共 VGA runtime 与 VAP 配置回归
"$PYTHON" -m pytest tests/test_vga_public_runtime.py -q
"$PYTHON" -m pytest tests/vap/test_infra_config_roundtrip.py -q

# UNI 核心测试
"$PYTHON" -m pytest tests/uni -q

# 配置校验（先补齐该 YAML 的环境变量）
"$PYTHON" -m wall_x.config.cli config validate \
  configs/models/uni/optimized_infra.yaml
```

测试覆盖包括模型注册、mask / RoPE、history、loss、checkpoint、推理数值与分布式 smoke 等不同层次。需要特别注意：

- import、配置解析或 tiny smoke 通过，不等于生产数值、真实数据质量与稳定吞吐已验收。
- 合成数据基准衡量模型在生成样例上的性能。
- 训练 checkpoint 能恢复，不自动代表推理、物理动作 decode 或真机质量已通过。
- 性能比较必须同时记录模型版本、world size、global batch、kernel、执行顺序与稳态测量方法。

## 📚 深入文档

| 文档 | 内容 |
| --- | --- |
| [统一训练架构](docs/architecture.md) | Adapter 生命周期、依赖方向、配置与数据游标 |
| [四模型训练范式对比](docs/model-training-paradigms.md) | VAP / uni / VGA / VGA-35B 的结构、数据、history、loss 与应用差异 |
| [VGA 模型架构](docs/vga-architecture.md) | 视频 / 动作分支、输入输出与核心实现 |
| [数据与监督](docs/data.md) | 数据读取、过滤、动作归一化与公开资源边界 |
| [训练与恢复](docs/training.md) | 环境变量、默认参数、checkpoint、周期推理与 VGA-35B 两阶段训练 |
| [公开依赖](docs/dependencies.md) | 锁定安装、kernel、公开范围与可移植性 |
| [uni 验证入口](docs/uni-validation.md) | Tiny 数据、FSDP 恢复与统一入口验证命令 |
| [推理包说明](wm-infer/README.zh-CN.md) | Python API、命令行与推理配置 |
| [快速启动](wm-infer/docs/quickstart.zh-CN.md) | 各模型的本地安装与首次预测 |
| [Uni 推理](wm-infer/docs/uni.zh-CN.md) | 七种任务、五帧历史观测与输出文件 |
| [VAP 推理](wm-infer/docs/vap.zh-CN.md) | 动作格式与连续预测所需的历史观测 |
| [VGA 推理](wm-infer/docs/vga.zh-CN.md) | 视频计划、连续预测与归一化统计 |
| [VGA-35B 指南](wm-infer/docs/vga-35b.zh-CN.md) | 权重目录结构、单次事件推理与输出文件 |
| [模块性能](docs/module-performance.md) | 模块级计时、FLOPs 与 MFU |

## 🔓 开源范围与兼容性说明

- 仓库不包含生产数据、模型权重、私有 checkpoint、日志、凭据或运行时输出。
- VGA 生产 recipe 的外部资源包需由使用者提供并确认许可；当前不能将私有生产数据配方宣称为一键公开复现。
- VAP joint-v2 与 legacy VAP / hybrid-v1 不是同架构精确恢复关系；同版本 checkpoint 也需通过 optimizer、RNG、数据顺序与 world-size 检查。
- 默认各模型公开路径不依赖未随仓提供的 JAX / MXFP8、私有存储 SDK 或未公开 tokenizer。可选集成和历史分支只作为参考源码保留，**不在公开验证范围内**；它们可能依赖外部或私有组件，不保证可安装、数值等价或性能已验证。
- VGA-35B 权重和 MiniMax-H3 FL2VA 文件适用 MiniMax H3 Community License Agreement，FL2VA 文件中的文本编码器 Qwen3-VL-32B 除外，它适用 Apache 2.0 许可证；该许可证仅在其适用地域内有效，详见 [VGA-35B 指南](wm-infer/docs/vga-35b.zh-CN.md#许可)。
- 真机部署前应独立验证 action statistics、physical units、相机顺序、历史长度、chunk / stride、位姿锚点与执行安全约束。

## 🤝 贡献

欢迎围绕模型结构、训练基础设施、数据后端、推理 kernel、数值验证与文档提交贡献。修改公共 Trainer 时，请保持模型差异在 Adapter / 模型包内，并至少完成：

1. 对应模型的 tiny / 核心测试；公共 infra 改动需覆盖所有模型的注册与 smoke。
2. 输出、梯度与 checkpoint 契约验证，再进行稳态吞吐测量。
3. 不静默改变 mask、RoPE、history、数据顺序、RNG 或 optimizer 参数布局。
4. 不提交私有路径、凭据、数据、checkpoint、日志与运行时产物。

## 📄 License

本项目基于 [Apache License 2.0](LICENSE) 开源。第三方代码、模型资产与数据可能具有各自独立的许可和使用条件，请同时阅读 [THIRD_PARTY_NOTICES](docs/THIRD_PARTY_NOTICES.md)，并在使用官方权重和外部数据前确认其授权范围。

<div align="center">

**WALL-WM-2.0**

*Unified Training · Explicit Model Semantics · Stateful World-Model Inference*

</div>