<div align="center">

<img src="assets/readme/xsquare-logo.png" alt="XSquare logo" width="260">

# WALL-WM 2.0

##### Unified Video–Action World Models

`VAP · Unified Joint Attention`　✦　`UNI · Task-Routed Dual Experts`　✦　`VGA · Long-Horizon World Policy`

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-FSDP2%20%7C%20BF16-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Inference](https://img.shields.io/badge/wm--infer-Uni%20%7C%20VAP%20%7C%20VGA%20%7C%20VGA--35B-6C5CE7?style=for-the-badge)](wm-infer/README.md)
[![License](https://img.shields.io/badge/License-Apache--2.0-2E8B57?style=for-the-badge)](LICENSE)

[中文](README-zh.md) · **English** · [Project Page](https://x-square-robot.github.io/wall-wm-2.0/) · [🤗 Hugging Face](https://huggingface.co/x-square-robot/wall-wm-2.0)

[Project Overview](#-project-overview) · [Model Comparison](#-four-models-at-a-glance) · [VAP](#-vap-unified-text-memory-and-video-action-joint-modeling) · [UNI](#-uni-task-routed-video-action-dual-experts) · [VGA](#-vga-long-horizon-video-world-model-and-action-policy) · [VGA-35B](#-vga-35b-scaling-the-video-prior-to-a-33b-open-weight-foundation-model) · [Quick Start](#-quick-start) · [Unified Training](#-unified-training-wm-train) · [Local Inference](#-local-inference)

</div>

![WALL-WM 2.0 cover: VAP, UNI, VGA, and a dual-arm robot](assets/readme/00-首页主视觉.png)


## 🌌 Project Overview

WALL-WM 2.0 is a unified open-source repository for video-action world models. It brings three different modeling paradigms into one training lifecycle while preserving each model's independent and explicit attention, RoPE, history, loss, and checkpoint semantics.

![WALL-WM-2.0 overview: unified training, three model Adapters, checkpoints, and inference](assets/readme/01-项目全景.png)

The shared Trainer depends only on the **Adapter lifecycle**. Model-specific masks, RoPE, history, losses, and weight layouts remain owned by their respective model packages. This separation allows infrastructure reuse without erasing algorithmic differences.

<table>
<tr>
<td width="33%" valign="top">

### 🧬 VAP

**One sequence, joint modeling**

Qwen3.5 text is no longer merely a static condition. It enters joint self-attention together with Memory, the initial image, video, and action, and is updated layer by layer.

</td>
<td width="33%" valign="top">

### 🧩 UNI

**Task routing, dual-expert collaboration**

The Video and Action Experts exchange K/V according to task roles, using explicit information visibility to support video generation, action prediction, and joint generation.

</td>
<td width="33%" valign="top">

### 🎬 VGA

**World model, long-horizon control**

The Wan video DiT and Action Tower denoise synchronously, using rolling history, video plans, and 128-step action planning for continuous robot control.

</td>
</tr>
</table>

**One shared foundation, three algorithmic formulations:**

- **Unified training lifecycle**: model construction, data loading, forward/backward, gradient accumulation, optimizer, scheduler, validation, and checkpoints.
- **Scalable distributed training**: FSDP2 / HSDP, DMuon / AdamW, BF16, and single-node or multi-node `torchrun`.
- **More than weights can be resumed**: complete checkpoints cover the model, optimizer, scheduler, RNG, progress, and dataset state when supported by the backend.
- **Strict configuration boundaries**: typed configs and strict schemas; unknown fields and model optimization flags raise errors instead of triggering silent reshaping, truncation, or ignored settings.
- **Engineering-grade observability**: loss, gradients, learning rate, StepTiming, per-module timing, FLOPs, and MFU.
- **Independent inference stack**: `wm-infer` runs Uni, VAP, VGA and VGA-35B locally through a unified Python API and CLI.


## 🧭 Four Models at a Glance

| Dimension | **VAP** | **UNI** | **VGA / Wan-MoT** | **VGA-35B** |
| --- | --- | --- | --- | --- |
| Positioning | Unified joint modeling of text, memory, initial conditions, and interleaved video-action stages | Multi-task conditional generation with fixed H32 control | Long-horizon action policy driven by a video world model | Event-level video and action generation on a 33B open-weight video foundation model |
| Video backbone | Wan2.2-TI2V-5B | Wan2.2-TI2V-5B | Wan2.2-TI2V-5B | MiniMax-H3 FL2VA (33B) |
| Text conditioning | **Frozen Qwen3.5 + trainable projector** | Frozen T5 context | Frozen T5 context | **Frozen Qwen3-VL-32B (first 50 layers)** + 2-layer token refiner |
| Video Expert | 3072 width · 14336 FFN · 30 layers · 24 heads | 3072 width · 14336 FFN · 30 layers · 24 heads | 3072 width · 14336 FFN · 30 layers · 24 heads | 5376 width · 14336 FFN · 50 layers · 56 heads |
| Action Expert | **1024 width** · 30 layers · 24 heads | **1024 width · 4096 FFN** · 30 layers · 24 heads | **1536 width · 7168 FFN** · 30 layers · 24 heads | **1024 width · 2731 FFN** · 50 layers · 56 heads |
| Cross-modal mechanism | Text / Memory / I / A / V in one joint sequence | Video / Action K/V mixed according to task roles | Action Tower reads video K/V layer by layer | Action block i reads the K/V of video block i; the video never reads actions |
| Trajectory layout | `[Text; Memory; I; A0; V0; A1; V1]` | `ti2a / ti2va / ti2v / tia2v / tiv2a` | Current video + rolling history + 4 action chunks | One event: keyframe + video + 2(F − 1) action slots on the video time axis |
| Action output | Current production template: 64 × 20; each inference call returns 32 × 20 | Fixed 32 × 26 | 128 × 20 organized as 4 × 32; each call returns 32 × 20 | One event per call: 2(F − 1) × 20 for F video frames (rounded up to a supported length); 126 × 20 at the default 64 frames, at most 314 × 20 |
| History mechanism | Optional prefix Memory / I | 5 history frames · interval 32 · independent KV cache | 17 latent rolling-history frames · stride 2 | None; each call is an independent event |
| Multi-camera handling | Multi-view tokens + explicit `view_ids` | Model-ready NPZ video input | Three cameras combined into one 384 × 320 mosaic | Three cameras combined into one 576 × 512 mosaic |
| Default optimizer | DMuon + AdamW | AdamW | AdamW | AdamW (stage A video LoRA, stage B action expert) |
| Inference recipes | `vap/single_frame`, `vap/ar` | `uni` (TI2VA, 10 steps) | `vga` | `vga_35b` (10 video and 50 action steps) |
| Particularly suited for | Unified visibility across modalities and stages, joint pretraining | Multi-task routing, conditional generation, H32 robot tasks | Long-horizon planning, rolling memory, world-model-assisted control | Large video priors, whole-event video and actions from one instruction |

> **Selection guide**: choose **VAP** to study how all modalities read one another in a single sequence, **uni** to study how tasks explicitly route information and losses, **VGA** to study how predicted video futures, long-term history, and action plans jointly control a robot, and **VGA-35B** to study how a 33B open-weight video foundation model generates the video and actions of a whole event from one instruction.

> **VGA-35B** brings VGA's action expert, which reads the video model's K/V layer by layer, to the 33B open-weight MiniMax-H3 foundation model; it predicts one whole event per call and is trained in two stages. See [VGA-35B](#-vga-35b-scaling-the-video-prior-to-a-33b-open-weight-foundation-model).


## 🧬 VAP: Unified Text, Memory, and Video-Action Joint Modeling

> **Core question**: how can text, history, initial conditions, and interleaved A/V stages read one another in the same attention sequence without allowing conditional branches to read generation targets?

### 1. Model Architecture

![VAP architecture: text, memory, video, and action enter one unified joint sequence](assets/readme/02-VAP-模型结构.png)

**Architecture highlights:**

- Text is a first-class sequence member with its own Q/K/V/O, normalization, and hidden states updated at every layer; **there is no additional text-generation loss**.
- Text and Video share the same Video-width FFN, meaning that the same weights process each token independently. Action uses a separate `action_ffn`. Cross-modal interaction occurs in Joint Attention, not in the shared FFN.
- Text uses Video AdaLN with a fixed clean time of `0`, while Video / Action retain their respective diffusion-time modulation.
- Each block contains exactly one `JointTextIVAVAAttention`; legacy text cross-attention, text bridge, GlobalTimeAnchor, and additional legacy self-attention are no longer chained into the block.
- Multi-camera identity is represented by independent camera embeddings and `view_ids`, rather than incorrectly treating camera indices as RoPE coordinates.

### 2. What Happens inside a VAP Block?

![Inside a VAP Block: joint attention, 4D RoPE, a shared Text + Video FFN, and an independent Action FFN](assets/readme/03-VAP-Block内部.png)

### 3. Conditional Prefix and Visibility

```text
Logical sequence
┌──────────────────────┬─────────────────────────────────────────┐
│ Text · Memory · I    │ A0 · V0 · A1 · V1                       │
│ Bidirectional clean  │ Generation stages organized by IVAVA /  │
│ prefix               │ robust-A0 rules                         │
└──────────────────────┴─────────────────────────────────────────┘
```

| Query ↓ / Key → | Valid Text | Other valid Memory / I | Generated-stage A / V |
| --- | ---: | ---: | ---: |
| Text | ✅ Bidirectional reads | ✅ Bidirectional reads | ❌ No reads |
| Memory / I | ✅ | ✅ | ❌ No reads |
| Generated-stage A / V | ✅ | Follows the original IVAVA layout and validity mask | Follows the original IVAVA / robust-A0 mask |

This structure **is not a simple lower-triangular causal mask**: conditional queries cannot read any generation targets, and the clean / noisy / robust routes for A0 retain distinct semantics. Invalid text and history keys do not participate in attention. Invalid queries retain only a self-connection to avoid an empty softmax, after which their outputs are zeroed.

**4D positional encoding for Text:**

```text
Regular position axes:  (chunk_start, local_time, height, width)
N valid text tokens:    (-N, 0, 0, 0), …, (-1, 0, 0, 0)
```

The negative-time lane represents **ordered token positions**, not physical historical time. Padding positions are zeroed and masked. Actual positions are determined by the valid text length, including EOS.

### 4. Training Pipeline: Parallel Teacher Forcing

![VAP training pipeline: Parallel Teacher Forcing and stage-wise Flow MSE](assets/readme/04-VAP-训练链路.png)

The current `optimized_infra.yaml` uses `paired_ivava`, two interleave chunks, and a 64-step action horizon. Both video and action loss weights are `1.0`, with `ar_loss_scale=2.0`. A0 / V0 / A1 / V1 within a trajectory are **stages**, not four data categories, and do not imply a 25% data mixture.

### 5. Inference Pipeline: from A0 to A1 Driven by Measured History

![VAP continuous inference: A0, measured history, and A1 action generation](assets/readme/05-VAP-连续推理.png)

The `vap/ar` session constructs subsequent windows from **observations and poses measured during actual execution**, rather than assuming that the previous prediction was fully executed. Re-submitting the last successful `window_index` returns the saved result. Reset the session before changing the instruction or starting a new attempt.


## 🧩 UNI: Task-Routed Video-Action Dual Experts

> **Core question**: how can one model support multiple video / action conditional-generation tasks while giving each task explicit cross-modal visibility, noising, and loss paths?

### 1. Dual-Expert Architecture

![uni dual-expert architecture: Video Expert, Action Expert, and historical KV](assets/readme/06-uni-双专家结构.png)

Each layer computes Video and Action Q/K/V separately, then uses task roles to determine which cross-expert K/V each side may read. Both experts subsequently perform their own text cross-attention and FFN. Text is conditional context, **not a third generated token stream alongside A/V that is propagated back through every layer**. With `action_video_read_mode=history_current` in the production recipe, Action queries read History K/V just as Video queries do; cross-expert visibility remains independently controlled by task roles.

### 2. Five Task Roles, One Visibility Protocol

| Task | Predicts video | Predicts action | Video reads action | Action reads full video | Typical meaning |
| --- | :---: | :---: | :---: | :---: | --- |
| `ti2a` | — | ✅ | — | — | Text + initial image → action |
| `ti2va` | ✅ | ✅ | ✅ | ✅ | Text + initial image → video + action |
| `ti2v` | ✅ | — | — | — | Text + initial image → video |
| `tia2v` | ✅ | — | ✅ | ✅ | Generate video conditioned on an action sequence |
| `tiv2a` | — | ✅ | — | ✅ | Generate action conditioned on a complete video |

![uni deterministic task routing and information visibility](assets/readme/07-uni-任务路由.png)

### 3. Current Training Recipe: 80% Joint Generation + 20% Video Generation

```text
task_mix: { ti2va: 4, ti2v: 1 }

Global sample cycle
┌────────┬────────┬────────┬────────┬────────┐
│ ti2va  │ ti2va  │ ti2va  │ ti2va  │ ti2v   │
│ joint  │ joint  │ joint  │ joint  │ video  │
└────────┴────────┴────────┴────────┴────────┘
       Deterministic cycle by global sample offset
```

Task routing is not simple random sampling. The global batch is determined first and then split by rank into **contiguous shards**. Sample / task cursors advance with global progress and are restored from checkpoints, preserving task order and data semantics across long runs and resume.

**Training details:**

- In `ti2va`, video and action use a shared `u` to construct correlated noise times; non-joint tasks sample independently.
- The first video frame is always retained as a clean condition, and video loss is computed only for subsequent frames.
- Action error is normalized by valid DOF, valid action mask, and temporal weights.
- Both heads remain in the computation graph, but only valid losses are aggregated according to the task role: `L = L_video + L_action`.
- The current production configuration uses AdamW, peak LR `2e-5`, 5000-step warmup, an 800k-step cosine schedule, FP32 master trainable parameters, BF16 gradient reduction, and FSDP2.

### 4. History: an Independent KV Cache, Not a Unified Prefix

![Generation and reading of the uni history KV cache](assets/readme/08-uni-历史KV缓存.png)

The current production recipe fixes `num_history_frames=5`, `history_interval=32`, `history_attention_mode=causal`, `history_sampling=sparse`, and `history_trainable=false`. History is prefilled by the Video Expert. Video queries read this independent cache, and Action queries also read it when `action_video_read_mode=history_current`. VAP's unified prefix Memory, uni's independent history cache, and VGA's rolling latent history are three different contracts.

### 5. Inference Tasks

The bundled `uni` recipe uses five history frames and 10 denoising steps to generate video and actions together (`ti2va`). Custom checkpoints can select from the seven tasks below using `--mode` on the CLI or `mode` in the Python request. [Uni inference guide](wm-infer/docs/uni.md)

| Inference mode | Execution path | Output |
| --- | --- | --- |
| `ti2v` | Single-stage video denoising | 9 RGB video frames |
| `ti2a` | Single-stage action denoising | 32 action steps |
| `ti2va` | Joint video and action denoising | Video + 32 action steps |
| `tia2v` | Generate video from a given `[32,D]` conditioning action | Video |
| `tiv2a` | Generate action from 9 conditioning video frames | Action |
| `tiav` | **`ti2a → tia2v`** | Generate action first, then use it to generate video |
| `tiva` | **`ti2v → tiv2a`** | Generate video first, then use it to generate action |

## 🎬 VGA: Long-Horizon Video World Model and Action Policy

> **Core question**: how can a robot use rolling observation history and predicted video futures to generate a cacheable, replannable, continuously executable 128-step action plan?

### 1. From Three Cameras to One World Input

![VGA three-camera mosaic and VAE38 input construction](assets/readme/10-VGA-三相机拼接.png)

Although the input comes from three cameras, the model sees **one visual stream** after mosaicking. The current configuration therefore sets `multi_views=false` and `num_views=1`. Missing views can be excluded from video loss through an explicit spatial valid mask instead of treating black padding as real supervision.

### 2. Video DiT + Action Tower: Layer-by-Layer World-Information Injection

![Layer-by-layer KV injection between the VGA Video DiT and Action Tower](assets/readme/11-VGA-双塔结构.png)

The Action Tower is initialized from the DiT and rescaled through action-width projections. The video branch provides world-dynamics representations, and the action branch reads video K/V at every layer for the current denoising step; this is not a single video-feature concatenation at the end. The production recipe uses `mot_action_rope=content_memory`: Video self-attention still uses rotated Q/K, but exports **pre-RoPE content K and V** to Action. Action reads video / rolling memory with an unrotated content query and reads its own chunk with a local-RoPE query. This configuration also sets `mot_action_cross_attn=false`, so action conditioning comes from content memory and token-add proprioception rather than text CrossAttention.

The two Towers use independent FFNs: Video FFN dimension 14336 and Action FFN dimension 7168. The Video Tower executes `Norm2 + AdaLN → FFN → gated residual` after text CrossAttention. After content-memory attention and its gated residual, the Action Tower bypasses text CrossAttention and proceeds directly to its own `Norm2 + AdaLN → FFN → gated residual`.

**EE20 action contract:** the left arm uses `xyz(3) + rotation6D(6) + gripper(1)`, followed by the same 10 dimensions for the right arm, totaling 20 dimensions. The model outputs normalized, chunk-relative actions. During deployment, actions are denormalized using statistics embedded in the checkpoint and anchored to world coordinates with the current observed pose.

### 3. Long-Horizon Organization: 128-Step Plans and Rolling History

```text
Action plan: 128 env steps
┌─────────────┬─────────────┬─────────────┬─────────────┐
│ Chunk 0     │ Chunk 1     │ Chunk 2     │ Chunk 3     │
│ 32 × EE20   │ 32 × EE20   │ 32 × EE20   │ 32 × EE20   │
└─────────────┴─────────────┴─────────────┴─────────────┘
     Independent flow timestep per chunk; chunk-causal visibility

History: 17 latent frames, history stride = 2
┌────┬────┬────┬────┬────┬────┬────┬────┬────┬────┬────┬────┬────┬────┬────┬────┬────┐
│ h0 │ h1 │ h2 │ h3 │ h4 │ h5 │ h6 │ h7 │ h8 │ h9 │h10 │h11 │h12 │h13 │h14 │h15 │h16 │
└────┴────┴────┴────┴────┴────┴────┴────┴────┴────┴────┴────┴────┴────┴────┴────┴────┘
       rolling context + event-zero RoPE rebase + valid mask
```

With `history_clip=true`, the history segment corresponds to the previous window. Action's content-memory path allows each action chunk to read only its corresponding context, video plan, and own chunk. Training defaults to `mot_detach_history_kv=false`, so the history path participates in the current MoT computation graph.

### 4. Training Pipeline: Synchronized Denoising, Not a Shared Noise Level

![VGA synchronous-denoising training pipeline](assets/readme/12-VGA-同步去噪训练.png)

“Synchronized” binds the **step indices** of the two towers: Action step `i` reads content K/V from Video step `i`. Video and action may still have their own noise levels, schedules, and timesteps. The first frame is restored to a clean observation during both training and inference and is excluded from video loss, preventing observations from being treated as generation targets.

### 5. Inference Policy: Video Prefill + Step-by-Step K/V Replay

![VGA action planning and step-by-step KV replay](assets/readme/13-VGA-动作规划与KV重放.png)

VGA uses 20 video and 20 action denoising steps. Each prediction returns 32 action steps. By default, VGA assumes the caller executes the first 24 steps (`execution_steps=24`) and shares one video plan across three predictions (`chunks_per_plan=3`). Each action denoising step reads content K/V from the corresponding video step.

## 🎬 VGA-35B: Scaling the Video Prior to a 33B Open-Weight Foundation Model

VGA-35B brings VGA's idea of an action expert that reads the video model's K/V layer by layer to MiniMax-H3, a 33B open-weight foundation model. It predicts one whole event per call and trains the video LoRA and the action expert in two stages. Parameter count: 35B = 33B video foundation (MiniMax-H3) + 2B action expert.

- **A larger video prior**: The video branch runs on the MiniMax-H3 FL2VA transformer with trainable LoRA adapters. The action expert is a separate module on top of it.
- **Qwen3-VL-32B text conditioning**: The instruction is encoded with Qwen3-VL-32B, which is part of the MiniMax-H3 FL2VA snapshot.
- **Two-stage training**: The video LoRA is trained first. The action expert is then trained on top of the exported video LoRA.
- **One event, one generation**: One instruction and the current three camera views produce the video and the full action sequence of one event, which is executed open loop.

The [VGA-35B guide](wm-infer/docs/vga-35b.md) covers installation, weight preparation and inference. [Train VGA-35B](#5-train-vga-35b) covers two-stage training, resuming and export; the training recipes are in [`configs/models/vga_35b/`](configs/models/vga_35b/).

## 🚀 Quick Start

### 1. Requirements

| Item | Recommendation / requirement |
| --- | --- |
| Reference training environment | Linux + Python 3.11; the project package itself declares Python `>=3.10` |
| GPU training | NVIDIA GPU / driver compatible with the selected PyTorch CUDA wheel; production models generally require a multi-GPU BF16 environment |
| Core training capabilities | PyTorch, FSDP2, Safetensors, Transformers, Diffusers, AV, and others listed in `requirements.txt` |
| VGA data inspection | FFmpeg `ffprobe` available on `PATH`, or explicitly specified through `FFPROBE` |
| Inference | `wm-infer` provides model-specific extras; separate environments are recommended to prevent torch / transformers versions from overwriting one another |

### 2. Install the Training Environment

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

These are the public installation entry points for the source repository. For fully pinned wheels, SHA256 verification, and offline builds, follow [Public Dependencies and Portable Training](docs/dependencies.md); do not upgrade dependency resolution ad hoc.

### 3. Prepare Resources

```bash
# Set these for the selected recipe; training does not automatically download models
export DATA_ROOT=/path/to/training-data
export DATALIST_ROOT=/path/to/authorized-training-resources
export SAVE_PATH=/path/to/new-run
```

| Variable | Purpose |
| --- | --- |
| `WALLX_MODEL_ROOT` | Root directory for model assets such as Wan, Qwen, and tokenizers |
| `DATA_ROOT` | Root directory for raw or preprocessed training data |
| `DATALIST_ROOT` | External authorized resource bundle: manifests, statistics, quality lists, inventories, and related files |
| `RUN_ROOT` / `SAVE_PATH` | Configuration cache and output directory for the new run |
| `UNI_ASSETS` / `UNI_MANIFEST` / `UNI_OUTPUT` | Assets, NPZ manifest, and output for the uni production recipe |
| `VAP_DATA_CONFIG` / `VAP_ACTION_STATS` / `VAP_TEXT_FEATURE_CACHE_PATH` / `VAP_OUTPUT` | Data, statistics, Qwen cache, and output required by the VAP production template |
| `VGA_35B_ASSETS` / `VGA_35B_MANIFEST` / `VGA_35B_VIDEOS` / `VGA_35B_OUTPUT` / `VGA_35B_STAGE_A` | Assets, event manifest, video root, output, and stage A export for the VGA-35B recipes |

`${NAME}` in configurations expands to an environment variable. Undefined variables raise an error immediately and never fall back to private default paths.

### 4. Validate the Configuration before Launching a Production Recipe

```bash
# When the project command is installed
"$PYTHON" -m wall_x.config.cli config validate /path/to/training.yaml

# Equivalent source-only invocation; inspect the effective config after defaults are applied
"$PYTHON" -m wall_x.config.cli config validate \
  /path/to/training.yaml --dump-effective

# Single node, 8 GPUs
NPROC_PER_NODE=8 \
  bash scripts/train.sh /path/to/training.yaml --log_to_file

# Check the launcher only, without actually training
DRY_RUN=1 NPROC_PER_NODE=8 \
  bash scripts/train.sh /path/to/training.yaml --log_to_file
```

For two nodes with eight GPUs each, run the following on node 0 and node 1 respectively:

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

The launcher checks `WORLD_SIZE = NNODES × NPROC_PER_NODE`. Multi-node training also requires cluster-specific NCCL / RDMA networking and shared storage. For VGA prepared-data entry points and direct / JuiceFS backend selection, see `scripts/vga/train_prepared_mot.sh` and [Training and Resume](docs/training.md).

### 5. Train VGA-35B

VGA-35B trains in two stages. Stage A trains the video LoRA with `configs/models/vga_35b/stage_a.yaml`. Stage B trains the action expert with `stage_b.yaml`, on top of the video LoRA exported from stage A.

**Environment and assets.** Training runs in the training environment above with `wm-infer` and its `fa4` extra installed into it, because the training code imports the shared VGA-35B model code. From the repository root:

```bash
"$PYTHON" -m pip install './wm-infer[fa4]'
```

`scripts/train.sh` runs `$PYTHON`; set it to the training environment's interpreter, for example `export PYTHON=.venv/bin/python` as in [Install the Training Environment](#2-install-the-training-environment). Training needs GPUs with large memory. Memory use grows with `max_tokens_per_pack` in the recipe; lower it if the GPUs run out of memory.

`<asset-root>` holds the `FL2VA/` folder of the MiniMax-H3 snapshot, `silence_audio_latents.safetensors` and `action_stats.json`; the last two use the same format as in a weights directory. With the downloads in the [VGA-35B guide](wm-infer/docs/vga-35b.md#prepare-the-weights-and-assets), copy `silence_audio_latents.safetensors` and `action_stats.json` from `checkpoints/vga_35b/` into `assets/minimax-h3/` and use the absolute path of `assets/minimax-h3` as `<asset-root>`.

**Stage A.** Set the variables the recipes read, then start stage A. The video paths in the manifest are relative to `<video-root>`:

```bash
export VGA_35B_ASSETS=<asset-root>
export VGA_35B_MANIFEST=<event-manifest>
export VGA_35B_VIDEOS=<video-root>
export VGA_35B_OUTPUT=<stage-a-output>
NPROC_PER_NODE=<gpus-per-node> bash scripts/train.sh configs/models/vga_35b/stage_a.yaml --log_to_file
```

Export the EMA weights of the stage A checkpoint as an fp32 video LoRA:

```bash
"$PYTHON" -m wall_x.model.vga_35b.export --checkpoint <stage-a-checkpoint> --ema --dtype fp32 --out <stage-a-export>
```

**Stage B.** Start stage B with the same assets. `VGA_35B_MANIFEST` must point to rows that carry the stage B fields described under the event manifest below.

```bash
export VGA_35B_STAGE_A=<stage-a-export>
export VGA_35B_OUTPUT=<stage-b-output>
NPROC_PER_NODE=<gpus-per-node> bash scripts/train.sh configs/models/vga_35b/stage_b.yaml --log_to_file
```

**Resume.** Checkpoints hold the trainable weights with the optimizer, EMA and data state; the frozen weights always come from `VGA_35B_ASSETS` and, in stage B, `VGA_35B_STAGE_A`. To continue a stage, add `resume_from: <checkpoint-dir>` under `checkpoint:` in its recipe, pointing to one of its checkpoint directories rather than to a single model file.

**Export for inference.** Export both stages into one weights directory. The video LoRA comes from stage A, and the action expert, `config.yaml`, the statistics and the silence latents come from stage B:

```bash
"$PYTHON" -m wall_x.model.vga_35b.export --checkpoint <stage-a-checkpoint> --ema --out <my-weights-dir>
"$PYTHON" -m wall_x.model.vga_35b.export --checkpoint <stage-b-checkpoint> --ema --out <my-weights-dir>
```

The stage B export writes `sigma_star_seed: 0` to `config.yaml` unless `--sigma-star-seed` is given; the published weights use another value, listed in their `config.yaml`. Pass the directory to inference with `--weights`.

**Event manifest.** Each event manifest row describes one training event; the docstring of `wall_x/data/backends/vga_35b/build.py` lists its fields. Among them, `skip` is the step between the kept frames that the clip takes (with 1 it takes kept frames 0, 1, 2, 3, …; with 2 it takes 0, 2, 4, 6, …), and `text_tokens` is the text part of its packing cost. Stage B rows must use `skip` 2, the frame step of inference; stage B training stops with an error on any other value. Stage B rows also give `embodiment` (one of `embodiment_0`, `embodiment_1`, `embodiment_2` or `embodiment_3`), `actions` and `gripper_range`. Training maps each arm's gripper reading onto [-1, 1] with that arm's `[lo, hi]` pair in `gripper_range`, so in the `action_stats.json` used for inference the gripper columns (column 9 for the left arm and column 19 for the right, counting from 0) need `min` equal to `lo` and `delta` equal to `hi - lo` of that arm. The recipe's `sources` list names the manifests, each with a sampling weight.


## ⚡ Unified Training: wm-train

Training integration in WALL-WM-2.0 does not force the models into one `forward`. Instead, it normalizes them into one **training lifecycle**: a shared Runtime handles launching, distributed execution, optimization, observability, and resume; ModelAdapter defines the model-plugin boundary; data, prefetching, precision, optimizer, and telemetry capabilities are composed through configuration and hooks; and each model retains its own recipe and algorithmic semantics.


![Train, checkpoint, resume: config, train, checkpoint, resume and infer, contrasting warm start with exact resume](assets/readme/15-公共训练与恢复链路.png)

![The wm-train unified-training stack: L0 launch, L1 control, L2 configuration, L3 execution, and L4 model layers](assets/readme/16-统一训练-L0-L4分层.png)

### 1. L0–L4: from Launch Command to Model Algorithm

| Layer | Actual code entry | Core responsibilities |
| --- | --- | --- |
| **L0 · Launch** | `scripts/train.sh`, `tools/train.py` | Reads training YAML and orchestrates `torch.distributed.run` / `torchrun`; handles single-node and multi-node rendezvous, world size, NCCL timeouts, and launcher environment before entering the unified training main function. |
| **L1 · Control plane** | `wall_x/trainer/fsdp_trainer/train_fsdp.py`, `FSDPTrainer.fit()` | Initializes CUDA / NCCL and SP process groups, loads typed configs, configures logging and W&B, constructs `FSDPTrainer`, drives `fit()`, and releases distributed resources after training. |
| **L2 · Configuration plane** | `wall_x/config/loader.py`, `train_config.py`, `registry.py`, `infra_config.py`, `hyperparams_config.py` | Expands environment variables and constructs `TrainConfig`; routes model, data, and algorithm configuration through `model_type`, `dataset_type`, and `hyperparams.algorithm`; strict schemas reject unknown fields by default, and checkpoints write back the complete effective configuration. |
| **L3 · Execution plane** | `wall_x/trainer/fsdp_trainer/`, `wall_x/trainer/optimizer/`, `wall_x/trainer/metrics/` | Shared Runtime: model-initialization orchestration, FSDP2 / HSDP / DMuon / DDP, BF16, gradient accumulation and synchronization, optimizer / scheduler, data prefetching, validation, checkpoint / resume, StepTiming, module timing, FLOPs / MFU. |
| **L4 · Model plane** | `wall_x/trainer/adapters/`, `wall_x/model/{vap,uni,vga,vga_35b}/`, `configs/models/` | Implements model construction, data, forward, and loss through Adapters; each model package retains its own attention, RoPE, history, task-routing, distillation, and weight-restoration semantics, with independently configured recipes. |

These are not five independent trainers, but one explicit dependency chain: **L0 launches processes, L1 orchestrates the lifecycle, L2 supplies strongly typed configuration, L3 provides shared execution capabilities, and L4 injects model algorithms**. Shared code reuses the training skeleton without flattening algorithmic differences.

### 2. Integration Core: Runtime + ModelAdapter + Composable Capabilities + Model Recipes

#### Shared Runtime: one implementation of the common training lifecycle

`DistributedTrainer` / `FSDPTrainer` centrally manages epoch and step scheduling, mixed-precision contexts, gradient accumulation, cross-rank gradient synchronization, gradient clipping, optimizer / scheduler steps, metric recording, validation, and checkpoints. A standard training step enters model code through `self._adapter_forward(...)` and `adapter.extract_loss(...)`, rather than spreading `model_type` special cases across every micro-batch.

#### ModelAdapter: the boundary between the shared control plane and model-specific algorithms

`wall_x/trainer/adapters/__init__.py` resolves `vap`, `uni`, `wan` and `vga_35b` to `VAPAdapter`, `UniAdapter`, `VGAAdapter` and `VGA35BAdapter` respectively. The `ModelAdapter` base class defines the required lifecycle and optional capability hooks.

#### Composable capabilities: selected by configuration, supported by Adapter declaration

“Composable” here does not introduce another general-purpose algorithm-plugin framework. It combines two existing mechanisms:

- **Configuration-level composition**: `distributed.backend` selects FSDP2 / DMuon / DDP and configures HSDP, mixed precision, CPU offload, and activation checkpointing; `hyperparams.optimizer` and `scheduler` select optimization and learning-rate strategies; `data.dataset_type` selects the data backend.
- **Capability-level composition**: Adapters can override hooks for frozen-input prefetch, VAP-specific VAE lookahead, parameter grouping, gradient / parameter norms, module performance, validation, and more. The shared Runtime does not force a model to use a capability it does not support.
- **Resume-level composition**: shared checkpoints save model, optimizer, scheduler, progress, world size, seed, and RNG. Data cursors, DMuon owner state, task cursors, and staged multi-network state are restored according to model and backend contracts.
- **Algorithm-level extensions**: when multiple networks, optimizers, or update stages are required, Adapters enter the staged branch through `build_training_components()` and `training_stages()` instead of distorting the standard single-model step.

#### Model-owned recipes: explicit differences remain in YAML and model packages

`configs/models/*/optimized_infra.yaml` is more than a path template. It declares model architecture, data organization, history, loss, optimizer, distributed backend, and model-optimization switches. Changing a recipe does not require copying the shared Trainer, and changing the shared Runtime does not require rewriting every model.


## ⚡ Local Inference

`wm-infer` runs Uni, VAP, VGA and VGA-35B on a local CUDA GPU through the `create_pipeline(...)` Python API and the `wm-infer run` command. VAP AR and VGA keep observation history in an explicit session. Follow the [quickstart](wm-infer/docs/quickstart.md) to download one model, generate example inputs and run a prediction.

| Model | Weights and configuration | Inference guide |
| --- | --- | --- |
| Uni | [Hugging Face](https://huggingface.co/x-square-robot/wall-wm-2.0/tree/main/uni) | [Uni guide](wm-infer/docs/uni.md) |
| VAP | [Hugging Face](https://huggingface.co/x-square-robot/wall-wm-2.0/tree/main/vap) | [VAP guide](wm-infer/docs/vap.md) |
| VGA | [Hugging Face](https://huggingface.co/x-square-robot/wall-wm-2.0/tree/main/vga) | [VGA guide](wm-infer/docs/vga.md) |
| VGA-35B | [Hugging Face](https://huggingface.co/x-square-robot/wall-wm-2.0/tree/main/vga_35b) and the MiniMax-H3 FL2VA files | [VGA-35B guide](wm-infer/docs/vga-35b.md) |

From the repository root, create an inference environment and inspect the Uni recipe.

```bash
python -m venv .venv-infer
. .venv-infer/bin/activate
python -m pip install './wm-infer[uni]'
wm-infer config validate --config uni --dump-effective
```

## 🗺️ Code Navigation

```text
WALL-WM-2.0/
├── tools/
│   ├── train.py                       # Unified training entry and actual world-size check
│   ├── prepare_training.py            # VGA data / recipe preparation and resource validation
│   └── convert_uni_resume.py          # Full uni DCP state conversion
├── scripts/
│   ├── train.sh                       # Unified single-node / multi-node torchrun launcher
│   └── vga/train_prepared_mot.sh       # Training entry for VGA prepared data
├── wall_x/
│   ├── config/                        # Typed config, strict schema, registry, validate CLI
│   ├── data/backends/                 # x2robot_v2, uni, vga_35b, synthetic_vap, lerobot and legacy backends
│   │   └── vga_35b/                    # VGA-35B event-manifest backend (vga_35b_events)
│   ├── trainer/
│   │   ├── adapters/                  # Training-lifecycle adaptation for each model
│   │   │   └── vga_35b_model_adapter.py # VGA-35B two-stage forward and per-event losses
│   │   ├── fsdp_trainer/              # Shared loop, distributed execution, checkpoint, resume
│   │   └── metrics/                   # Module timing, FLOPs, MFU
│   └── model/
│       ├── vap/                       # joint-v2 model, masks, 4D RoPE, training and sampling
│       ├── uni/                       # Dual-expert runtime, task roles, five-frame history
│       ├── vga/mot/                   # MoT forward / loss / policy / rolling history
│       └── vga_35b/                    # VGA-35B training module, LoRA / action-expert init, losses, export
├── wm-infer/
│   ├── wm_infer/models/uni/           # uni inference pipeline and multi-route sampling
│   ├── wm_infer/models/vap/           # VAP single-frame / AR inference and action decoding
│   ├── wm_infer/models/vga/           # VGA video planning and action prediction
│   ├── wm_infer/models/vga_35b/        # VGA-35B event pipeline and shared model core
│   └── wm_infer/configs/models/       # Bundled inference recipes
├── configs/models/                    # Training recipes for each model
│   └── vga_35b/                        # VGA-35B stage A (video LoRA) and stage B (action expert) recipes
├── third_party/                       # Bundled data/runtime components, DMuon, optional Harrix and licenses
├── assets/readme/                     # README figures
├── workspace/                         # Minimal example configuration values
├── tests/                             # Shared and model-specific tests
└── docs/                              # Architecture, data, training, resume, validation
```

### Start Here for the Core Algorithms

| Topic | Source entry |
| --- | --- |
| VAP layer-wise Text updates | `wall_x/model/vap/model.py`, `block.py` |
| VAP joint Q/K/V and attention | `wall_x/model/vap/joint.py` |
| VAP conditional prefix and validity masks | `wall_x/model/vap/layout.py` |
| VAP training / sampling | `wall_x/model/vap/runtime/training.py`, `runtime/sampling.py` |
| uni task roles and mixed K/V | `wall_x/model/uni/runtime/uni.py` |
| uni deterministic task cycle | `wall_x/model/uni/runtime/core/tva_tasks.py` |
| VGA joint forward and layer-wise K/V | `wall_x/model/vga/mot/forward.py`, `inference.py` |
| VGA training inputs and mosaic | `wall_x/model/vga/mot/build_training_inputs.py` |
| VGA plan caching / replanning / reset | `wall_x/model/vga/mot/policy.py` |
| VGA-35B layer-paired action expert and video K/V reading | `wm-infer/wm_infer/models/vga_35b/model.py` |
| VGA-35B event sampling: video first, then actions | `wm-infer/wm_infer/models/vga_35b/sampler.py`, `pipeline.py` |
| VGA-35B two-stage training, losses, and Adapter | `wall_x/model/vga_35b/`, `wall_x/trainer/adapters/vga_35b_model_adapter.py` |
| VGA-35B event data and action slots | `wall_x/data/backends/vga_35b/events.py`, `build.py` |
| VGA-35B training recipes | `configs/models/vga_35b/stage_a.yaml`, `stage_b.yaml` |
| Unified inference API for all models | `wm-infer/wm_infer/api.py`, `wm-infer/wm_infer/models/` |

## ✅ Validation and Quality Boundaries

```bash
# Shared VGA runtime and VAP configuration regression
"$PYTHON" -m pytest tests/test_vga_public_runtime.py -q
"$PYTHON" -m pytest tests/vap/test_infra_config_roundtrip.py -q

# uni core tests
"$PYTHON" -m pytest tests/uni -q

# Configuration validation (provide the YAML's environment variables first)
"$PYTHON" -m wall_x.config.cli config validate \
  configs/models/uni/optimized_infra.yaml
```

Tests cover model registration, masks / RoPE, history, losses, checkpoints, inference numerics, distributed smoke tests, and other layers. Note the following boundaries:

- Passing imports, configuration parsing, or tiny smoke tests does not constitute acceptance of production numerics, real-data quality, or stable throughput.
- Synthetic benchmarks cover performance on generated inputs.
- A resumable training checkpoint does not automatically imply validated inference, physical-action decoding, or on-robot quality.
- Performance comparisons must record model version, world size, global batch, kernels, execution order, and steady-state measurement methodology.

## 📚 Further Documentation

| Document | Contents |
| --- | --- |
| [Unified Training Architecture](docs/architecture.md) | Adapter lifecycle, dependency directions, configuration, and data cursors |
| [Four-Model Training Paradigm Comparison](docs/model-training-paradigms.md) | Structural, data, history, loss, and application differences among VAP / uni / VGA / VGA-35B |
| [VGA Model Architecture](docs/vga-architecture.md) | Video / action branches, inputs and outputs, and core implementation |
| [Data and Supervision](docs/data.md) | Data loading, filtering, action normalization, and public-resource boundaries |
| [Training and Resume](docs/training.md) | Environment variables, defaults, checkpoints, periodic inference, and VGA-35B two-stage training |
| [Public Dependencies](docs/dependencies.md) | Pinned installation, kernels, public scope, and portability |
| [uni Validation Entry](docs/uni-validation.md) | Tiny data, FSDP resume, and unified-entry validation commands |
| [Quickstart](wm-infer/docs/quickstart.md) | Local installation and first prediction for each model |
| [Uni Inference](wm-infer/docs/uni.md) | Seven tasks, five-frame history, and output files |
| [VAP Inference](wm-infer/docs/vap.md) | Action format and history for successive predictions |
| [VGA Inference](wm-infer/docs/vga.md) | Video planning, successive predictions, and normalization |
| [VGA-35B Guide](wm-infer/docs/vga-35b.md) | Weight layout, one-event inference, and output files |
| [Module Performance](docs/module-performance.md) | Per-module timing, FLOPs, and MFU |

## 🔓 Open-Source Scope and Compatibility

- The repository does not include production data, model weights, private checkpoints, logs, credentials, or runtime outputs.
- Users must provide and confirm licensing for the external resource bundle required by the VGA production recipe. Private production-data recipes must not be presented as one-command public reproductions.
- VAP joint-v2 and legacy VAP / hybrid-v1 are not exact same-architecture restore targets. Even same-version checkpoints require optimizer, RNG, data-order, and world-size checks.
- The default public paths for all models do not depend on JAX / MXFP8, private storage SDKs, or unpublished tokenizers that are not shipped with the repository. Optional integrations and historical branches are retained as reference source only and are **not in the public validation scope**; they may require external or private dependencies and are not claimed to be installable, numerically equivalent, or performance-validated.
- The VGA-35B weights and the MiniMax-H3 FL2VA files are licensed under the MiniMax H3 Community License Agreement, except the Qwen3-VL-32B text encoder in the FL2VA files, which is licensed under Apache 2.0. The agreement applies only within its Applicable Territory; see the [VGA-35B guide](wm-infer/docs/vga-35b.md#license).
- Before on-robot deployment, independently validate action statistics, physical units, camera order, history length, chunk / stride, pose anchors, and execution safety constraints.

## 🤝 Contributing

Contributions are welcome in model architectures, training infrastructure, data backends, inference kernels, numerical validation, and documentation. When modifying the shared Trainer, keep model differences inside Adapters / model packages and complete at least the following:

1. Tiny / core tests for the affected model; shared-infra changes must cover registration and smoke tests for all models.
2. Validate output, gradient, and checkpoint contracts before measuring steady-state throughput.
3. Do not silently change masks, RoPE, history, data order, RNG, or optimizer parameter layouts.
4. Do not commit private paths, credentials, data, checkpoints, logs, or runtime artifacts.

## 📄 License

This project is open-sourced under the [Apache License 2.0](LICENSE). Third-party code, model assets, and data may have their own licenses and terms of use. Please also read [THIRD_PARTY_NOTICES](docs/THIRD_PARTY_NOTICES.md) and confirm the authorized scope before using official weights or external data.

<div align="center">

**WALL-WM-2.0**

*Unified Training · Explicit Model Semantics · Stateful World-Model Inference*

</div>
