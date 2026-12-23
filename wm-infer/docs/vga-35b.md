# VGA-35B

[Simplified Chinese](vga-35b.zh-CN.md) · [Quickstart](quickstart.md#vga-35b)

## Install

VGA-35B needs one CUDA GPU and Python 3.10 or later. At the default 64 frames, a prediction peaks at about 144 GB of GPU memory (`nvidia-smi`); at 158 frames, it peaks at up to about 163 GB.

VGA-35B uses FlashAttention 4, so install the `fa4` extra as well; it targets CUDA 13 systems. For a source install, work from `wm-infer/` in the repository or the root of the unpacked source package. For a wheel install, copy `examples/` and `docs/examples/` from the matching source release into your working directory, keeping their relative paths. Run the remaining commands from that same directory.

### Install from source

```bash
python -m pip install '.[vga_35b,fa4]'
```

### Install from a wheel

Replace the example filename with the path to your downloaded wheel.

```bash
python -m pip install './wm_infer-0.1.0-py3-none-any.whl[vga_35b,fa4]'
```

## Prepare the weights and assets

Download the VGA-35B weights from Hugging Face. They are saved to `checkpoints/vga_35b/`:

```bash
hf download x-square-robot/wall-wm-2.0 --include 'vga_35b/*' --local-dir checkpoints
```

```text
checkpoints/vga_35b/
├── config.yaml                        # LoRA strength and sampling settings
├── video_lora.safetensors             # video LoRA, kept separate from the base weights
├── action_expert.safetensors          # action expert
├── action_stats.json                  # scaling values for each embodiment
├── silence_audio_latents.safetensors  # silent audio latents
├── LICENSE                            # MiniMax H3 Community License Agreement
└── NOTICE
```

Pass it with `--weights checkpoints/vga_35b`. To use weights you trained yourself, export them into a directory with the same five model files, as described in [Training](#training), and pass that directory instead.

The MiniMax-H3 FL2VA files take about 134 GiB of disk space. Download them with:

```bash
hf download MiniMaxAI/MiniMax-H3 --include 'FL2VA/*' \
  --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc --local-dir assets/minimax-h3
```

`--revision` is the Hugging Face commit the files are read from. It is pinned to `12253298adb81e36757eabebb81d2ba1c0cc70cc`, the snapshot of 2026-11-24; change it only to another commit that contains the same `FL2VA/` files. Pass `assets/minimax-h3/FL2VA` with `--asset-dir`. VGA-35B reads its sharded `transformer/`, the Qwen3-VL-32B text encoder in `text_encoder/`, `processor/` and `video_vae/source/model.safetensors`.

### License

The weights in `vga_35b/` are a Model Derivative of MiniMax-H3 and are licensed under the MiniMax H3 Community License Agreement; `LICENSE` and `NOTICE` are in the same folder. The MiniMax-H3 FL2VA files are licensed under the same agreement; their Qwen3-VL-32B text encoder is licensed under Apache 2.0. The license applies only within its Applicable Territory: worldwide, excluding the European Union, the United Kingdom, the Republic of Korea and the United States of America. Any redistribution must include a copy of the license and the NOTICE file. Redistribution must also meet the other requirements in Section III, and commercial use is subject to the additional terms in Section IV, which require prior written authorization from MiniMax for commercial products and services with more than 20 million US dollars in yearly revenue. Use of the weights and their outputs is subject to the use restrictions in Section V and the Acceptable Use Policy in Exhibit A of the license.

## Run VGA-35B

Generate an example observation and predict one event from it. Use a new output directory for each run.

```bash
python examples/generate_observations.py vga_35b vga-35b-observations --windows 1
wm-infer run --config vga_35b --weights checkpoints/vga_35b \
  --asset-dir assets/minimax-h3/FL2VA \
  --dataset-type embodiment_0 \
  --instruction 'Place the cup on the tray' \
  --input vga-35b-observations/window-0.npz \
  --output vga-35b-output
```

Each call predicts one event from one instruction and one observation: a video of the event and the action sequence, which is meant to be executed open loop.

`--dataset-type` selects the embodiment and must be `embodiment_0`, `embodiment_1` or `embodiment_2`. `--frames` sets the number of video frames, from 13 to 158 and 64 by default; a value the video autoencoder cannot decode exactly is rounded up to the next supported length. `--seed` sets the seed of the sampling noise (video, audio and C block), 1 by default, and `--action-seed` the seed of the action sampler, 2 by default. `--frames` and `--action-seed` are listed by `wm-infer run --config vga_35b --help`.

With several `--input` files, each file is a separate prediction, independent of the others, written to `window-0000/`, `window-0001/` and so on in the output directory.

## Observations and outputs

Provide an instruction and the images and arm data captured at the same instant. In `views`, put the three RGB `uint8` images in front, left wrist and right wrist order. They are combined into one 576 × 512 mosaic, with the front view (384 × 512) on top and the wrist views (192 × 256 each) side by side below; images of another size are resized to their tile.

In `state`, put 10 values for the left arm followed by 10 for the right arm. For each arm, give XYZ position in metres, the six numbers from the first two rows of its rotation matrix, and the gripper reading in the units used by the weights. The model predicts actions relative to this pose; `action.npy` converts them back to the coordinates of `state`.

The instruction is normalized the way the training captions were: underscores become spaces, a leading frame range such as `Frames 10-40:` and HTML tags are removed, title marks such as `<Cup>`, `*Cup*` and `**Cup**` are unwrapped to their text, and trailing `.`, `;`, `,` and `:` are dropped. An instruction is rejected if it is `N/A` or has no letters or digits, contains CJK or full-width characters, or mentions frame numbers.

The output directory contains `action.npy`, `normalized_action.npy`, `local_action.npy` and `video.npy`; the three action files are float32. `action.npy` holds the target poses of both arms in the same coordinates as the input `state`, one row per action step, with shape `[2 × (frames − 1), 20]`, where frames is the length after rounding. With the default 64 frames, that is 126 rows.

`normalized_action.npy` is the model output clipped to [-1, 1]. `local_action.npy` is the same output rescaled, relative to the pose in `state`. `video.npy` holds the predicted frames as `uint8` RGB images with shape `[frames, 576, 512, 3]`.

### Scaling values for actions

`action_stats.json` holds the scaling values for each embodiment. `--dataset-type` chooses one group and is required. A group gives the embodiment `id` used by the model and, for each action step and each of the 20 columns, a minimum `min` and a range `delta`; the model output in [-1, 1] maps linearly onto `min` through `min + delta`. Use `--stats-file` to read another statistics file.

## Predictions in Python

Each `predict` call handles one event, so VGA-35B keeps no session. Run the example in the directory where you generated `vga-35b-observations/`.

```python
import numpy as np

from wm_infer import create_pipeline

with create_pipeline("vga_35b", weights="checkpoints/vga_35b", asset_dir="assets/minimax-h3/FL2VA",
                     dataset_type="embodiment_0") as pipeline:
    with np.load("vga-35b-observations/window-0.npz", allow_pickle=False) as observation:
        request = dict(observation)
    request["instruction"] = "Place the cup on the tray"
    result = pipeline.predict(request)

print(result["action"].shape, result["video"].shape)
```

With the default 64 frames, this prints `(126, 20) (64, 576, 512, 3)`. The result also holds `normalized_action`, `local_action` and `latents`.

## Training

Training runs in the repository's training environment with `wm-infer` and its `fa4` extra installed into it, because the training code imports the shared VGA-35B model code. From the repository root:

```bash
python -m pip install './wm-infer[fa4]'
```

`scripts/train.sh` runs `$PYTHON`; set it to the training environment's interpreter, for example `export PYTHON=.venv/bin/python` as in the repository README.

Training needs GPUs with large memory. Memory use grows with `max_tokens_per_pack` in the recipe; lower it if the GPUs run out of memory.

Training has two stages. Stage A trains the video LoRA with `configs/models/vga_35b/stage_a.yaml`. Stage B trains the action expert with `stage_b.yaml`, on top of the video LoRA exported from stage A. Set the variables the recipes read, then start stage A. `<asset-root>` holds the `FL2VA/` folder of the snapshot, `silence_audio_latents.safetensors` and `action_stats.json`; the last two use the same format as in a weights directory. With the downloads above, copy `silence_audio_latents.safetensors` and `action_stats.json` from `checkpoints/vga_35b/` into `assets/minimax-h3/` and use `assets/minimax-h3` as `<asset-root>`. The video paths in the manifest are relative to `<video-root>`:

```bash
export VGA_35B_ASSETS=<asset-root>
export VGA_35B_MANIFEST=<event-manifest>
export VGA_35B_VIDEOS=<video-root>
export VGA_35B_OUTPUT=<stage-a-output>
NPROC_PER_NODE=<gpus-per-node> bash scripts/train.sh configs/models/vga_35b/stage_a.yaml --log_to_file
```

Export the EMA weights of the stage A checkpoint as an fp32 video LoRA:

```bash
python -m wall_x.model.vga_35b.export --checkpoint <stage-a-checkpoint> --ema --dtype fp32 --out <stage-a-export>
```

Checkpoints hold the trainable weights with the optimizer, EMA and data state; the frozen weights always come from `VGA_35B_ASSETS` and, in stage B, `VGA_35B_STAGE_A`. To continue a stage, add `resume_from: <checkpoint-dir>` under `checkpoint:` in its recipe, pointing to one of its checkpoint directories rather than to a single model file.

Then start stage B with the same assets. `VGA_35B_MANIFEST` must point to rows that carry the stage B fields described below.

```bash
export VGA_35B_STAGE_A=<stage-a-export>
export VGA_35B_OUTPUT=<stage-b-output>
NPROC_PER_NODE=<gpus-per-node> bash scripts/train.sh configs/models/vga_35b/stage_b.yaml --log_to_file
```

Export both stages into one weights directory for inference. The video LoRA comes from stage A, and the action expert, `config.yaml`, the statistics and the silence latents come from stage B:

```bash
python -m wall_x.model.vga_35b.export --checkpoint <stage-a-checkpoint> --ema --out <my-weights-dir>
python -m wall_x.model.vga_35b.export --checkpoint <stage-b-checkpoint> --ema --out <my-weights-dir>
```

The stage B export writes `sigma_star_seed: 0` to `config.yaml` unless `--sigma-star-seed` is given; the published weights use another value, listed in their `config.yaml`.

Each event manifest row describes one training event; the docstring of `wall_x/data/backends/vga_35b/build.py` lists its fields. Among them, `skip` is the step between the kept frames that the clip takes, and `text_tokens` is the text part of its packing cost. Stage B rows also give `embodiment` (one of `embodiment_0`, `embodiment_1`, `embodiment_2` or `embodiment_3`), `actions` and `gripper_range`. Training maps each arm's gripper reading onto [-1, 1] with that arm's `[lo, hi]` pair in `gripper_range`, so in the `action_stats.json` used for inference the gripper columns (column 9 for the left arm and column 19 for the right, counting from 0) need `min` equal to `lo` and `delta` equal to `hi - lo` of that arm. The recipe's `sources` list names the manifests, each with a sampling weight.
