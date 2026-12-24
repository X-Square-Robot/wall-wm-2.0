# Run your first prediction

You need a CUDA GPU and Python 3.10 or later. Choose one model and download its weights and companion files below. The example script generates `.npz` files with camera images and the other inputs the model needs.

In each example, `action.npy` is a NumPy array with one row per predicted step. Its columns follow the model's action format.

## Install

For a source install, work from `wm-infer/` in the repository or the root of the unpacked source package. To install from a `.whl` file, copy `examples/` and `docs/examples/` from the matching source release into your working directory, keeping their relative paths.

If you need a Python environment, create and activate it in the working directory.

```bash
python -m venv .venv
. .venv/bin/activate
```

### Install from source

Run the command for your model from the source directory. The name in brackets selects the dependencies for that model.

| Model | Install command |
| --- | --- |
| Uni | `python -m pip install '.[uni]'` |
| VAP | `python -m pip install '.[vap]'` |
| VGA | `python -m pip install '.[vga]'` |
| VGA-35B | `python -m pip install '.[vga_35b,fa4]'` |

### Install from a .whl file

Pass the path to your downloaded `.whl` file. Add `[uni]`, `[vap]`, `[vga]` or `[vga_35b,fa4]` to install that model's dependencies.

```bash
python -m pip install './wm_infer-0.1.0-py3-none-any.whl[uni]'
```

Stay in the same working directory after installation. If Hugging Face requires authentication, run `hf auth login` with an account that has read access. Generate the example inputs once and use a fresh output directory for each run.

## Uni

The released Uni weights require a CUDA GPU that can run BF16 operations in hardware. After installing the Uni dependencies, run this check in the same Python environment. `True` means the current CUDA device meets this requirement.

```bash
python -c "import torch; print(torch.version.cuda is not None and torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False))"
```

Download the [Uni weights and configuration](https://huggingface.co/x-square-robot/wall-wm-2.0/tree/main/uni) from Hugging Face. This saves `model.safetensors` and `config.yml` in `checkpoints/uni/`.

```bash
hf download x-square-robot/wall-wm-2.0 --include 'uni/*' --local-dir checkpoints
```

Next, [download the Wan files](#wan-assets) to `assets/wan/`. Skip this step if you already have them for VGA.

### Predict actions and video from one observation

The script generates an example image with the three camera views joined together. It also fills the history fields for the start of a task before any earlier images are available. One prediction produces both actions and video.

```bash
python examples/generate_observations.py uni uni-observations
wm-infer run --config uni --weights checkpoints/uni \
  --instruction 'Place the cup on the tray' \
  --input uni-observations/window-0.npz \
  --output uni-output
```

Open `uni-output/video.mp4` to see the nine predicted frames. `uni-output/action.npy` stores the model's output for 32 action steps, with 26 values per step. [Uni input and output formats](uni.md)

## VAP

Download the [VAP weights, configuration and action statistics](https://huggingface.co/x-square-robot/wall-wm-2.0/tree/main/vap) from Hugging Face into `checkpoints/vap/`.

```bash
hf download x-square-robot/wall-wm-2.0 --include 'vap/*' --local-dir checkpoints
```

Next, download the [Qwen text encoder and tokenizer](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) to `checkpoints/vap/qwen/`.

```bash
hf download Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a \
  --local-dir checkpoints/vap/qwen
```

### Predict the next 32 action steps

The first input contains three camera images and the current position, orientation and gripper reading of each arm.

```bash
python examples/generate_observations.py vap vap-observations
wm-infer run --config vap/ar --weights checkpoints/vap \
  --instruction 'Place the cup on the tray' \
  --input vap-observations/window-0.npz \
  --output vap-output
```

Read `vap-output/action.npy` for the predicted targets of both arms. The array has shape `[32, 20]`. Positions and orientations use the same coordinate frame as the input pose.

### Continue with a second observation

Use the two files generated above. The second includes the images and measured arm poses from the movement between predictions. The command processes the two files in order and retains the first input for the next prediction.

```bash
wm-infer run --config vap/ar --weights checkpoints/vap \
  --instruction 'Place the cup on the tray' \
  --input vap-observations/window-0.npz \
  --input vap-observations/window-1.npz \
  --output vap-sequence
```

The next 32 action steps are in `vap-sequence/window-0001/action.npy`. [Observation format and Python example for successive predictions](vap.md)

## VGA

Download the [VGA checkpoint](https://huggingface.co/x-square-robot/wall-wm-2.0/tree/main/vga) from Hugging Face. The command saves the weights, configuration and statistics for poses and actions in `checkpoints/vga/`.

```bash
hf download x-square-robot/wall-wm-2.0 --include 'vga/*' --exclude 'vga/*/*' --local-dir checkpoints
```

Next, [download the Wan files](#wan-assets) to `assets/wan/`. Skip this step if you already have them for Uni.

### Make the first video plan and predict actions

Generate four successive inputs for this example. The command below uses the first one. VGA predicts how the scene will look next and uses that prediction, called a video plan, to guide 32 action steps.

```bash
python examples/generate_observations.py vga vga-observations --windows 4
wm-infer run --config vga --weights checkpoints/vga \
  --instruction 'Place the cup on the tray' \
  --input vga-observations/window-0.npz \
  --output vga-output
```

Read `vga-output/action.npy` for the predicted targets of both arms. The array has shape `[32, 20]`. Positions and orientations use the same coordinate frame as the input pose.

### Continue the task and refresh the plan

This command reads all four files in one session. Each prediction returns 32 action steps. The example files represent an interval of 24 executed steps before each new prediction. Each later file includes images captured during those steps and the arm poses at the end of the interval.

```bash
wm-infer run --config vga --weights checkpoints/vga \
  --instruction 'Place the cup on the tray' \
  --input vga-observations/window-0.npz \
  --input vga-observations/window-1.npz \
  --input vga-observations/window-2.npz \
  --input vga-observations/window-3.npz \
  --output vga-sequence
```

Each prediction produces a new set of actions.

| Prediction | Observation | Video plan | Action file |
| --- | --- | --- | --- |
| 1 | `window-0.npz` | Build the first plan | `vga-sequence/window-0000/action.npy` |
| 2 | `window-1.npz` | Reuse the first plan | `vga-sequence/window-0001/action.npy` |
| 3 | `window-2.npz` | Reuse the first plan | `vga-sequence/window-0002/action.npy` |
| 4 | `window-3.npz` | Build a new plan | `vga-sequence/window-0003/action.npy` |

Run `cat vga-sequence/window-*/run.json` to read each prediction's `replanned` field. A value of `true` means the model generated a new prediction of the upcoming scene on that call. [Use your own inputs and scaling values](vga.md)

## VGA-35B

VGA-35B needs one CUDA GPU and the `vga_35b` and `fa4` extras. At the default 64 frames, a prediction peaks at about 144 GB of GPU memory (`nvidia-smi`).

Download the [VGA-35B weights and configuration](https://huggingface.co/x-square-robot/wall-wm-2.0/tree/main/vga_35b) from Hugging Face. They are saved to `checkpoints/vga_35b/`.

```bash
hf download x-square-robot/wall-wm-2.0 --include 'vga_35b/*' --local-dir checkpoints
```

Next, download the MiniMax-H3 FL2VA files to `assets/minimax-h3/`. They take about 134 GiB of disk space.

```bash
hf download MiniMaxAI/MiniMax-H3 --include 'FL2VA/*' \
  --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc --local-dir assets/minimax-h3
```

Both are licensed under the MiniMax H3 Community License Agreement, except the Qwen3-VL-32B text encoder in the FL2VA files, which is licensed under Apache 2.0; see the [license section of the guide](vga-35b.md#license) for details.

### Predict one event

Generate an example observation and predict one event from it: a video of the event and the action sequence, which is meant to be executed open loop.

```bash
python examples/generate_observations.py vga_35b vga-35b-observations --windows 1
wm-infer run --config vga_35b --weights checkpoints/vga_35b \
  --asset-dir assets/minimax-h3/FL2VA \
  --dataset-type embodiment_0 \
  --instruction 'Place the cup on the tray' \
  --input vga-35b-observations/window-0.npz \
  --output vga-35b-output
```

Read `vga-35b-output/action.npy` for the predicted targets of both arms. With the default 64 frames, the array has shape `[126, 20]`. Positions and orientations use the same coordinate frame as the input pose. `vga-35b-output/video.npy` holds the 64 predicted frames. [Embodiments, frame count and output files](vga-35b.md)

## Wan assets

Uni and VGA use the same Wan video autoencoder, UMT5 text encoder and tokenizer. After installing either model's dependencies, run this once if you need those files. It preserves the tokenizer's `google/umt5-xxl/` directory under `assets/wan/`. [Wan2.2-TI2V-5B files](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/921dbaf3f1674a56f47e83fb80a34bac8a8f203e)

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

If you keep these files elsewhere, pass `--asset-dir` with their directory to Uni or VGA.
