# Uni

[Simplified Chinese](uni.zh-CN.md) · [Quickstart](quickstart.md#uni)

## Install

You need a CUDA GPU and Python 3.10 or later. For a source install, work from `wm-infer/` in the repository or the root of the unpacked source package. For a wheel install, copy `examples/` and `docs/examples/` from the matching source release into your working directory, keeping their relative paths. Run the remaining commands from that same directory.

To create an environment, run these commands in your working directory.

```bash
python3 -m venv .venv
. .venv/bin/activate
```

### Install from source

```bash
python -m pip install '.[uni]'
```

### Install from a wheel

Replace the example filename with the path to your downloaded wheel. Keep `[uni]` to install the dependencies for Uni.

```bash
python -m pip install './wm_infer-0.1.0-py3-none-any.whl[uni]'
```

### Check BF16 support

The Uni weights require hardware support for BF16 on the GPU. Run this check in the environment where you installed the dependencies. `True` means the current GPU meets this requirement.

```bash
python -c "import torch; print(torch.version.cuda is not None and torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False))"
```

## Prepare the weights and assets

Download the [Uni weights and configuration](https://huggingface.co/x-square-robot/wall-wm-2.0/tree/main/uni) from Hugging Face. This saves `model.safetensors` and `config.yml` in `checkpoints/uni/`.

```bash
hf download x-square-robot/wall-wm-2.0 --include 'uni/*' --local-dir checkpoints
```

Pass the directory to `--weights` to load both files. If you only have the original weight file, pass its path to use the built-in model configuration.

Run the command below to get the Wan video autoencoder at `assets/wan/Wan2.2_VAE.pth`, the text encoder at `assets/wan/models_t5_umt5-xxl-enc-bf16.pth` and the tokenizer in `assets/wan/google/umt5-xxl/`. You can share these files with VGA. [Wan files](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/921dbaf3f1674a56f47e83fb80a34bac8a8f203e)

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

If the Wan files are in a different directory, pass that directory to `--asset-dir` when running inference.

## Run the example

The script writes the combined three-camera image and the history markers for the start of a task to the example input file. Generate the example input once and use a fresh output directory for each prediction.

```bash
python examples/generate_observations.py uni uni-observations
wm-infer run --config uni --weights checkpoints/uni \
  --instruction 'Place the cup on the tray' \
  --input uni-observations/window-0.npz \
  --output uni-output
```

By default, Uni uses 10 denoising steps to predict actions and video together. `uni-output/video.mp4` contains the nine predicted frames. `uni-output/action.npy` stores the model's predictions directly as a `[32, 26]` array, with one action step per row. Interpreting the 26 columns in robot units requires the column definitions and conversion rules for the weights you loaded.

![Uni's video and action experts exchange features during 10 joint denoising steps. The results are saved as video.mp4 and action.npy.](figures/uni-inference.png)

## Observation format

With `--config uni`, supply the current image made from the three camera views as a NumPy `float32` array or `.npy` file. Its shape is `[384, 320, 3]` and its RGB values are in `[-1, 1]`. In `history_frames`, stack the five earlier images in time order into an array of shape `[5, 384, 320, 3]`.

If the current frame number is `p`, count back `160`, `128`, `96`, `64` and `32` frames. These are the frame numbers in the recording. The model uses a separate set of position IDs, `[0, 8, 16, 24, 32]`, for the five history slots.

For example, at frame `160` in a recording numbered from `0`, set the history fields as follows.

| Field | Value |
| --- | --- |
| `history_current_episode_position` | `160` |
| `history_episode_positions` | `[0, 32, 64, 96, 128]` |
| `history_temporal_ids` | `[0, 8, 16, 24, 32]` |
| `history_valid` | `[True, True, True, True, True]` |

If a history position falls before frame `0`, use the first image for that slot and set its `history_valid` entry to `False`. Use `--input` with a single `.npz` file containing `image` and the five history fields. For separate files, use `--image` for the current image and `--history-npz` for the history file.

## Using your own cameras

The example script above generates inputs that Uni can use directly. For your own cameras, you can pass any already combined image that meets the [observation format](#observation-format).

Use the steps below as a reference for preparing inputs from raw camera images. Take RGB images from the front, left wrist and right wrist cameras at the same instant. All sizes are height × width.

1. Resize each `uint8` image to 240 × 320.
2. Convert to `float32`, then resize the front image to 256 × 320 and each wrist image to 128 × 160.
3. Put the front view above the two wrist views, left wrist on the left. Scale the joined image with `rgb / 255.0 * 2.0 - 1.0` and save it as NumPy `float32` to preserve the fractional values from the second resize. Apply the same steps to every history image.

The reference procedure uses antialiased bilinear interpolation for both resizes. It runs the first on the CPU and the second on the GPU, with `align_corners=False` and `antialias=True` for the second.

At the start of an episode, mark all five history slots invalid in `history_valid`. If you start partway through a recording, supply the frames available at the history positions listed above.

## Custom Uni checkpoints

Use a custom inference configuration to choose a task. Put the compatible weight file `model.safetensors` and its accompanying model configuration `model-config.yaml` in `checkpoints/uni-custom/`. Save the example below as `checkpoints/uni-custom/recipe.yaml` and pass that path to `--config`. The `weights` field, or `--weights` on the command line, points to the weight file or complete export. `model_config` points to the accompanying configuration that describes the model.

```yaml
model_type: uni
weights: model.safetensors
model_config: model-config.yaml
asset_dir: ../../assets/wan
```

If the weight file comes with `config.json`, use `model_config: config.json` and `weights: model.safetensors`. To load a complete export with `model.safetensors`, `config.json`, `provenance.json`, `sha256.json` and `COMPLETE`, set `weights` to the export directory and omit `model_config`.

### Inspect the effective configuration

Check the inference configuration and print the settings after applying any overrides.

```bash
wm-infer config validate --config checkpoints/uni-custom/recipe.yaml --dump-effective
```

Relative paths in the inference configuration resolve from its YAML file's directory. Command-line and Python overrides take precedence and resolve their paths from the working directory. `--dump-effective` prints paths relative to that working directory. Relative Wan file paths inside the model configuration resolve from that configuration file's directory.

### Prepare the observation

Prepare `uni-custom-observations/window-0.npz` with a current RGB `uint8` `image` at the size specified by the model configuration. Check `model.num_history_frames` in that configuration. A value of `5` requires five history frames alongside the current image. With `0` or an unset field, supply the current image on its own.

Fill in the five history fields shown above according to `model.history_sampling`. `sparse` selects frames at intervals, and `anchor_recent` combines the first frame with recent frames. Put the history fields alongside `image` in the `.npz` file passed to `--input`. For separate files, use `--image` for the current image and `--history-npz` for the history file. In Python, set the request's `history` field to a dictionary or a `.npz` path. [History field example](#observation-format)

### Choose a task

```bash
wm-infer run --config checkpoints/uni-custom/recipe.yaml --mode ti2va \
  --instruction 'Place the cup on the tray' \
  --input uni-custom-observations/window-0.npz \
  --output uni-custom-joint
```

Choose a task with `--mode` and a fresh directory with `--output`. In Python, pass `mode` to `predict`.

| Mode | Result | Additional input |
| --- | --- | --- |
| `ti2va` | Predict actions and video together | — |
| `ti2a` | Predict actions | — |
| `ti2v` | Predict video | — |
| `tia2v` | Predict video from given actions | `--condition-action` |
| `tiv2a` | Predict actions from a given video | `--condition-video` |
| `tiav` | Predict actions, then use them to predict video | — |
| `tiva` | Predict video, then use it to predict actions | — |

### Use actions or video as a condition

The first command uses the action file from the preceding prediction. To use your own actions, provide an array of shape `[32, D]`, where `D` is `model.action_dim` in the model configuration. Use the column order and units defined for your weights. If the configuration includes action scaling, the program converts the input values for the model. For the second command, save nine RGB `uint8` frames at the configured input size to `uni-custom-observations/video.npy`.

```bash
wm-infer run --config checkpoints/uni-custom/recipe.yaml --mode tia2v \
  --instruction 'Place the cup on the tray' \
  --input uni-custom-observations/window-0.npz \
  --condition-action uni-custom-joint/action.npy \
  --output uni-custom-video

wm-infer run --config checkpoints/uni-custom/recipe.yaml --mode tiv2a \
  --instruction 'Place the cup on the tray' \
  --input uni-custom-observations/window-0.npz \
  --condition-video uni-custom-observations/video.npy \
  --output uni-custom-actions
```

The outputs are `uni-custom-video/video.mp4` and `uni-custom-actions/action.npy`. With `tiv2a`, a condition video can also supply the current image from its first frame.

The Python API returns `uint8` video frames or floating-point action arrays according to the selected task. When the model configuration provides action scaling, the program converts the output back to the action units. With `identity` scaling, it returns the model's values as produced. The command line writes the corresponding `action.npy`, `video.npy` and `video.mp4` files and records the run settings in `run.json`. Use a fresh output directory for each run.

Paths in `run.json` use the invocation's working directory. Paths inside its model configuration snapshots use the directory containing the recorded configuration file.

### Inspect intermediate sampling results

Use this example with the custom configuration and input above for weights that take only the current image (`model.num_history_frames: 0` or unset). The example calls `pipeline.model.sample` directly to read the model's action values and the states recorded at each denoising iteration.

```python
import numpy as np
import torch

from wm_infer import create_pipeline

with create_pipeline("checkpoints/uni-custom/recipe.yaml") as pipeline, torch.no_grad():
    model = pipeline.model
    with np.load("uni-custom-observations/window-0.npz", allow_pickle=False) as observation:
        image = torch.from_numpy(observation["image"]).permute(2, 0, 1).unsqueeze(0)
    image = image.to(device=model.device, dtype=torch.float32) / 255.0 * 2.0 - 1.0
    context, mask = model.encode_prompt("Place the cup on the tray")
    action_positions = torch.zeros(1, 32, 3)
    action_positions[0, :, 0] = torch.arange(1, 33).float() / 4.0
    result = model.sample(
        input_image=image,
        context=context,
        context_mask=mask,
        video_temporal_position_ids=torch.tensor([[0, 4, 8]]),
        action_rope_position_ids=action_positions,
        mode="ti2va",
        num_inference_steps=pipeline.config.steps,
        seed=pipeline.config.seed,
        tiled=pipeline.config.tiled,
        return_trace=True,
    )

print(tuple(result["action"].shape))
print(len(result["trace"]))
```

The first line prints `(1, 32, D)`. The second prints the number of denoising iterations recorded in `result["trace"]`.
