# VGA

[Simplified Chinese](vga.zh-CN.md) · [Quickstart](quickstart.md#vga)

## Install

You need a CUDA GPU and Python 3.10 or later. For a source install, work from `wm-infer/` in the repository or the root of the unpacked source package. For a wheel install, copy `examples/` and `docs/examples/` from the matching source release into your working directory, keeping their relative paths. Run the remaining commands from that same directory.

To create an environment, run these commands in your working directory.

```bash
python3 -m venv .venv
. .venv/bin/activate
```

### Install from source

```bash
python -m pip install '.[vga]'
```

### Install from a wheel

Replace the example filename with the path to your downloaded wheel. Keep `[vga]` to install the dependencies for VGA.

```bash
python -m pip install './wm_infer-0.1.0-py3-none-any.whl[vga]'
```

## Prepare the weights and assets

Download the [VGA checkpoint](https://huggingface.co/x-square-robot/wall-wm-2.0/tree/main/vga/teacher) from Hugging Face. The command saves the weights, configuration and statistics for poses and actions in `checkpoints/vga/teacher/`.

```bash
hf download x-square-robot/wall-wm-2.0 --include 'vga/teacher/*' --local-dir checkpoints
```

Keep the downloaded files together. The `resolved_stats_file` entry in `mot_chunk_relative_stats_manifest.json` points to the statistics file relative to the weight directory.

Run the command below to get the Wan video autoencoder at `assets/wan/Wan2.2_VAE.pth`, the text encoder at `assets/wan/models_t5_umt5-xxl-enc-bf16.pth` and the tokenizer in `assets/wan/google/umt5-xxl/`. You can share these files with Uni. [Wan files](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/921dbaf3f1674a56f47e83fb80a34bac8a8f203e)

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

## Run the released VGA weights

The commands below use `vga/teacher`. Generate four successive observations to try the first prediction, reuse the video plan and replan. Generate the inputs once and use a fresh output directory for each run.

```bash
python examples/generate_observations.py vga vga-observations --windows 4
```

VGA predicts upcoming camera images and uses that prediction as a video plan to guide action prediction. The released configuration uses 20 denoising iterations to build a plan and 20 to predict each set of actions. Each action prediction returns 32 steps. Each command starts a fresh session and reads its `--input` files in order. By default, one video plan guides three action predictions, including the call that built it.

![VGA uses one video plan for three action predictions, then makes a new plan from later observations](figures/vga-planning.png)

The example simulates executing the first 24 action steps before each next prediction. Each later input contains camera images from those steps and the arm poses at the end of step 24.

### Build the first video plan

On a 32 GB GPU, add `--cpu-offload` to the inference commands below, or pass `cpu_offload=True` to `create_pipeline` in Python. VGA keeps the text encoder and video plan cache in system RAM and transfers each part to the GPU as needed. For this example, allow about 11 GiB of RAM for the encoder and 14 GiB per active plan, in addition to normal process memory. Transfers can increase prediction time.

```bash
wm-infer run --config vga/teacher --weights checkpoints/vga/teacher \
  --instruction 'Place the cup on the tray' \
  --input vga-observations/window-0.npz \
  --output vga-output
```

The first 32 action steps are in `vga-output/action.npy`.

### Reuse the video plan

```bash
wm-infer run --config vga/teacher --weights checkpoints/vga/teacher \
  --instruction 'Place the cup on the tray' \
  --input vga-observations/window-0.npz \
  --input vga-observations/window-1.npz \
  --input vga-observations/window-2.npz \
  --output vga-reuse
```

The second and third predictions follow the first plan, each producing a new set of actions. Read them in `vga-reuse/window-0001/action.npy` and `vga-reuse/window-0002/action.npy`.

### Build a new plan from a later observation

```bash
wm-infer run --config vga/teacher --weights checkpoints/vga/teacher \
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
| First | `window-0.npz` | Build the first plan | `vga-sequence/window-0000/action.npy` |
| Second | `window-1.npz` | Reuse the first plan | `vga-sequence/window-0001/action.npy` |
| Third | `window-2.npz` | Reuse the first plan | `vga-sequence/window-0002/action.npy` |
| Fourth | `window-3.npz` | Build a new plan | `vga-sequence/window-0003/action.npy` |

Read the run records for each prediction. The `replanned` field is `true` when VGA creates a new plan. The four values are `true`, `false`, `false` and `true`.

```bash
cat vga-sequence/window-*/run.json
```

On CUDA 13 systems that support FlashAttention 4, use `[vga,fa4]` when installing from source or a `.whl` file to install the optional acceleration dependencies.

## Observations and outputs

Provide an instruction and the images and arm data captured at the same instant. In `views`, put the three RGB `uint8` images in front, left wrist and right wrist order. In `state`, put 10 values for the left arm followed by 10 for the right arm. For each arm, give XYZ position in metres, the six numbers from the first two rows of its world rotation matrix, and the gripper reading in the units used by the weights.

To read the predicted targets for both arms, open `action.npy` or use `result["action"]` in Python. Positions and orientations use the same coordinates as the input `state`. Each result array has shape `[32, 20]`. The 32 rows are the predicted action steps.

`normalized_action` stores the model output in its numeric scale. `local_action` stores the intermediate values after rescaling, in the coordinate system used by the weights. For weights that represent changes relative to the robot's body, VGA rotates the changes into world coordinates before calculating the final target pose.

### Scaling values for poses and actions

The statistics supplied with the weights provide scaling values for measured poses and predicted actions. The released weights select the default automatically. Other manifests can set `default_dataset_type`, and a single group is selected automatically. To choose a different group or to use weights with several groups and no default, pass a name listed in `dataset_types` with `--dataset-type` or the Python option `dataset_type`. This selects the pose and action scaling values together. When gripper calibration is provided, `_provenance.gripper_ratio_by_domain` in the statistics file lists the closed and open gripper readings.

## Successive predictions in Python

Reuse a Python session to process observations as they arrive. Run the example in the working directory where you generated `vga-observations/`. It uses the first two files.

```python
import numpy as np

from wm_infer import create_pipeline

with create_pipeline("vga/teacher", weights="checkpoints/vga/teacher") as pipeline:
    session = pipeline.new_session(seed=42)
    for index in range(2):
        with np.load(f"vga-observations/window-{index}.npz", allow_pickle=False) as observation:
            request = dict(observation)
        request["instruction"] = request["instruction"].item()
        request["window_index"] = request["window_index"].item()
        result = pipeline.predict(request, session=session)

print(result["action"].shape)
```

The final line prints `(32, 20)`, the shape of the second prediction's action array.

Each call returns 32 predicted action steps. The example uses inputs prepared as though the first 24 steps had been performed before the next prediction. Supply the 11 sets of three camera images from steps 2, 4, …, 22 in `recent_views`, and the three images and arm data from step 24 in `views` and `state`. For a different number of executed steps, set `execution_steps` when creating the pipeline. Open a new session when starting a new task.
