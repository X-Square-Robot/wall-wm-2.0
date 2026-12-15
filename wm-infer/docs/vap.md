# VAP

[Simplified Chinese](vap.zh-CN.md) · [Quickstart](quickstart.md#vap)

## Install

You need a CUDA GPU and Python 3.10 or later. For a source install, work from `wm-infer/` in the repository or the root of the unpacked source package. For a wheel install, copy `examples/` and `docs/examples/` from the matching source release into your working directory, keeping their relative paths. Run the remaining commands from that same directory.

To create an environment, run these commands in your working directory.

```bash
python3 -m venv .venv
. .venv/bin/activate
```

### Install from source

```bash
python -m pip install '.[vap]'
```

### Install from a wheel

Replace the example filename with the path to your downloaded wheel. Keep `[vap]` to install the dependencies for VAP.

```bash
python -m pip install './wm_infer-0.1.0-py3-none-any.whl[vap]'
```

## Prepare the weights and assets

Download the [VAP weights, configuration and action statistics](https://huggingface.co/x-square-robot/wall-wm-2.0/tree/main/vap) from Hugging Face into `checkpoints/vap/`.

```bash
hf download x-square-robot/wall-wm-2.0 --include 'vap/*' --local-dir checkpoints
```

Once you download Qwen, the directory will contain these files.

```text
checkpoints/vap/
├── model.safetensors
├── config.yml
├── action_stats.json
├── normalizer_action.pth
└── qwen/
```

Run the command below to download the Qwen files used in the example. Check that the `config.yml` supplied with your weights points to the Qwen directory and action statistics file above. [Qwen files](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) · [Asset paths](#asset-paths)

```bash
hf download Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a \
  --local-dir checkpoints/vap/qwen
```

## Run the CLI

Generate two observations for the examples below. The first contains the three camera images and the current state of both arms. The second also contains the history between predictions. Generate the inputs once and use a fresh output directory for each run.

```bash
python examples/generate_observations.py vap vap-observations --windows 2
```

### Predict from one observation

Use `vap/single_frame` to predict 32 action steps from the current camera images and arm poses. Read the output in `vap-single/action.npy`.

```bash
wm-infer run --config vap/single_frame --weights checkpoints/vap \
  --instruction 'Place the cup on the tray' \
  --input vap-observations/window-0.npz \
  --output vap-single
```

### Start a sequence of predictions

Use `vap/ar` for successive predictions within one task. The first prediction takes just the current observation and saves its actions in `vap-ar-first/action.npy`.

```bash
wm-infer run --config vap/ar --weights checkpoints/vap \
  --instruction 'Place the cup on the tray' \
  --input vap-observations/window-0.npz \
  --output vap-ar-first
```

### Predict twice in one session

Pass both files in order within one command. The command retains the first observation for the second prediction. The second file also includes the camera images and arm poses measured during the movement between predictions.

![VAP predicts the first actions from the current observation and uses measured history to predict the next actions](figures/vap-continuous-inference.png)

A0 and A1 in the diagram are the first and second action predictions.

```bash
wm-infer run --config vap/ar --weights checkpoints/vap \
  --instruction 'Place the cup on the tray' \
  --input vap-observations/window-0.npz \
  --input vap-observations/window-1.npz \
  --output vap-sequence
```

Read the two action arrays in `vap-sequence/window-0000/action.npy` and `vap-sequence/window-0001/action.npy`.

## Observations and outputs

Provide an instruction and the images and arm data captured at the same instant. In `views`, put the three RGB `uint8` images in front, left wrist and right wrist order. In `state`, put 10 values for the left arm followed by 10 for the right arm. For each arm, give XYZ position in metres, the six numbers from the first two rows of its world rotation matrix, and the gripper reading in the units used by the weights.

To read the predicted targets for both arms, open `action.npy` or use `result["action"]` in Python. Positions and orientations use the same coordinates as the input `state`. Each result array has shape `[32, 20]`. The 32 rows are the predicted action steps.

`normalized_action` stores the model output in its numeric scale. `local_action` stores the intermediate values after rescaling, with position and rotation changes measured from the current pose.

## Successive predictions in Python

Each CLI invocation starts a fresh session. In Python, reuse a session to process observations as they arrive. Run this example from the directory containing `vap-observations/`. It reads the two files generated above.

```python
import numpy as np

from wm_infer import create_pipeline

with create_pipeline("vap/ar", weights="checkpoints/vap") as pipeline:
    session = pipeline.new_session()
    for index in range(2):
        with np.load(f"vap-observations/window-{index}.npz", allow_pickle=False) as observation:
            request = dict(observation)
        request["instruction"] = request["instruction"].item()
        request["window_index"] = request["window_index"].item()
        result = pipeline.predict(request, session=session)

print(result["action"].shape)
```

The final line prints `(32, 20)`, the shape of the second prediction's action array.

The first prediction uses the current views and arm poses. For each later prediction in the same task, reuse the session and provide the data measured since the previous prediction. Keep camera order the same as in `views` and arrange measurements from oldest to newest.

| Field | Shape | Contents |
| --- | --- | --- |
| `history_views` | `[3, 16, H, W, 3]` | Three cameras with 16 RGB frames per camera. `H` and `W` are image height and width. Each camera's last frame must match its current image in `views`. |
| `history_states` | `[32, 20]` | Actual arm measurements for 32 movement steps, with the last row matching the current `state`. |

Use `window_index=0` for the first prediction. For each new prediction in the session, pass the next number, starting with `1`. Sending the most recent successful index again returns a copy of its saved result. Reset the session before changing the instruction. Use the same current inputs for a single-frame prediction.

## Asset paths

The action statistics that come with the weights contain the values used to convert between the model's numeric scale and the action values. VAP selects the only group automatically when there is one. When there are several, choose the matching name from `action_stats.json` with `--normalizer-key` or the Python option `normalizer_key`. For a group containing profiles, use `group/profile`.

For the example layout, set `model.qwen35_model_path` to `qwen` and `data.normalizer_config.customized_action_statistic_dof` to `action_stats.json` in `config.yml`. Relative paths resolve from that file's directory. For files in other locations, pass `--qwen-dir` or `--stats-file` on the command line, or `qwen_dir` or `stats_file` in Python.

## GPU memory

If the second prediction runs out of GPU memory, add `--engine off` to the command and rerun it. This turns off CUDA Graph acceleration.
