"""Uni's inference entry point for an already loaded checkpoint."""
from contextlib import AbstractContextManager, nullcontext
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from wm_infer.config import relative_paths
from wm_infer.wan import DEFAULT_ASSET_DIR
from .config import build_model, read_config
from .data import denormalize_action, history_arrays, load_history, normalize_action, pixel_tensor
from .inference import accelerate
from .weights import load_weights


MODES = ("ti2a", "ti2v", "ti2va", "tia2v", "tiv2a", "tiav", "tiva")
VIDEO_MODES = {"ti2v", "ti2va", "tia2v", "tiav", "tiva"}
CONFIG_PATHS = {"asset_dir", "action_dit_pretrained_path", "manifest", "instruction_table", "output_dir"}
BUILTIN_MODEL_CONFIG = Path(__file__).parents[2] / "configs/models/uni/model.yaml"


def _pixels(value, *, video=False):
    if isinstance(value, (str, Path)):
        path = Path(value)
        if path.suffix == ".npy":
            value = np.load(path, allow_pickle=False)
        elif video and path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as archive:
                value = archive["frames"]
        elif video:
            import imageio.v2 as imageio
            value = np.stack(imageio.mimread(path))
        else:
            from PIL import Image
            with Image.open(path) as image:
                value = np.asarray(image.convert("RGB"))
    value = np.asarray(value)
    if value.ndim != (4 if video else 3) or value.shape[-1] != 3:
        raise ValueError("expected RGB pixels in channels-last order")
    if video and value.shape[0] != 9:
        raise ValueError("condition_video: expected nine frames")
    return value


def _validate_model_config(config):
    reference = read_config(BUILTIN_MODEL_CONFIG)
    model = config["model"]
    # The other optional model settings have the same defaults in build_model.
    defaults = {"num_history_frames": 0, "action_video_read_mode": "current_only"}
    for field, expected in reference["model"].items():
        if model.get(field, defaults.get(field, expected)) != expected:
            raise ValueError(f"The Uni preset requires model.{field}={expected!r}")
    data = config["data"]
    if tuple(data["image_size"]) != tuple(reference["data"]["image_size"]) or data.get("source_fps", 24) != 20:
        raise ValueError("The Uni preset requires 384x320 mosaics at source_fps=20")
    if data.get("action_normalization") not in ("identity", {"type": "identity"}):
        raise ValueError("The Uni preset requires data.action_normalization=identity")


class Pipeline(AbstractContextManager):
    def __init__(self, config):
        self.config = config
        self.use_uni_profile = config.execution_profile == "uni"
        path = Path(config.weights)
        if path.is_dir():
            if config.model_config:
                raise ValueError("Uni checkpoint directories include their own config. Omit model_config.")
            if (path / "config.json").is_file() or (path / "COMPLETE").is_file():
                # Pass the export directory to load_weights so it verifies the checksums.
                self.model_config_path = path / "config.json"
            else:
                self.model_config_path = path / "config.yml"
                path = path / "model.safetensors"
        elif config.model_config:
            self.model_config_path = Path(config.model_config)
        elif self.use_uni_profile:
            self.model_config_path = BUILTIN_MODEL_CONFIG
        else:
            raise ValueError("Bare compatible weights require model_config")
        self.model_config = read_config(self.model_config_path)
        architecture = self.model_config["model"].get("architecture", "wan22_5b")
        if config.tiled and architecture == "wan22_5b":
            raise ValueError("Uni 5B requires untiled VAE encoding. Set tiled=False or use --tiled 0.")
        if self.use_uni_profile and self.model_config_path != BUILTIN_MODEL_CONFIG:
            _validate_model_config(self.model_config)
        self.frozen_config = deepcopy(self.model_config)
        if architecture != "tiny_test_only":
            model = self.model_config["model"]
            default_assets = DEFAULT_ASSET_DIR.resolve() if self.use_uni_profile else "assets/wan22"
            assets = config.asset_dir or model.get("asset_dir", default_assets)
            model["asset_dir"] = str(self.model_config_path.parent / Path(assets).expanduser())
            if model.get("action_dit_pretrained_path"):
                model["action_dit_pretrained_path"] = str(
                    self.model_config_path.parent / Path(model["action_dit_pretrained_path"]).expanduser())
        self.device = config.device
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.use_uni_profile and (
            torch.device(self.device).type != "cuda" or not torch.cuda.is_available()
            or torch.version.cuda is None or torch.cuda.get_device_capability(self.device)[0] < 8
        ):
            raise ValueError("The Uni preset requires a CUDA device with native BF16 support")
        if self.device == "cuda":
            self.device = f"cuda:{torch.cuda.current_device()}"
        if architecture == "tiny_test_only":
            seed = (self.model_config.get("train") or {}).get("seed")
            if seed is None:
                seed = (self.model_config.get("hyperparams") or {}).get("seed")
            if seed is None:
                raise ValueError("Uni tiny requires train.seed or hyperparams.seed")
            torch.manual_seed(int(seed))
        self.model = build_model(self.model_config, device=self.device, checkpoint=str(path))
        load_weights(self.model, str(path))
        self.model.eval()
        accelerate(self.model, config.engine, ordered_kernels=config.ordered_kernels)
        options = self.model._inference_options
        if self.use_uni_profile and options is not None:
            # Sparse history grows to five frames. Keep the current denoiser shape
            # and the three VAE graphs for the current image, history and decoding.
            options.max_graphs = 1
            options.codecs.capacity = 3

    def _history(self, history, size):
        if bool(self.model.num_history_frames) != (history is not None):
            raise ValueError(f"This Uni checkpoint expects {self.model.num_history_frames} history frames")
        if history is None:
            return {}
        settings = dict(num_history_frames=self.model.num_history_frames,
                        history_sampling=self.model.history_sampling)
        read = load_history if isinstance(history, (str, Path)) else history_arrays
        tensors = read(history, settings, size, normalized=self.use_uni_profile)
        return {key: value.unsqueeze(0) for key, value in tensors.items()}

    @torch.no_grad()
    def predict(self, request):
        device = torch.cuda.device(self.device) if self.device.startswith("cuda:") else nullcontext()
        precision = torch.autocast("cuda", dtype=torch.bfloat16) if self.use_uni_profile else nullcontext()
        with device, precision:
            return self._predict(request)

    def _predict(self, request):
        model = self.model
        if model is None:
            raise RuntimeError("Uni pipeline is closed")
        mode = request.get("mode", self.config.mode)
        if mode not in MODES:
            raise ValueError(f"mode: unknown Uni task {mode!r}")
        steps = request.get("steps", self.config.steps)
        if type(steps) is not int or steps < 1:
            raise ValueError("steps: expected a positive integer")
        seed = request.get("seed", self.config.seed)
        if self.use_uni_profile and (mode != self.config.mode or steps != self.config.steps or seed != self.config.seed):
            raise ValueError("The Uni preset requires TI2VA, 10 steps and seed 42")
        action = request.get("condition_action")
        video = request.get("condition_video")
        if (action is not None) != (mode == "tia2v"):
            raise ValueError("condition_action is required exactly for tia2v")
        if (video is not None) != (mode == "tiv2a"):
            raise ValueError("condition_video is required exactly for tiv2a")
        if video is not None:
            video = _pixels(video, video=True)
        image = request.get("image")
        if image is None and video is None:
            raise ValueError("image: expected an RGB image")
        image = _pixels(image) if image is not None else video[0]
        size = tuple(self.model_config["data"]["image_size"])
        if image.shape[:2] != size or (video is not None and video.shape[1:3] != size):
            raise ValueError(f"expected image size {size}")
        history = self._history(request.get("history"), size)
        dim = int(self.model_config["model"]["action_dim"])
        normalization = self.model_config["data"]["action_normalization"]
        if action is not None:
            if isinstance(action, (str, Path)):
                action = np.load(action, allow_pickle=False)
            action = np.asarray(action, dtype=np.float32)
            if action.shape != (32, dim):
                raise ValueError(f"condition_action: expected shape [32,{dim}]")
            action = torch.from_numpy(normalize_action(action, normalization, dim).copy())[None]
        pixels = pixel_tensor(image, normalized=self.use_uni_profile, field="image")[None]
        if video is not None:
            video = pixel_tensor(video, normalized=False, field="condition_video")[None]
        origin = 40.0 if model.num_history_frames else 0.0
        positions = torch.zeros(1, 32, 3)
        positions[:, :, 0] = origin + torch.arange(1, 33).float() / 4.0
        context, mask = model.encode_prompt(request["instruction"])
        output = model.sample(
            input_image=pixels.to(self.device), context=context, context_mask=mask,
            video_temporal_position_ids=torch.tensor([[origin, origin + 4, origin + 8]], dtype=torch.long),
            action_rope_position_ids=positions, mode=mode, num_inference_steps=steps,
            seed=seed, tiled=self.config.tiled,
            return_video=mode in VIDEO_MODES, condition_action=action, condition_video=video,
            video_history=history.get("video_history"),
            video_history_valid_mask=history.get("video_history_valid_mask"),
            video_history_frame_indices=history.get("video_history_frame_indices"),
        )
        result = {"stage_timings": output["stage_timings"]}
        if "action" in output:
            result["action"] = denormalize_action(output["action"][0].numpy(), normalization, dim)
        if "video" in output:
            result["video"] = np.stack(output["video"])
        return result

    def write_result(self, directory, request, result):
        import json
        import imageio.v2 as imageio

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        fps = None
        for key in ("action", "video"):
            if key in result:
                np.save(directory / (key + ".npy"), result[key])
        source_fps = float(self.model_config["data"].get("source_fps", 24))
        if "video" in result:
            fps = source_fps / int(self.model_config["model"].get("video_stride", 4))
            imageio.mimsave(directory / "video.mp4", result["video"], fps=fps)
        options = self.model._inference_options
        config_dir = self.model_config_path.parent
        history = request.get("history")
        paths = relative_paths(dict(weights=self.config.weights, config=self.model_config_path,
                                    model_assets=self.model.model_paths, condition_action=request.get("condition_action"),
                                    condition_video=request.get("condition_video"),
                                    history_npz=history if isinstance(history, (str, Path)) else None))
        info = dict(mode=request.get("mode", self.config.mode), seed=request.get("seed", self.config.seed),
                    steps=request.get("steps", self.config.steps), engine=options.engine if options else "eager",
                    requested_engine=self.config.engine,
                    **paths, frozen_config=relative_paths(self.frozen_config, config_dir, CONFIG_PATHS),
                    resolved_config=relative_paths(self.model_config, config_dir, CONFIG_PATHS),
                    instruction=request["instruction"], source_fps=source_fps, output_fps=fps,
                    stage_timings=result["stage_timings"], outputs=sorted(set(result) & {"action", "video"}))
        if self.config.ordered_kernels is not None:
            info["ordered_kernels"] = bool(options and options.ordered_norms)
        if self.use_uni_profile:
            info.update(execution_profile=self.config.execution_profile, input_format="rgb_float32_minus1_to1",
                        cuda_bf16_autocast=True)
        (directory / "run.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    def close(self):
        self.model = None

    def __exit__(self, *_):
        self.close()
