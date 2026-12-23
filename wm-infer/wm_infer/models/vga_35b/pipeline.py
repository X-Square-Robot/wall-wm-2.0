"""VGA-35B: one instruction and the current views -> the video and actions of a whole event."""
import os
from pathlib import Path

import torch
import yaml

from .loading import load_action_expert, load_base, load_lora, read_silence
from .packing import legal_frames
from .processing import ActionStats, clean_instruction, mosaic
from .sampler import sample


def _deterministic():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


class Pipeline:
    """Constructing a pipeline turns on deterministic algorithms for the process, so a request with the same
    seeds gives the same result on the same hardware and software."""

    def __init__(self, config):
        if not config.asset_dir:
            raise ValueError("asset_dir: supply the MiniMax-H3 FL2VA folder")
        _deterministic()
        self.config = config
        weights = Path(config.weights)
        settings = yaml.safe_load((weights / "config.yaml").read_text())
        self.sampling = settings["sampling"]
        self.stats = ActionStats.load(config.stats_file or weights / "action_stats.json", config.dataset_type)
        device = torch.device("cuda" if config.device == "auto" else config.device)
        self.model, self.text_encoder, self.vae = load_base(config.asset_dir, device, action_expert=True, decoder=True)
        load_lora(self.model, weights / "video_lora.safetensors", settings["lora_strength"])
        load_action_expert(self.model, weights / "action_expert.safetensors")
        self.silence = read_silence(weights / "silence_audio_latents.safetensors")

    def new_session(self):
        """Every request is a whole event, so there is no state to carry."""
        return None

    @torch.inference_mode(False)
    @torch.no_grad()
    def predict(self, request, *, session=None):
        image = torch.from_numpy(mosaic(request["views"]))
        frames = legal_frames(self.config.frames)
        latents, normalized = sample(
            self.model, self.text_encoder, self.vae, self.silence, image, clean_instruction(request["instruction"]),
            frames=frames, embodiment=self.stats.embodiment, video_steps=self.config.video_steps,
            action_steps=self.config.steps, seed=request.get("seed", self.config.seed),
            action_seed=request.get("action_seed", self.config.action_seed), **self.sampling)
        output = self.stats.decode(normalized.cpu().numpy(), request["state"])
        output["video"] = self.vae.decode(latents).cpu().numpy()
        output["latents"] = latents.cpu().numpy()
        return output

    def close(self):
        self.model = self.text_encoder = self.vae = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
