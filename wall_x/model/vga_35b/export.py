"""Export VGA-35B training checkpoints.

A ``video_lora`` checkpoint gives ``video_lora.safetensors``. An ``action_expert``
checkpoint gives ``action_expert.safetensors``, ``config.yaml``, the silence latents
and the action statistics. The first command writes the fp32 video LoRA that
initializes the ``action_expert`` stage; the other two export both stages into
one inference weights directory::

    python -m wall_x.model.vga_35b.export --checkpoint <stage_a_step> --ema --dtype fp32 --out <stage_a_export>
    python -m wall_x.model.vga_35b.export --checkpoint <stage_a_step> --ema --out <weights>
    python -m wall_x.model.vga_35b.export --checkpoint <stage_b_step> --ema --out <weights>
"""

import argparse
import shutil
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file, save_file

from wall_x.model.vga_35b.batch import AUDIO_SHIFT
from wm_infer.models.vga_35b.loading import is_action

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def export(checkpoint, out, *, ema=False, dtype="bf16", sigma_star_seed=0):
    checkpoint, out = Path(checkpoint), Path(out)
    cfg = yaml.safe_load((checkpoint / "config.yml").read_text())
    model = cfg["model"]
    state = load_file(checkpoint / ("model_ema.safetensors" if ema else "model.safetensors"))
    state = {name.removeprefix("dit."): tensor.to(DTYPES[dtype]) for name, tensor in state.items()}
    out.mkdir(parents=True, exist_ok=True)
    if model["stage"] == "video_lora":
        save_file({k: v for k, v in state.items() if ".lora_" in k}, out / "video_lora.safetensors")
        return
    save_file({k: v for k, v in state.items() if is_action(k)}, out / "action_expert.safetensors")
    shutil.copyfile(model["silence_latents"], out / "silence_audio_latents.safetensors")
    shutil.copyfile(cfg["data"]["slot_stats"], out / "action_stats.json")
    low, high = model["video_sigma"]
    settings = {"lora_strength": model["lora_strength"],
                "sampling": {"video_shift": model["shift"], "audio_shift": AUDIO_SHIFT, "action_shift": model["shift"],
                             "sigma_star": (low + high) / 2, "sigma_star_seed": sigma_star_seed}}
    (out / "config.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ema", action="store_true", help="export the EMA weights")
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="bf16")
    parser.add_argument("--sigma-star-seed", type=int, default=0, help="noise seed of the video re-noising step")
    args = parser.parse_args()
    export(args.checkpoint, args.out, ema=args.ema, dtype=args.dtype, sigma_star_seed=args.sigma_star_seed)


if __name__ == "__main__":
    main()
