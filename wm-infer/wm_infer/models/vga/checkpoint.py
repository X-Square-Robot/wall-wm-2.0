"""Check the rCM release contract before allocating model weights."""
import json
from pathlib import Path


def verify_ema_recipe(config):
    if not config.ema_dir:
        raise ValueError("ema_dir: supply the completed rCM EMA checkpoint directory")
    root = Path(config.ema_dir)
    marker = root / "COMPLETED"
    if not marker.is_file():
        raise ValueError(f"incomplete checkpoint: {marker}")
    with (root / "components.json").open() as manifest, (root / "sampling.json").open() as schedule:
        components, sampling = json.load(manifest), json.load(schedule)
    trained = components["counters"]["student"]
    updates = components["state"]["ema"]["updates"]
    if any(type(step) is not int or step != config.ema_step for step in (trained, updates)):
        raise ValueError(f"expected rCM step {config.ema_step} EMA, got student step {trained}, EMA update {updates}")
    if sampling != components["sampling"] or sampling["steps"] != config.video_steps:
        raise ValueError("EMA sampling metadata disagrees with the configured video schedule")
    ema = root / "student_ema.safetensors"
    if ema.stat().st_size != components["files"][ema.name]:
        raise ValueError(f"incomplete EMA tensors at {ema}")
    return ema
