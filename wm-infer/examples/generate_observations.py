"""Generate example observations for local Uni, VAP, VGA or VGA-35B inference."""

import argparse
from pathlib import Path

import numpy as np


INSTRUCTION = "Place the cup on the tray"


def uni_first_observation():
    from PIL import Image

    image_path = Path(__file__).resolve().parents[1] / "docs/examples/uni-current.png"
    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    current = rgb / 255.0 * 2.0 - 1.0
    return dict(image=current, history_frames=np.stack([current] * 5),
                history_valid=np.zeros(5, dtype=bool), history_temporal_ids=np.arange(0, 40, 8),
                history_episode_positions=np.arange(-160, 0, 32), history_current_episode_position=0)


def views(height, width, tick):
    y, x = np.indices((height, width), dtype=np.int32)
    return np.stack(
        [
            np.stack(
                (
                    (3 * x + y + tick + i * 29) % 256,
                    (2 * y + x // 3 + i * 33) % 256,
                    (x + i * 11 + tick) % 256,
                ),
                axis=-1,
            ).astype(np.uint8)
            for i in range(3)
        ]
    )


def state(tick):
    value = np.array(
        [0.3, 0.2, 0.1, 1, 0, 0, 0, 1, 0, 2.4, 0.3, -0.2, 0.1, 1, 0, 0, 0, 1, 0, 2.4],
        dtype=np.float32,
    )
    value[[0, 10]] += np.float32(0.002 * np.sin(tick))
    return value


def requests(family, windows, height, width, *, execution_steps=24, stride=2, start=0):
    for window in range(windows):
        tick = start + window * (32 if family == "vap" else execution_steps)
        item = {"views": views(height, width, tick), "state": state(tick), "window_index": window}
        if window and family == "vap":
            item["history_states"] = np.stack([state(t) for t in range(tick - 31, tick + 1)])
            item["history_views"] = np.stack(
                [views(height, width, t) for t in range(tick - 30, tick + 1, 2)], axis=1
            )
        if window and family == "vga":
            times = range(tick - execution_steps + stride, tick, stride)
            item["recent_views"] = np.stack([views(height, width, t) for t in times]) if times else []
        yield dict(item, instruction=INSTRUCTION)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=["uni", "vap", "vga", "vga_35b"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--height", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument(
        "--windows",
        type=int,
        help="number of observations: successive VAP or VGA windows, or independent VGA-35B events (default: 2)",
    )
    args = parser.parse_args()
    if args.family == "uni":
        if any(value is not None for value in (args.height, args.width, args.windows)):
            parser.error("Uni uses the bundled image to build one first observation")
        observations = (uni_first_observation(),)
    else:
        windows = 2 if args.windows is None else args.windows
        if windows < 1:
            parser.error("--windows must be positive")
        height = args.height if args.height is not None else (256 if args.family == "vap" else 240)
        width = args.width if args.width is not None else 320
        observations = requests(args.family, windows, height, width)
    args.directory.mkdir(parents=True, exist_ok=False)
    for i, req in enumerate(observations):
        np.savez(args.directory / f"window-{i}.npz", **req)
