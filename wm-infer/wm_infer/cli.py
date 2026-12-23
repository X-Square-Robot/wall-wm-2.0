"""Console entry points. Model implementations load after recipe validation."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from .api import create_pipeline
from .config import OPTIMIZATION_FIELDS, PATH_FIELDS, read_config, relative_paths


def _vga_35b(argv):
    """Whether ``--config`` names a VGA-35B recipe, which adds ``--frames`` and ``--action-seed``."""
    pre = argparse.ArgumentParser(add_help=False, exit_on_error=False)
    pre.add_argument("--config")
    try:
        return read_config(pre.parse_known_args(argv)[0].config).model_type == "vga_35b"
    except (argparse.ArgumentError, OSError, TypeError, ValueError, yaml.YAMLError):  # the full parse reports errors
        return False


def _recipe_args(parser, vga_35b):
    parser.add_argument("--config", required=True, help="a built-in name (e.g. uni, vap/ar, vga) or a YAML path")
    for name in ("weights", "asset-dir", "model-config", "device", "mode", "engine", "qwen-dir",
                 "stats-file", "normalizer-key", "ema-dir", "kv-source", "dataset-type"):
        parser.add_argument("--" + name, default=argparse.SUPPRESS)
    for name in ("steps", "seed", "execution-steps", "chunks-per-plan") + (("frames", "action-seed") if vga_35b else ()):
        parser.add_argument("--" + name, type=int, default=argparse.SUPPRESS)
    parser.add_argument("--kv-reads", nargs=6, type=int, default=argparse.SUPPRESS)
    parser.add_argument("--cpu-offload", action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS,
                        help="keep the VGA text encoder and saved video plan in CPU memory")
    parser.add_argument("--ordered-kernels", action=argparse.BooleanOptionalAction,
                        default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    parser.add_argument("--tiled", type=int, choices=(0, 1), default=argparse.SUPPRESS)


def read_arrays(path):
    import numpy as np
    with np.load(path, allow_pickle=False) as archive:
        return {key: (value.item() if value.ndim == 0 else value)
                for key, value in archive.items()}


def _write_actions(directory, result):
    import numpy as np
    directory.mkdir()
    for name in ("action", "normalized_action", "local_action"):
        np.save(directory / (name + ".npy"), result[name], allow_pickle=False)
    if "video" in result:
        np.save(directory / "video.npy", result["video"], allow_pickle=False)
    if "replanned" in result:
        (directory / "run.json").write_text(json.dumps({"replanned": result["replanned"]}) + "\n")


def _infer(pipe, recipe, args):
    destination = args.output
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        out = Path(scratch) / "output"
        if recipe.model_type == "uni":
            request = {k: v for k, v in vars(args).items() if k in
                       ("instruction", "image", "condition_action", "condition_video", "history") and v is not None}
            if args.inputs:
                if len(args.inputs) != 1 or args.image is not None or args.history is not None:
                    raise ValueError("Uni accepts one --input or separate --image and --history-npz files")
                import numpy as np
                path = args.inputs[0]
                with np.load(path, allow_pickle=False) as observation:
                    request["image"] = observation["image"]
                    if any(key.startswith("history_") for key in observation.files):
                        request["history"] = path
            result = pipe.predict(request)
            pipe.write_result(out, request, result)
        else:
            if not args.inputs:
                raise ValueError("use --input for the aligned observation NPZ")
            session = pipe.new_session()
            many = len(args.inputs) > 1
            if many:
                out.mkdir()
            for index, path in enumerate(args.inputs):
                request = read_arrays(path)
                # Each VGA-35B input is a separate event, so only the other models check the window order.
                if recipe.model_type != "vga_35b":
                    expected = 0 if recipe.mode == "single_frame" else index
                    window = request.setdefault("window_index", expected)
                    if type(window) is not int or window != expected:
                        raise ValueError(f"{path}: expected window_index={expected}, received {window!r}")
                request["instruction"] = args.instruction
                result = pipe.predict(request, session=session)
                _write_actions(out / f"window-{index:04d}" if many else out, result)
        out.rename(destination)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="wm-infer")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("config").add_subparsers(dest="operation", required=True).add_parser("validate")
    validate.add_argument("--dump-effective", action="store_true")
    run = commands.add_parser("run", aliases=["infer"])
    run.add_argument("--input", dest="inputs", action="append", type=Path, help="aligned observation NPZ, in window order")
    run.add_argument("--image")
    run.add_argument("--condition-action")
    run.add_argument("--condition-video")
    run.add_argument("--history-npz", dest="history")
    run.add_argument("--instruction", required=True)
    run.add_argument("--output", required=True, type=Path)
    vga_35b = _vga_35b(argv)
    for cmd in (run, validate):
        _recipe_args(cmd, vga_35b)
    args = parser.parse_args(argv)
    controls = {"command", "config", "operation", "dump_effective", "image", "condition_action", "condition_video",
                "inputs", "instruction", "output", "history"}
    overrides = {k: v for k, v in vars(args).items() if k not in controls}
    if "tiled" in overrides:
        overrides["tiled"] = bool(overrides["tiled"])
    try:
        recipe = read_config(args.config, **overrides)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.command == "config":
        if args.dump_effective:
            values = asdict(recipe)
            optimizations = {}
            for name in OPTIMIZATION_FIELDS.get(recipe.model_type, ()):
                value = values.pop(name)
                if value is not None:
                    optimizations[name] = value
            if optimizations:
                values["model"] = {"optimizations": optimizations}
            print(json.dumps(relative_paths(values, keys=PATH_FIELDS), ensure_ascii=False, indent=2))
        return
    if args.output.exists():
        raise FileExistsError(args.output)
    with create_pipeline(recipe) as pipeline:
        _infer(pipeline, recipe, args)


if __name__ == "__main__":
    main()
