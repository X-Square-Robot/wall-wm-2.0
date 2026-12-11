#!/usr/bin/env python3
"""Convert a legacy predecessor-runtime source DCP checkpoint for uni training.

This is an offline migration utility. It preserves the source
optimizer state and per-rank RNG/data cursors instead of silently cold-starting
them. The generated scheduler is advanced to the source optimizer step.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil

import torch
import torch.distributed.checkpoint as dcp
import yaml
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors

from wall_x.trainer.scheduler.scheduler import get_scheduler


_DTYPES = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


def link_or_copy(source: Path, target: Path) -> None:
    if target.exists():
        return
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def to_meta(value):
    if torch.is_tensor(value):
        return value.to(device="meta")
    if isinstance(value, dict):
        return {key: to_meta(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(to_meta(item) for item in value)
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source_step", type=Path)
    parser.add_argument("weights", type=Path, nargs="?")
    parser.add_argument("unified_config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("template_optimizer", type=Path)
    parser.add_argument("template_model", type=Path)
    parser.add_argument("--master-port", type=int, default=29517)
    args = parser.parse_args()

    source = args.source_step
    output = args.output
    if not (source / "COMPLETE").is_file():
        raise ValueError(f"Incomplete source checkpoint: {source}")
    if args.weights is not None and not args.weights.is_file():
        raise FileNotFoundError(args.weights)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty {output}")
    output.mkdir(parents=True, exist_ok=True)

    # DCP requires a state-dict-shaped template; an empty dict loads no data.
    # The template supplies only FQNs, shapes and optimizer layout. Values are
    # replaced by the source DCP during load.
    # DCP also needs the model layout for full resume exports. Read it from
    # the source checkpoint itself, not from the differently-canonicalized
    # final safetensors export.
    metadata = dcp.FileSystemReader(str(source / "dcp")).read_metadata()
    model_template = {
        key: torch.empty(
            tuple(entry.size), dtype=entry.properties.dtype, device="meta"
        )
        for key, entry in metadata.state_dict_metadata.items()
        if key.startswith("model.")
    }
    model_template = {
        key[len("model."):] if key.startswith("model.") else key: value
        for key, value in model_template.items()
    }
    # The sample cursor is restored from RNG metadata, not model weights.
    model_template.pop("model._tva_sample_cursor", None)
    model_template.pop("model.model._tva_sample_cursor", None)
    optimizer_template = torch.load(
        args.template_optimizer, map_location="cpu", weights_only=False
    )
    # DCP validates that every template key exists in the source checkpoint.
    # The legacy source predates scheduler bookkeeping fields such as
    # initial_lr/group_name; keep only its actual AdamW group fields.
    source_group_keys = {"params", "lr", "betas", "eps", "weight_decay", "fused"}
    for group in optimizer_template["param_groups"]:
        for key in list(group):
            if key not in source_group_keys:
                del group[key]
    # The source optimizer contains the parameter-to-chunk mapping. Keep the
    # model empty and move the optimizer template to meta to avoid holding a
    # second full copy of optimizer/model state during DCP load.
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{args.master_port}",
        rank=0,
        world_size=1,
    )
    try:
        state = {"model": model_template, "optimizer": to_meta(optimizer_template)}
        dcp.load(state, checkpoint_id=str(source / "dcp"))
    finally:
        torch.distributed.destroy_process_group()
    optimizer_state = state["optimizer"]
    if not isinstance(optimizer_state, dict) or "param_groups" not in optimizer_state:
        raise ValueError("Source DCP does not contain a valid optimizer state")
    torch.save(optimizer_state, output / "optimizer.pt")
    save_safetensors(state["model"], str(output / "model.safetensors"))

    with args.unified_config.open() as handle:
        config = yaml.safe_load(handle)
    scheduler_config = config["hyperparams"]["scheduler"]
    optimizer_config = config["hyperparams"]["optimizer"]
    optimizer = torch.optim.SGD(
        [torch.nn.Parameter(torch.zeros(1))],
        lr=float(optimizer_config["learning_rate"]),
    )
    scheduler = get_scheduler(
        optimizer,
        lr_scheduler_type=scheduler_config["scheduler_type"],
        num_warmup_steps=int(scheduler_config["num_warmup_steps"]),
        num_training_steps=int(scheduler_config["num_training_steps"]),
        peak_lr=float(optimizer_config["learning_rate"]),
        end_lr=float(scheduler_config["min_lr"]),
    )
    rank_files = sorted(source.glob("rank-*.pt"))
    if not rank_files:
        raise ValueError("Source checkpoint has no per-rank RNG files")
    first_rng = torch.load(rank_files[0], map_location="cpu", weights_only=False)
    step = int(first_rng["step"])
    for _ in range(step):
        scheduler.step()
    torch.save(scheduler.state_dict(), output / "scheduler.pt")

    world_size = len(rank_files)
    data_cursor = int(first_rng["data_cursor"])
    if data_cursor % world_size:
        raise ValueError("Source global data cursor is not divisible by world size")
    for rank, rank_file in enumerate(rank_files):
        target = output / f"rng_state_rank_{rank}.pt"
        link_or_copy(rank_file, target)
        dataset_state = {
            "format_version": 1,
            "backend": "uni_npz",
            "world_size": world_size,
            "train_sampler": {
                "epoch": 0,
                "seed": int(config["hyperparams"]["seed"]),
                "consumed": data_cursor // world_size,
            },
        }
        torch.save(dataset_state, output / f"dataset_state_rank_{rank}.pt")
    link_or_copy(rank_files[0], output / "rng_state.pt")

    torch.save({"world_size": world_size}, output / "world_size.pth")
    torch.save(
        {
            "global_step": step,
            "progress_version": 2,
            "completed_optimizer_steps": step,
            "next_global_step": step,
            "epoch_complete": False,
        },
        output / "global_step.pth",
    )
    torch.save({"current_epoch": 0}, output / "current_epoch.pth")
    torch.save(
        {
            "seed": int(config["hyperparams"]["seed"]),
            "seed_across_ranks": config["hyperparams"].get(
                "seed_across_ranks", "different"
            ),
        },
        output / "seed.pth",
    )
    shutil.copy2(args.unified_config, output / "config.yml")
    torch.save(
        {
            "source_checkpoint": str(source),
            "source_weights": str(args.weights),
            "step": step,
            "world_size": world_size,
            "data_cursor": data_cursor,
            "task_cursor": int(first_rng["task_cursor"]),
        },
        output / "native_source_resume_metadata.pt",
    )
    print(
        f"Converted {source} -> {output}: step={step}, "
        f"world_size={world_size}, data_cursor={data_cursor}"
    )


if __name__ == "__main__":
    main()
