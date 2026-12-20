"""Deterministic synthetic VGA batches for clean-container VAP performance runs.

This backend is not a substitute for real x2robot data.  It exists to exercise
the complete Wan2.2 + VAP + FSDP/DMuon training path when only the
``x2robot_dataset_v2`` source checkout is available.  The generated batch has
the exact tensors consumed by :class:`VAPBaseAdapter`; consequently loader,
adapter, VAE, core, loss, optimizer and collectives are all included in the
benchmark, while random video decoding is intentionally excluded.
"""

from __future__ import annotations

import multiprocessing as mp
from pathlib import Path
from typing import Any, Optional

import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler, default_collate

from wall_x.data._bundle import DataBundle
from wall_x.data._protocol import BuildContext


class SyntheticVAPDataset(Dataset):
    """Generate strict-shape VGA samples without silent padding or truncation."""

    def __init__(
        self,
        *,
        action_dim: int,
        state_dim: int,
        video_frames: int,
        action_steps: int,
        height: int,
        width: int,
        seed: int,
        instruction: str = "pick up the object and place it in the box",
    ) -> None:
        self.action_dim = int(action_dim)
        self.state_dim = int(state_dim)
        self.video_frames = int(video_frames)
        self.action_steps = int(action_steps)
        self.height = int(height)
        self.width = int(width)
        self.seed = int(seed)
        self.instruction = str(instruction)
        if any(
            value <= 0
            for value in (
                self.action_dim,
                self.state_dim,
                self.video_frames,
                self.action_steps,
                self.height,
                self.width,
            )
        ):
            raise ValueError("synthetic VAP dimensions must be positive")

    def __len__(self) -> int:
        # This value is replaced by the backend with the distributed total.
        return 0

    def __getitem__(self, index: int) -> dict[str, Any]:
        if not 0 <= int(index) < self._length:
            raise IndexError(index)
        idx = int(index)
        def frames(count: int) -> torch.Tensor:
            # A deterministic spatial/temporal ramp is cheaper than Gaussian
            # pixels and still gives the VAE a non-constant input.
            y = torch.arange(self.height, dtype=torch.float32)
            x = torch.arange(self.width, dtype=torch.float32)
            base = ((y[:, None] + x[None, :]) * (idx + 1)) % 255.0
            time = torch.arange(count, dtype=torch.float32)[:, None, None]
            values = (base[None] + time * 3.0) % 255.0
            return values.to(dtype=torch.uint8).repeat(3, 1, 1, 1).permute(
                1, 2, 3, 0
            ).contiguous()

        time = torch.arange(self.action_steps, dtype=torch.float32)
        action_dim = torch.arange(self.action_dim, dtype=torch.float32)
        state_dim = torch.arange(self.state_dim, dtype=torch.float32)
        action = 0.35 * torch.sin(
            (time[:, None] + action_dim[None, :] + idx)
            / (4.0 + (action_dim[None, :] % 7.0))
        )
        state = 0.2 * torch.sin((state_dim + idx) / 5.0)
        obs = frames(1)
        next_obs = frames(self.video_frames)

        return {
            "obs": {
                "view1": obs,
                "view2": obs.flip(dims=(1, 2)).contiguous(),
                "view3": obs.flip(dims=(1,)).contiguous(),
                "agent_pos": state.unsqueeze(0).repeat(1, 1),
            },
            "next_obs": {
                "view1": next_obs,
                "view2": next_obs.flip(dims=(1, 2)).contiguous(),
                "view3": next_obs.flip(dims=(1,)).contiguous(),
            },
            "action": action.contiguous(),
            "dof_mask": torch.ones(
                self.action_steps, self.action_dim, dtype=torch.float32
            ),
            "action_valid_mask": torch.ones(
                self.action_steps, dtype=torch.float32
            ),
            "instruction": self.instruction,
            "caption": "synthetic x2robot_dataset_v2 VAP benchmark",
            "dataset_name": "x2_synthetic",
            "camera_names": ["face_view", "left_wrist_view", "right_wrist_view"],
        }


class _BenchmarkDataset:
    def __init__(self, dataset, sampler, loader_factory):
        self.dataset = dataset
        self.sampler = sampler
        self.loader_factory = loader_factory
        self.global_train_iters = mp.Value("i", len(loader_factory()))

    def __len__(self) -> int:
        return len(self.sampler)

    def get_train_dataloader(self):
        return self.loader_factory()

    def get_val_dataloader(self):
        return None

    def set_epoch(self, epoch: int) -> None:
        self.sampler.set_epoch(epoch)

    def dataset_state_dict(self):
        return {}

    def load_dataset_state_dict(self, state):
        if state:
            raise ValueError("the synthetic benchmark backend has no resume state")


class _LengthSyntheticVAPDataset(SyntheticVAPDataset):
    def __init__(self, *args, length: int, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._length = int(length)

    def __len__(self) -> int:
        return self._length


def _collate_synthetic_vap(samples):
    """Collate tensors while preserving string/list metadata as Python lists."""

    first = samples[0]
    result = {}
    for key, value in first.items():
        if key in {"obs", "next_obs"}:
            result[key] = {
                view: default_collate([sample[key][view] for sample in samples])
                for view in value
            }
        elif key in {"camera_names", "instruction", "caption", "dataset_name"}:
            result[key] = [sample[key] for sample in samples]
        else:
            result[key] = default_collate([sample[key] for sample in samples])
    return result


def build(cfg, ctx: BuildContext) -> DataBundle:
    """Build a distributed synthetic loader using the copied v2 source package."""

    import x2robot_dataset_v2

    expected_root = getattr(cfg.data, "dataset_source_root", None)
    resolved_root = Path(x2robot_dataset_v2.__file__).resolve().parents[1]
    if expected_root and Path(expected_root).resolve() != resolved_root:
        raise ValueError(
            "x2robot_v2_synthetic requires the copied dataset source tree: "
            f"{Path(expected_root).resolve()} != {resolved_root}"
        )

    model_cfg = ctx.model_config
    task_cfg = cfg.task
    action_dim = sum(int(v) for v in task_cfg.dof_config.values())
    state_dim = sum(int(v) for v in task_cfg.agent_pos_config.values())
    chunks = int(model_cfg.num_interleave_chunks)
    video_frames = chunks * int(model_cfg.video_frames_per_chunk)
    action_steps = chunks * int(model_cfg.action_steps_per_chunk)
    expected_video = video_frames
    expected_action = chunks * int(model_cfg.action_steps_per_chunk)
    if int(task_cfg.action_horizon) != expected_action:
        raise ValueError(
            f"task.action_horizon={task_cfg.action_horizon} != {expected_action}"
        )
    if int(cfg.data.image_horizon) != expected_video:
        raise ValueError(
            f"data.image_horizon={cfg.data.image_horizon} != {expected_video}"
        )
    if video_frames != expected_video:
        raise ValueError("model/data synthetic video horizons disagree")

    rank = int(ctx.rank)
    world_size = int(ctx.world_size)
    samples_per_gpu = int(cfg.data.samples_per_gpu)
    batch_size = int(cfg.hyperparams.batch_size_per_gpu)
    if samples_per_gpu % batch_size:
        raise ValueError(
            "samples_per_gpu must be divisible by batch_size_per_gpu for stable timing"
        )
    total_samples = samples_per_gpu * world_size
    dataset = _LengthSyntheticVAPDataset(
        action_dim=action_dim,
        state_dim=state_dim,
        video_frames=video_frames,
        action_steps=action_steps,
        height=int(cfg.data.height),
        width=int(cfg.data.width),
        seed=int(cfg.data.seed),
        instruction=getattr(cfg.data, "instruction", "pick up the object and place it in the box"),
        length=total_samples,
    )
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=int(cfg.data.seed),
        drop_last=True,
    )
    num_workers = int(cfg.data.num_workers)
    persistent = bool(cfg.data.persistent_workers) and num_workers > 0

    def loader_factory():
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            collate_fn=_collate_synthetic_vap,
            num_workers=num_workers,
            pin_memory=bool(cfg.data.pin_memory),
            drop_last=True,
            persistent_workers=persistent,
            prefetch_factor=(int(cfg.data.prefetch_factor) if num_workers else None),
        )

    train_num = samples_per_gpu // batch_size
    if rank == 0:
        print(
            "[SyntheticVAP] "
            f"source={resolved_root} samples_total={total_samples} "
            f"batch_per_rank={batch_size} world_size={world_size} "
            f"train_iters={train_num} views=3 "
            f"video={video_frames} action={action_steps} "
            f"resolution={cfg.data.height}x{cfg.data.width}",
            flush=True,
        )
    bundle_dataset = _BenchmarkDataset(dataset, sampler, loader_factory)
    return DataBundle(
        dataset=bundle_dataset,
        train_loader=loader_factory(),
        val_loader=None,
        train_iters=train_num,
        val_iters=0,
        set_epoch=bundle_dataset.set_epoch,
    )


def build_vga_train_data(
    cfg,
    rank: int,
    world_size: int,
    logger=None,
    resume_state: Optional[dict] = None,
):
    """VGA adapter compatibility entry returning ``(dataset, loader, iters)``."""

    if resume_state:
        raise ValueError("x2robot_v2_synthetic does not support resume state")
    bundle = build(
        cfg,
        BuildContext(
            rank=int(rank),
            world_size=int(world_size),
            model_config=cfg.model,
        ),
    )
    return bundle.dataset, bundle.train_loader, bundle.train_iters


__all__ = ["SyntheticVAPDataset", "build", "build_vga_train_data"]
