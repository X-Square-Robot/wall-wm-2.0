"""uni NPZ dataset with exact global task/sample offsets."""

import math
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from wall_x.model.uni.runtime.core.tva_tasks import (
    build_tva_sample_tasks,
    validate_tva_task_mix,
)
from wall_x.model.uni.runtime.data import make_batch, read_manifest


@dataclass(frozen=True)
class UniBatchSpec:
    num_history_frames: int
    history_sampling: str
    vae_latent_cache_size: int


class UniNPZDataset(Dataset):
    def __init__(self, cfg, *, rank, world_size, dataset_state=None):
        self.cfg = cfg
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.rows = read_manifest(
            cfg.data.manifest,
            instruction_table=cfg.data.instruction_table,
            instruction_sha256=cfg.data.instruction_sha256,
        )
        self.task_mix = validate_tva_task_mix(cfg.data.task_mix)
        self.epoch = 0
        self.consumed = 0
        if dataset_state is not None:
            if int(dataset_state.get("world_size", world_size)) != world_size:
                raise ValueError("uni dataset resume requires the same world size")
            sampler = dataset_state.get("train_sampler", dataset_state)
            self.consumed = int(sampler.get("consumed", 0))
            self.epoch = int(sampler.get("epoch", 0))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        index, task, sample_offset = key
        return self.rows[index], task, sample_offset

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def get_train_dataloader(self):
        return self._train_dataloader

    def get_val_dataloader(self):
        return None

    def advance(self, n):
        self.consumed += int(n)

    def dataset_state_dict(self):
        return {
            "format_version": 1,
            "backend": "uni_npz",
            "world_size": self.world_size,
            "train_sampler": {
                "epoch": self.epoch,
                "seed": self.cfg.hyperparams.seed,
                "consumed": self.consumed,
            },
        }


class UniBatchSampler(Sampler):
    """Yield contiguous per-rank shards of each global batch.

    This preserves uni's original offset semantics rather than using
    DistributedSampler's rank::world_size interleaving.
    """

    def __init__(self, dataset, batch_size):
        self.dataset = dataset
        self.batch_size = int(batch_size)

    @property
    def global_batch_size(self):
        return self.batch_size * self.dataset.world_size

    def _epoch_batches(self):
        # uni defines training length in optimizer steps, not in a
        # finite pass over the JSONL. Rows are cyclically reused exactly as in
        # the source trainer. This also gives an unambiguous remaining-step
        # count after a mid-epoch checkpoint restore.
        configured = int(
            getattr(self.dataset.cfg.hyperparams.scheduler, "num_training_steps", 0)
            or 0
        )
        if configured > 0:
            return configured * int(
                self.dataset.cfg.hyperparams.gradient_accumulation_steps
            )
        return max(1, math.ceil(len(self.dataset.rows) / self.global_batch_size))

    def __len__(self):
        completed = self.dataset.consumed // self.batch_size
        return max(0, self._epoch_batches() - completed)

    def __iter__(self):
        # ``consumed`` is rank-local committed samples. It advances only after
        # optimizer boundaries, while this local cursor may run ahead in the
        # DataLoader without corrupting checkpoint state.
        global_cursor = self.dataset.consumed * self.dataset.world_size
        remaining = len(self)
        for _ in range(remaining):
            sample_offset = global_cursor + self.dataset.rank * self.batch_size
            tasks = build_tva_sample_tasks(
                self.dataset.task_mix, self.batch_size, sample_offset
            )
            yield [
                (
                    (sample_offset + index) % len(self.dataset.rows),
                    tasks[index],
                    global_cursor + self.global_batch_size,
                )
                for index in range(self.batch_size)
            ]
            global_cursor += self.global_batch_size


class UniCollate:
    def __init__(self, data_config, model_config, spec):
        self.data_config = data_config
        self.model_config = model_config
        self.spec = spec

    def __call__(self, items):
        rows = [item[0] for item in items]
        tasks = tuple(item[1] for item in items)
        next_cursor = int(items[0][2])
        batch = make_batch(
            rows,
            tasks,
            self.spec,
            image_size=tuple(self.data_config.image_size),
            action_dim=self.model_config.action_dim,
            normalization=self.data_config.action_normalization,
            encode_prompt=False,
            pin_memory=False,
        )
        batch["_uni_tasks"] = tasks
        batch["_uni_next_cursor"] = next_cursor
        return batch


class UniDataLoader:
    """Source-compatible bounded thread prefetch around a map DataLoader.

    NPZ decoding and batch collation are CPU-only and were thread-prefetched in
    the original uni trainer. Keeping that model avoids CUDA/fork and
    CPFS/spawn failure modes while preserving batch order and cursor commits.
    """

    def __init__(self, loader, workers):
        self._loader = loader
        self._workers = int(workers)
        self.dataset = loader.dataset
        self.batch_size = loader.batch_size
        self.collate_fn = loader.collate_fn
        self.batch_sampler = loader.batch_sampler

    def __len__(self):
        return len(self._loader)

    def __iter__(self):
        if self._workers <= 0:
            yield from self._loader
            return
        # Only the training thread advances the batch sampler. Worker jobs
        # receive independent row lists, so no shared generator/DataLoader
        # iterator is ever entered concurrently.
        index_iterator = iter(self._loader.batch_sampler)
        executor = ThreadPoolExecutor(max_workers=self._workers)
        pending = deque()
        try:
            def schedule():
                keys = next(index_iterator)
                items = [self._loader.dataset[key] for key in keys]
                pending.append(executor.submit(self._loader.collate_fn, items))

            while True:
                try:
                    schedule()
                except StopIteration:
                    break
                while len(pending) >= self._workers:
                    batch = pending.popleft().result()
                    if self._loader.pin_memory:
                        batch = _pin_memory(batch)
                    yield batch
            while pending:
                batch = pending.popleft().result()
                if self._loader.pin_memory:
                    batch = _pin_memory(batch)
                yield batch
        finally:
            executor.shutdown(wait=True)


def _pin_memory(value):
    if torch.is_tensor(value):
        return value.pin_memory()
    if isinstance(value, dict):
        return {key: _pin_memory(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_pin_memory(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_pin_memory(item) for item in value)
    return value


def build_uni_dataloader(cfg, *, model, rank, world_size, dataset_state=None):
    if cfg.model_type != "uni" or cfg.data.dataset_type != "uni_npz":
        raise ValueError("uni requires data.dataset_type=uni_npz")
    dataset = UniNPZDataset(
        cfg, rank=rank, world_size=world_size, dataset_state=dataset_state
    )
    sampler = UniBatchSampler(
        dataset, cfg.hyperparams.batch_size_per_gpu
    )
    collate = UniCollate(cfg.data, cfg.model, model)
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collate,
        num_workers=0,
        pin_memory=bool(cfg.data.pin_memory),
    )
    result = UniDataLoader(loader, cfg.data.prefetch_workers)
    dataset._train_dataloader = result
    return dataset, result, len(result)
