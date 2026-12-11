"""Restartable batch sources for recipes that consume several batches per step."""
import hashlib
from pathlib import Path
import warnings

import torch


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(16 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


class PreparedBatches:
    """Immutable real input pool for engineering/restart checks, not data training."""

    def __init__(self, folder, *, rank=0, world_size=1):
        self.paths = sorted(Path(folder).glob("*.pt"))
        if len(self.paths) < world_size:
            raise ValueError("Prepared pool needs at least one sample per rank")
        self.rank, self.world_size, self.index = rank, world_size, 0
        self.identity = dict(scope="fixed_prepared_pool", cursor_replay_exact=True,
                             files={p.name: file_sha256(p) for p in self.paths})
        self.batches = [torch.load(p, map_location="cpu", weights_only=False, mmap=True)
                        for p in self.paths]

    def next(self):
        return self.batches[(self.index * self.world_size + self.rank) % len(self.paths)]

    def advance(self):
        self.index += 1

    def state_dict(self):
        return dict(mode="prepared", index=self.index)

    def load_state_dict(self, state):
        if state["mode"] != "prepared" or state["index"] < 0:
            raise ValueError("Invalid prepared cursor")
        self.index = state["index"]


class DatasetStream:
    """Use the existing DataBundle sampler; never promise exact async replay."""

    def __init__(self, bundle, identity, *, exact_checkpoint=None):
        self.bundle, self.identity = bundle, identity
        self.exact_checkpoint = exact_checkpoint
        self.epoch, self.iterator = 0, None

    def next(self):
        if self.iterator is None:
            self.iterator = iter(self.bundle.train_loader)
        try:
            return next(self.iterator)
        except StopIteration:
            self.epoch += 1
            self.bundle.set_epoch(self.epoch)
            self.iterator = iter(self.bundle.train_loader)
            return next(self.iterator)

    def advance(self):
        self.bundle.dataset.advance(1)

    def state_dict(self):
        return dict(mode="streaming", epoch=self.epoch,
                    sampler=self.bundle.dataset.dataset_state_dict())

    def load_state_dict(self, state, *, exact=False):
        if state["mode"] != "streaming":
            raise ValueError("Cannot resume a different data mode")
        self.epoch = state["epoch"]
        if not exact:
            self.bundle.dataset.load_dataset_state_dict(state["sampler"])
        self.iterator = None
        if not exact:
            warnings.warn("Async streaming restores a scheduler snapshot, not the exact next batch")
