"""VGA-35B dataset over event manifests.

Each manifest line is one event: ``uid``, ``group``, ``topic``, ``episode_type``, ``cameras``
(``[{raw, view, video}]``), ``kept_frames`` (ascending kept frames of ``event_bounds``),
``event_bounds`` ([start, end)), ``skip`` (the clip takes every ``skip``-th kept frame),
``av_sync_lag``, ``text_pool`` (cleaned captions, original first), ``original_in_pool`` and
``text_tokens`` (the text part of the event's packing cost).
Stage B rows add ``embodiment``, ``actions`` (npz with ``master_{left,right}_{pos,euler,gripper}``
and ``follow_{left,right}_{pos,euler}``, NaN for invalid elements) and ``gripper_range``
(``{left: [closed, open], right: [...]}``).

A training step consumes one pack per rank.  Pack ``p`` is drawn from a generator seeded by
(seed, p), so a checkpoint only needs the number of consumed steps.  Rank ``r`` takes packs
``step * world_size + r`` of each step.
"""

import json
import random
from collections import deque
from concurrent.futures import ThreadPoolExecutor

from wall_x.data.backends.vga_35b.events import (
    FrameDecoder,
    draw_text,
    event_tokens,
    load_action_stats,
    materialize,
    sample_clip,
)


def _read_manifest(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class VGA35BEventDataset:
    def __init__(self, cfg, *, rank, world_size, dataset_state=None):
        data = cfg.data
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.seed = cfg.hyperparams.seed
        self.sources = [_read_manifest(spec["manifest"]) for spec in data.sources]
        self.weights = [float(spec.get("weight", 1.0)) for spec in data.sources]
        self.min_frames = int(data.min_frames)
        self.max_frames = int(data.max_frames)
        self.max_tokens = int(data.max_tokens_per_pack)
        self.max_events = int(data.max_events_per_pack)
        self.layouts = data.layouts
        self.video_root = data.video_root
        self.decoder = FrameDecoder(backend=data.decoder_backend)
        self.stats = load_action_stats(data.slot_stats) if cfg.model.stage == "action_expert" else None
        self.consumed = 0
        if dataset_state is not None:
            if int(dataset_state["world_size"]) != self.world_size:
                raise ValueError("vga_35b_events dataset resume requires the same world size")
            self.consumed = int(dataset_state["train_sampler"]["consumed"])
        self._train_dataloader = None

    def get_train_dataloader(self):
        return self._train_dataloader

    def get_val_dataloader(self):
        return None

    def set_epoch(self, epoch):
        # The stream is indexed by consumed steps, not by epochs.
        del epoch

    def advance(self, n):
        self.consumed += int(n)

    def dataset_state_dict(self):
        return {
            "format_version": 1,
            "backend": "vga_35b_events",
            "world_size": self.world_size,
            "train_sampler": {"seed": self.seed, "consumed": self.consumed},
        }

    def plan(self, pack_index):
        """Events of one pack within the token budget: sampled rows, clips and caption draws (no decoding)."""
        rng = random.Random(f"{self.seed}|{pack_index}")
        plans, tokens = [], 0
        while len(plans) < self.max_events:
            rows = rng.choices(self.sources, self.weights)[0]
            row = rows[rng.randrange(len(rows))]
            indices, n_real, cropped, blank_p = sample_clip(
                row["event_bounds"],
                row["kept_frames"],
                rng,
                skip=row["skip"],
                min_frames=self.min_frames,
                max_frames=self.max_frames,
                lag=row["av_sync_lag"],
            )
            cost = event_tokens(len(indices), int(row["text_tokens"]))
            if plans and tokens + cost > self.max_tokens:
                break
            text, pick = draw_text(row["text_pool"], row["original_in_pool"], rng, cropped, blank_p)
            tokens += cost
            plan = {
                "indices": indices,
                "n_real": n_real,
                "text": text,
                "pick": pick,
                "tagged_idx": pack_index * self.max_events + len(plans),
            }
            plans.append((row, plan))
        return plans

    def collate(self, plans):
        events = [
            materialize(
                plan,
                row,
                decoder=self.decoder,
                video_root=self.video_root,
                layouts=self.layouts,
                stats=self.stats,
            )
            for row, plan in plans
        ]
        # One pack is one step of the dataset cursor.
        return {"events": events, "_batch_sample_count": 1}


class VGA35BEventLoader:
    """Thread-prefetched pack loader.  Pack plans are drawn in the calling thread, decoding and
    tiling run in the worker threads, and batches are yielded in pack order."""

    def __init__(self, dataset, total_steps, workers, prefetch_factor):
        self.dataset = dataset
        self.total_steps = int(total_steps)
        self.workers = int(workers)
        self.prefetch_factor = int(prefetch_factor)

    def __len__(self):
        return max(0, self.total_steps - self.dataset.consumed)

    def __iter__(self):
        ds = self.dataset
        start = ds.consumed
        keys = ((start + i) * ds.world_size + ds.rank for i in range(len(self)))
        if self.workers <= 0:
            for key in keys:
                yield ds.collate(ds.plan(key))
            return
        depth = self.workers * self.prefetch_factor
        pending = deque()
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for key in keys:
                pending.append(pool.submit(ds.collate, ds.plan(key)))
                if len(pending) >= depth:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()


def build(cfg, *, rank, world_size, dataset_state=None):
    """Return (dataset, train loader, steps per rank) for ``model_type: vga_35b`` with
    ``data.dataset_type: vga_35b_events``."""
    if cfg.model_type != "vga_35b" or cfg.data.dataset_type != "vga_35b_events":
        raise ValueError("vga_35b_events requires model_type vga_35b and data.dataset_type vga_35b_events")
    dataset = VGA35BEventDataset(cfg, rank=rank, world_size=world_size, dataset_state=dataset_state)
    total_steps = cfg.hyperparams.scheduler.num_training_steps * cfg.hyperparams.gradient_accumulation_steps
    loader = VGA35BEventLoader(
        dataset, total_steps, cfg.data.num_workers, cfg.data.prefetch_factor
    )
    dataset._train_dataloader = loader
    return dataset, loader, len(loader)
