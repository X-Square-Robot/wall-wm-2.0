"""Infinite (continuous-streaming) variant of StreamingPretrainSampler.

PROTOTYPE.

Motivation
----------
Packed + SP training needs the loader to never hit an epoch-boundary flush:
- the tail of one logical epoch must flow into the head of the next so every
  packed batch is full and NO sample is dropped;
- with no boundary flush there is no drain-race and no per-producer batch-count
  divergence -> the SP4/DP2 NCCL desync at the boundary disappears;
- the trainer just counts steps; "epoch" becomes bookkeeping.

Why subclass StreamingPretrainSampler
-------------------------------------
It is STATELESS: position -> frame id via `permute_index`. So going infinite
is just "let the position run unbounded", folding `epoch = pos // rank_samples`
into the per-epoch seeds. Resume collapses to a SINGLE global counter
(`global_consumed`); no per-epoch carry, no index-list rematerialization.

Prototype scope
---------------
Simple mapping only: ``locality_block_size == 1`` and ``shuffle_buffer_size ==
0`` (the block/buffered variants of the parent are added in the full rollout).
``rank_samples`` is epoch-constant (targets come from `_compute_targets()`,
which does not read `self.epoch`; only the per-task shuffle seed depends on
epoch), which is what makes the global counter exact — asserted in the test.
"""

from __future__ import annotations

from typing import Iterator

from x2robot_dataset_v2.samplers.frame_sampler import (
    StreamingPretrainSampler,
    register_sampler,
    combine_seed,
    permute_index,
)


@register_sampler("pretrain_streaming_infinite")
class InfinitePretrainSampler(StreamingPretrainSampler):
    """Never-ending stream: reshuffles at each logical-epoch boundary and keeps
    yielding. State is a single ``global_consumed`` counter.

    ``self._consumed`` (inherited) is REPURPOSED as the global counter so the
    existing ``advance(n)`` / ``consumed`` plumbing keeps working unchanged; we
    just never reset it on epoch crossings (epoch is derived, not stored).

    ⚠️ CP/SP-PACKED USE ONLY. This sampler yields an UNBOUNDED stream and never
    raises StopIteration, so it MUST be paired with the streaming context-
    parallel packed dataloader (which chunks the stream into fixed-length
    per-epoch views). Feeding it to a plain torch DataLoader / the non-packed
    DP path — which relies on StopIteration to end an epoch — would run
    forever. The loader-build factory cross-validates the pairing (see
    ``requires_cp_packed_loader``); do not consume this sampler directly."""

    # Marker for build-time cross-validation (see build.py loader factory):
    # this sampler is ONLY valid with the streaming CP-packed dataloader +
    # sequence/context parallelism enabled (SP degree > 1).
    requires_cp_packed_loader: bool = True

    # ------- state: single global counter (no per-epoch reset) -------
    def set_epoch(self, epoch: int) -> None:
        # No-op: streaming manages its own reshuffle cadence internally.
        # (Trainer still calls this once per bookkeeping-epoch; must not
        # perturb the continuous stream.)
        return

    def advance(self, n: int) -> None:
        if n < 0:
            raise ValueError(f"advance(n) requires n >= 0, got {n}")
        self._consumed += int(n)  # global, never wraps

    def __len__(self) -> int:
        # Streaming has no finite length; callers use steps_per_epoch instead.
        return 2**62

    def state_dict(self) -> dict:
        return {"seed": self._seed, "global_consumed": self._consumed}

    def load_state_dict(self, state: dict) -> None:
        self._seed = int(state["seed"])
        # accept both the new key and a legacy {epoch,consumed} for safety
        if "global_consumed" in state:
            self._consumed = int(state["global_consumed"])
        else:
            rs = self._rank_samples()
            self._consumed = int(state.get("epoch", 0)) * rs + int(
                state.get("consumed", 0)
            )
        self.epoch = 0
        self._epoch_plan_cache = None

    # ------- plan for an arbitrary epoch, without mutating persistent state -------
    def _epoch_plan(self, epoch: int):
        saved_epoch, saved_cache = self.epoch, self._epoch_plan_cache
        try:
            self.epoch = int(epoch)
            self._epoch_plan_cache = None
            return self._get_epoch_plan()
        finally:
            self.epoch, self._epoch_plan_cache = saved_epoch, saved_cache

    def _rank_samples(self) -> int:
        # epoch-constant; compute from epoch 0
        return self._epoch_plan(0)[3]

    @property
    def frames_per_data_pass(self) -> int:
        """Per-rank sample count for ONE full pass over the data (one data
        epoch). The streaming loader derives steps_per_epoch from this so the
        trainer-epoch length auto-aligns to a data pass — no manual setting.
        Equals the finite sampler's per-epoch len (== non-packed epoch size)."""
        return self._rank_samples()

    # ------- the infinite stream -------
    def __iter__(self) -> Iterator[int]:
        if self._locality_block_size != 1 or self._shuffle_buffer_size != 0:
            raise NotImplementedError(
                "InfinitePretrainSampler prototype supports only "
                "locality_block_size=1 and shuffle_buffer_size=0"
            )
        rank_samples = self._rank_samples()
        if rank_samples <= 0:
            return
        world_size, rank = self._world_size, self._rank

        g = int(self._consumed)  # resume from the global counter
        cur_epoch = -1
        plans = prefix_ends = None
        total_target = 0
        local_seed = global_seed = 0
        while True:
            epoch = g // rank_samples
            local_pos = g % rank_samples
            if epoch != cur_epoch:
                plans, prefix_ends, total_target, _ = self._epoch_plan(epoch)
                local_seed = combine_seed(
                    self._seed, epoch, "rank", rank, world_size
                )
                global_seed = combine_seed(self._seed, epoch, "global")
                cur_epoch = epoch
            if total_target <= 0:
                return
            ordered_pos = (
                permute_index(local_pos, rank_samples, local_seed)
                if rank_samples > 1
                else 0
            )
            global_pos = rank + ordered_pos * world_size
            padded = global_pos % total_target
            shuffled_slot = permute_index(padded, total_target, global_seed)
            yield self._resolve_global_slot(shuffled_slot, plans, prefix_ends)
            g += 1
