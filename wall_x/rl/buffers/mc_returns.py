"""Monte-Carlo return computation on transition-level arrays.

The MC return is a per-episode property: it depends only on (rewards, dones)
within one episode and a per-frame discount gamma + stride between consecutive
transitions. It should be computed BEFORE pushing transitions into the buffer,
on the already-built transition sequence (output of ``build_transitions``);
the buffer itself is episode-unaware (multi-thread / out-of-order push safe).

The math here is byte-equivalent to an in-buffer
``precompute_mc_returns`` — only the call site moves:

  - **OLD (in-buffer)**: ``buf.precompute_mc_returns(gamma, stride)``
    scans the buffer's internal ``done`` array post-push. Breaks under
    multi-thread / interleaved push because slot-contiguous "episode" assumption
    no longer holds.
  - **NEW**: caller invokes ``compute_mc_returns_from_transitions(rewards,
    dones, gamma, stride)`` on the transition arrays it just built for ONE
    episode (or a batched run of episodes), then passes the result as an
    ordinary ``mc_return`` field in ``push_batch``. Buffer stores it like any
    other field.
"""

from __future__ import annotations

import numpy as np


def compute_mc_returns_from_transitions(
    rewards: np.ndarray,
    dones: np.ndarray,
    gamma: float,
    stride: int = 1,
) -> np.ndarray:
    """Compute Monte-Carlo returns for a transition sequence.

    Operates on TRANSITION-level arrays (output of ``build_transitions``), not
    raw frames. The input arrays may contain multiple episodes back-to-back,
    each terminated by ``dones[ep_end] > 0.5``.

    For sparse terminal reward (success vs failure):
        ``rewards[ep_end] > 0`` (success): ``mc[t] = gamma ^ ((ep_end - t) * stride)``
            for ``t in [ep_start, ep_end]``
        ``rewards[ep_end] <= 0`` (failure or no terminal reward): ``mc[t] = 0``
            for ``t in [ep_start, ep_end]``

    The ``stride`` factor converts buffer-step distance to real-frame distance
    when transitions are subsampled from a higher-frame-rate raw episode
    (typical RLT setup: raw frames at 30Hz, transitions every ``stride=2`` raw
    frames). With ``stride=1`` the buffer step is the discount step.

    Args:
        rewards: 1-D (T,) per-transition reward (only ``rewards[ep_end]`` is
            consulted for the sparse-terminal MC formula).
        dones:   1-D (T,) per-transition done flag (1 = transition is the last
            of its episode). Both bool and float arrays are accepted.
        gamma:   per-frame discount factor in (0, 1].
        stride:  raw-frame distance between consecutive transitions (≥ 1).

    Returns:
        1-D (T,) ``np.float32`` MC return per transition.

    Trailing-no-done case: any transitions after the last ``done=1`` belong to
    an incomplete trailing episode and are left at 0.0 (no terminal reward
    observed → cannot compute MC return). Caller is responsible for not
    sampling those transitions for MC-target loss if that matters.
    """
    rewards_arr = np.asarray(rewards, dtype=np.float32)
    dones_arr = np.asarray(dones, dtype=np.float32)

    if rewards_arr.ndim != 1:
        raise ValueError(f"rewards must be 1-D, got shape {rewards_arr.shape}")
    if rewards_arr.shape != dones_arr.shape:
        raise ValueError(
            f"rewards.shape {rewards_arr.shape} != dones.shape {dones_arr.shape}"
        )
    if not (0.0 < gamma <= 1.0):
        raise ValueError(f"gamma must be in (0, 1], got {gamma}")
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")

    T = rewards_arr.shape[0]
    mc = np.zeros(T, dtype=np.float32)
    if T == 0:
        return mc

    ep_ends = np.where(dones_arr > 0.5)[0]
    ep_start = 0
    for ep_end in ep_ends:
        if rewards_arr[ep_end] > 0:
            ep_idx = np.arange(ep_start, ep_end + 1, dtype=np.int64)
            real_frames_to_end = (ep_end - ep_idx) * stride
            mc[ep_idx] = (gamma**real_frames_to_end).astype(np.float32)
        # Failure: leave zeros.
        ep_start = int(ep_end) + 1
    # Trailing incomplete episode (no done after ep_start): keep 0.0.
    return mc
