"""Action-token RoPE on the VIDEO tower's time lattice (``mot_action_rope:
video_lattice``).

Under the default ``mot_action_rope: own`` the action tower rotates its
tokens with its own 1D table (one position per action step, chunk-AR window
offsets), while the video tower rotates its tokens with Wan's 3D table
(temporal, h, w). Cross-tower attention then multiplies a query rotated on
one lattice with keys rotated on another: the relative phase carries no
consistent time difference, and only the attention mask says which side of
"now" a token is on.

``video_lattice`` puts the action tokens on the video tower's own axis
instead:

* the head dim is split exactly as ``precompute_freqs_cis_3d`` splits it
  (``dim - 2 * (dim // 3)`` temporal, ``dim // 3`` each for h and w);
* the temporal part is rotated at position ``anchor + step / rope_unit_steps``
  -- ``anchor`` is the constant ``event_zero_rope`` position of the current
  frame (``main_video_temporal_position_ids[0]``), ``step`` the action
  step relative to it (window step 0 = the current frame; history steps are
  negative), ``rope_unit_steps`` the env steps one video RoPE unit spans
  (``model.mot_video_rope_stride``; on the uniform time axis one unit is
  one video latent, ``4 * video_stride`` steps). An action step therefore
  sits exactly where the video latent covering it sits: a chunk starting at
  step ``-32`` shares its position with the latent ending at ``-32``, and
  a chunk may span several units (chunk 32 on 16-step latents). Positions
  inside a unit are fractional (``k / rope_unit_steps``), computed from the
  same frequencies the DiT table is built from rather than looked up;
* the spatial parts are rotated at position 0 (an action token has no
  location; 0 is the video's top-left patch).

At integer positions the temporal rows equal ``dit.freqs[0][position]``
bit-for-bit in fp32, which the test suite pins.
"""

from __future__ import annotations

from typing import Tuple

import torch

DEFAULT_ROPE_THETA = 10000.0


def _inv_freq(dim: int, theta: float, device: torch.device) -> torch.Tensor:
    # identical to precompute_freqs_cis: base = arange(0, dim, 2)[: dim // 2]
    base = torch.arange(0, dim, 2, device=device)[: (dim // 2)].float()
    return 1.0 / (theta ** (base / dim))


def video_lattice_dims(head_dim: int) -> Tuple[int, int, int]:
    """``(temporal, h, w)`` rotary dims, the ``precompute_freqs_cis_3d`` split."""
    spatial = head_dim // 3
    return head_dim - 2 * spatial, spatial, spatial


def video_lattice_rope_freqs(
    head_dim: int,
    temporal_positions: torch.Tensor,
    *,
    theta: float = DEFAULT_ROPE_THETA,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(cos, sin)`` each ``[*temporal_positions.shape, head_dim // 2]``
    fp32, the layout ``rope_interleave`` consumes: temporal rows first, then
    the h and w rows at spatial position 0 (cos 1, sin 0).

    ``temporal_positions``: any shape, float or int, in video-lattice
    units; fractional values are allowed (see the module docstring)."""
    if head_dim <= 0 or head_dim % 2:
        raise ValueError(f"head_dim must be a positive even number, got {head_dim}")
    pos = torch.as_tensor(temporal_positions).to(dtype=torch.float32)
    if bool((pos < 0).any()):
        raise ValueError(
            "video-lattice action positions must be non-negative (the anchor "
            f"leaves room for the history); got min {float(pos.min()):.4f}"
        )
    t_dim, h_dim, w_dim = video_lattice_dims(head_dim)
    angles = pos[..., None] * _inv_freq(t_dim, theta, pos.device)[None]
    t_cos, t_sin = torch.cos(angles), torch.sin(angles)
    spatial = h_dim // 2 + w_dim // 2
    s_cos = torch.ones(*pos.shape, spatial, device=pos.device, dtype=torch.float32)
    s_sin = torch.zeros(*pos.shape, spatial, device=pos.device, dtype=torch.float32)
    return torch.cat((t_cos, s_cos), -1), torch.cat((t_sin, s_sin), -1)


def action_step_positions(
    steps: torch.Tensor, *, anchor: int, rope_unit_steps: int
) -> torch.Tensor:
    """Action steps (relative to the current frame, negative = history) ->
    video-lattice temporal positions ``anchor + step / rope_unit_steps``."""
    if rope_unit_steps <= 0:
        raise ValueError(f"rope_unit_steps must be positive, got {rope_unit_steps}")
    if anchor < 0:
        raise ValueError(f"anchor must be non-negative, got {anchor}")
    return float(anchor) + torch.as_tensor(steps).to(torch.float32) / float(
        rope_unit_steps
    )


__all__ = [
    "DEFAULT_ROPE_THETA",
    "action_step_positions",
    "video_lattice_dims",
    "video_lattice_rope_freqs",
]
