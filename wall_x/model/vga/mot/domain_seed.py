"""Reproducible per-domain noise seeding for MoT's multiple noise streams."""

from __future__ import annotations

import hashlib


def derive_domain_seed(master_seed: int, domain: str) -> int:
    """A reproducible seed for one named noise domain of a run.

    Towers seeded from a run's single ``seed`` draw the SAME noise, which
    matters because the action expert reads K/V derived from the video
    tower's noise; a per-domain label keeps them independent while a seeded
    run stays reproducible. ``hashlib`` rather than ``hash()``: the latter is
    salted per process, so it would give a different stream every run.
    """
    digest = hashlib.blake2b(
        f"{int(master_seed)}:{domain}".encode("utf-8"), digest_size=8
    ).digest()
    return int.from_bytes(digest, "big") % (2**63 - 1)


#: Domain labels for the synchronous arm's two noise streams: both towers
#: derive from the run's master seed, so neither IS the master stream.
VIDEO_NOISE_DOMAIN = "video_window"
ACTION_NOISE_DOMAIN = "action_chunk"
#: Third labelled stream: the ONE noise draw a replan's executed-prefix
#: inpainting reuses at every denoising step. Its own domain for the same
#: reason the other two have one -- sharing the window stream would make the
#: prefix's noise BE the leading values of the window's own noise.
VIDEO_PREFIX_NOISE_DOMAIN = "video_prefix"
#: Fourth labelled stream: the event-caption text tower's initial source
#: draw and its per-step categorical/keep-mask sampling. Its own domain for
#: the same reason the other three have one.
TEXT_NOISE_DOMAIN = "text_canvas"


__all__ = [
    "derive_domain_seed",
    "VIDEO_NOISE_DOMAIN",
    "ACTION_NOISE_DOMAIN",
    "VIDEO_PREFIX_NOISE_DOMAIN",
    "TEXT_NOISE_DOMAIN",
]
