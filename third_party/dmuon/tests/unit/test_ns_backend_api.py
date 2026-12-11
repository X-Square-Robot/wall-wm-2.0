"""Tests for the public ``get_ns_backend`` / ``get_backend_status`` APIs.

Exercises the public Newton-Schulz backend inspection API.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(
    0,
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
)

import pytest
import torch

import dmuon


def _capability_version() -> int:
    if not torch.cuda.is_available():
        return 0
    major, minor = torch.cuda.get_device_capability()
    return major * 10 + minor


def test_get_ns_backend_returns_expected_prefix():
    """The one-liner must embed the active kernel and capability version."""
    s = dmuon.get_ns_backend()
    assert s.startswith("Gram NS · kernel=")
    assert "capability" in s


@pytest.mark.skipif(
    _capability_version() >= 90,
    reason="Below capability 90; newer devices legitimately select quack",
)
def test_get_ns_backend_on_capability_8_is_cute_or_cublas():
    """Compute capability 8.x selects cute when available, else cublas."""
    s = dmuon.get_ns_backend()
    assert "kernel=cute" in s or "kernel=cublas" in s
    assert "kernel=quack" not in s


@pytest.mark.skipif(
    _capability_version() < 90,
    reason="Capability 90+ only; older devices select cute / cublas",
)
def test_get_ns_backend_on_capability_90_plus_is_quack_or_cublas():
    """Capability 90+ selects quack when usable, otherwise cublas.
    The capability-8.x CuteDSL kernel is gated by compute capability."""
    s = dmuon.get_ns_backend()
    assert "kernel=quack" in s or "kernel=cublas" in s
    assert "kernel=cute" not in s


def test_get_backend_status_shape():
    st = dmuon.get_backend_status()
    required = {
        "capability_version",
        "auto_choice",
        "quack_available",
        "cute_available",
        "cublas_always_available",
    }
    assert required <= set(st.keys())
    assert isinstance(st["capability_version"], int)
    assert isinstance(st["quack_available"], bool)
    assert isinstance(st["cute_available"], bool)
    assert st["cublas_always_available"] is True


def test_get_backend_status_auto_choice_is_concrete():
    """``auto_choice`` must be a concrete backend (never 'auto' itself)
    so callers can treat it as ground truth for what kernel will run."""
    st = dmuon.get_backend_status()
    assert st["auto_choice"] in {"quack", "cute", "cublas"}
