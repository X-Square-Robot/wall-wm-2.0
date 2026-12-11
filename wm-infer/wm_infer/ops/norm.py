"""Wan RMSNorm with a runtime-local inference override."""
from contextlib import contextmanager
from contextvars import ContextVar

import torch

from .compiled import fuse_cuda


@fuse_cuda
def _rmsnorm_fallback(hidden_states, weight, eps=1e-6, zero_centered=False):
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + eps)
    if zero_centered:
        weight = weight + 1.0
    return (weight * hidden_states).to(input_dtype)


_runtime_norm = ContextVar("wan_rmsnorm", default=None)


def rmsnorm(hidden_states, weight, eps=1e-6, zero_centered=False):
    if hidden_states.is_cuda:
        function = _runtime_norm.get()
        if function is not None:
            return function(hidden_states, weight, eps, zero_centered=zero_centered)
        if (torch.version.cuda is not None and not torch.is_grad_enabled() and not zero_centered
                and hidden_states.dtype in (torch.bfloat16, torch.float32)
                and weight.dtype in (torch.bfloat16, torch.float32) and weight.ndim == 1
                and weight.shape == hidden_states.shape[-1:] and weight.device == hidden_states.device):
            from wm_infer.wan.norm import rmsnorm as wan_rmsnorm

            return wan_rmsnorm(hidden_states, weight, eps)
    return _rmsnorm_fallback(hidden_states, weight, eps, zero_centered)


@contextmanager
def use_rmsnorm(function):
    token = _runtime_norm.set(function)
    try:
        yield
    finally:
        _runtime_norm.reset(token)
