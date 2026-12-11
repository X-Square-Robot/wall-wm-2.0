"""Opt-in fusion for small CUDA operations; eager CPU/reference path remains.

WALLX_FUSED_POINTWISE=1 enables lazy Inductor fusion, with dynamic shapes and
without CUDA graphs (FSDP/checkpointing and the input side stream own lifetimes).
No parameters or checkpoint keys are introduced.
"""
from __future__ import annotations
import functools
import os
import torch
from .execution import native_ops_enabled

ENABLED = os.environ.get('WALLX_FUSED_POINTWISE', '0').lower() in ('1', 'true')


def fuse_cuda(fn):
    compiled = None
    @functools.wraps(fn)
    def call(*args, **kwargs):
        nonlocal compiled
        if native_ops_enabled() or not ENABLED or not args[0].is_cuda:
            return fn(*args, **kwargs)
        # Do not branch on torch.compiler.is_compiling() here. In this PyTorch
        # build it is a process-global flag: a VAE compilation on the prefetch
        # thread would make the training thread switch to eager mid-checkpoint,
        # changing which tensors are saved during recomputation.
        if compiled is None:
            # One helper is shared by image/video layouts, singleton/general
            # batches, and grad/no-grad passes. These are finite, expected
            # specializations; Dynamo's default eight entries is insufficient.
            import torch._dynamo.config as dynamo_config
            limit_name = "recompile_limit" if hasattr(dynamo_config, "recompile_limit") else "cache_size_limit"
            setattr(dynamo_config, limit_name, max(64, getattr(dynamo_config, limit_name)))
            # Reordering overlapping static/dynamic guards between forward
            # and non-reentrant checkpoint recomputation can select another
            # graph with a different saved-tensor count (dynamic graph caches).
            set_lru = getattr(torch._C._dynamo.eval_frame, "_set_lru_cache", None)
            if set_lru is not None:
                set_lru(False)
            use_cudagraphs = os.environ.get(
                "WALLX_POINTWISE_CUDAGRAPHS", "0"
            ).lower() in ("1", "true", "on")
            compiled = torch.compile(fn, dynamic=True, fullgraph=True,
                                     options={'triton.cudagraphs': use_cudagraphs,
                                              'emulate_precision_casts': True})
        # Checkpoint early-stop is implemented by an internal exception from
        # a saved-tensor hook. Never catch execution exceptions here: retrying
        # eagerly would swallow that control flow and corrupt recomputation.
        return compiled(*args, **kwargs)
    return call
