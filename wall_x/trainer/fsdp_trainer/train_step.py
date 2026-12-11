"""Named training components and one optimizer update, independent of recipes."""
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class UpdateStage:
    name: str


@dataclass
class TrainingComponents:
    models: dict[str, torch.nn.Module]
    optimizer_configs: dict[str, Any]
    primary: str
    data: Any
    identity: dict
    sampling: dict = field(default_factory=dict)
    batch_encoder: Any = None

    def __post_init__(self):
        if self.primary not in self.optimizer_configs:
            raise ValueError("The primary component needs an optimizer")
        if not set(self.optimizer_configs) <= self.models.keys():
            raise ValueError("Every optimizer must name an existing network")
        if not all(name.isidentifier() for name in self.models):
            raise ValueError("Network names must be identifiers")


def require_finite(value):
    bad = (~torch.isfinite(value)).any().to(torch.int32)
    if dist.is_initialized():
        dist.all_reduce(bad, op=dist.ReduceOp.MAX)
    if bad.item():
        raise FloatingPointError("Non-finite loss/gradient on at least one rank")


def update(loss, model, optimizer, *, backward=None, max_grad_norm=None):
    """Keep finite checks collective; fuse diagnostic norms, not weight updates."""
    require_finite(loss)
    (backward or torch.Tensor.backward)(loss)
    grads = [p.grad.float() for p in model.parameters() if p.grad is not None]
    if not grads:
        raise RuntimeError("Objective produced no parameter gradients")
    norms = torch._foreach_norm(grads)
    norm = torch.stack(norms).norm()
    require_finite(norm)
    if max_grad_norm is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return norm.detach()


def unwrapped(model):
    return model.module if hasattr(model, "module") else model
