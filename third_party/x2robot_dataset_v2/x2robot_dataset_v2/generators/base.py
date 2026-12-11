"""Generator ABC -- data-independent random quantity generators.

Generators produce random tensors (timesteps, noise, masks, etc.) that are
**independent of the dataset**.  They are designed to be called in the
collate_fn or training loop.

Usage::

    gen = FlowTimeGenerator(schedule="logit_normal", sigma=1.0)
    t = gen(batch_size=32, device="cuda")  # Tensor[32]

YAML-driven construction::

    generators:
      - type: flow_time
        output_key: sample_time
        requires_key: action_chunk
        params:
          schedule: beta
          alpha: 1.5
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import torch


# ── Registry ──────────────────────────────────────────────────────────

GENERATOR_REGISTRY: Dict[str, type] = {}


def register_generator(name: str):
    """Decorator to register a Generator subclass under *name*."""
    def decorator(cls):
        GENERATOR_REGISTRY[name] = cls
        return cls
    return decorator


# ── Base class ────────────────────────────────────────────────────────

class Generator(ABC):
    """Base class for data-independent random quantity generators.

    Subclasses implement :meth:`generate` to produce a batch of random values.
    Instances are callable -- ``gen(batch_size, device)`` dispatches to
    :meth:`generate`.

    Attributes
    ----------
    output_key : str
        Batch dict key where the generated tensor is stored.
    requires_key : str or None
        If set, the generator only fires when this key is present in the
        collated batch.  Also used to infer batch_size and device.
    """

    output_key: str = ""
    requires_key: Optional[str] = None

    @abstractmethod
    def generate(self, batch_size: int, device: torch.device = torch.device("cuda")) -> torch.Tensor:
        """Return a tensor of random values for the given batch size.

        Parameters
        ----------
        batch_size:
            Number of samples in the current mini-batch.
        device:
            Target device for the returned tensor.
        """
        ...

    def __call__(self, batch_size: int, device: torch.device = torch.device("cuda")) -> torch.Tensor:
        """Convenience alias for :meth:`generate`."""
        return self.generate(batch_size, device)

    def __repr__(self) -> str:
        attrs = ", ".join(f"{k}={v!r}" for k, v in vars(self).items())
        return f"{self.__class__.__name__}({attrs})"

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "Generator":
        """Build a Generator from a single YAML config dict.

        Expected keys::

            type: flow_time          # registered name
            output_key: sample_time  # optional override
            requires_key: action_chunk  # optional override
            params:                  # passed to __init__
              schedule: beta
              alpha: 1.5

        If ``output_key`` / ``requires_key`` are not specified in the config,
        the class-level defaults are used.
        """
        gen_type = cfg["type"]
        gen_cls = GENERATOR_REGISTRY.get(gen_type)
        if gen_cls is None:
            raise ValueError(
                f"Unknown generator type: {gen_type!r}. "
                f"Available: {list(GENERATOR_REGISTRY.keys())}"
            )
        params = cfg.get("params", {})
        gen = gen_cls(**params)
        # Allow per-instance override from YAML
        if "output_key" in cfg:
            gen.output_key = cfg["output_key"]
        if "requires_key" in cfg:
            gen.requires_key = cfg["requires_key"]
        return gen

    @classmethod
    def build_generators(cls, cfg_list: List[Dict[str, Any]]) -> List["Generator"]:
        """Build a list of Generators from a YAML ``generators:`` list."""
        return [cls.from_config(c) for c in cfg_list]
