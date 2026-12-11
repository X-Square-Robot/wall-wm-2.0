"""BasePolicyExtractor — backend-agnostic seam for RLT base-policy feature
extraction.

Two phases, two methods:
  - encoder warmup needs ONLY z_images (prefix forward, no action sampling)
  - TD3 needs z_images + ref_actions (prefix forward + flow-matching sampling)
The extractor OWNS its frozen base-policy model + device/dtype/eval lifecycle, so
the trainer never has to treat the base policy as a torch nn.Module (a JAX model
isn't one).
"""

from abc import ABC, abstractmethod
from typing import Optional, Dict
import torch


class BasePolicyExtractor(ABC):
    @abstractmethod
    def extract_image_embeddings(self, batch: dict) -> torch.Tensor:
        """z_images (B, n_image_tokens, dim) torch.Tensor on this extractor's device.
        Encoder-warmup path. MUST NOT run action sampling."""

    @abstractmethod
    def extract_image_embeddings_and_sample_ref(
        self, batch: dict, *, sample_seed: Optional[int] = None
    ) -> Dict[str, torch.Tensor]:
        """{"z_images": (B,N,dim), "ref_actions": (B,H,max_action_dim)} torch tensors.
        TD3 path. sample_seed=None => stochastic (matches today's torch behavior)."""

    @abstractmethod
    def to(self, device, dtype=None) -> "BasePolicyExtractor":
        """Move/cast the underlying base policy. Torch: real; JAX: device_put/no-op."""

    @abstractmethod
    def eval(self) -> "BasePolicyExtractor":
        """Torch: model.eval(); JAX: no-op (returns self)."""
