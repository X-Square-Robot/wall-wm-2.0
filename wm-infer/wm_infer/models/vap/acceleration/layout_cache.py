"""Bounded, instance-local cache of integer ActionStageLayout permutations."""
from collections import OrderedDict
from dataclasses import dataclass, field

import torch

from wm_infer.models.vap.base.layout import ActionStageLayout


@dataclass(frozen=True)
class _CachedLayout(ActionStageLayout):
    permutation: torch.Tensor = field(repr=False, compare=False)
    inverse: torch.Tensor = field(repr=False, compare=False)

    def logical_to_physical(self, device=None):
        if device != self.permutation.device:
            return super().logical_to_physical(device)
        return self.permutation

    def physical_to_logical(self, device=None):
        if device != self.inverse.device:
            return super().physical_to_logical(device)
        return self.inverse


class LayoutIndexCache:
    """Cache positions, never observations, timesteps, hidden states or KV."""

    def __init__(self, max_entries=2):
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        self.max_entries = max_entries
        self._entries = OrderedDict()

    def get(self, layout, device):
        # Other layouts may add validity/history semantics; keep their methods.
        if type(layout) is not ActionStageLayout:
            return layout
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        key = (layout, device)
        cached = self._entries.get(key)
        if cached is None:
            cached = _CachedLayout(
                **vars(layout),
                permutation=layout.logical_to_physical(device),
                inverse=layout.physical_to_logical(device),
            )
            self._entries[key] = cached
            if len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
        self._entries.move_to_end(key)
        return cached

    def clear(self):
        self._entries.clear()

    def __len__(self):
        return len(self._entries)
