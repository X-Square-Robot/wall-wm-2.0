"""Exact caches used by VGA inference."""

from collections import OrderedDict
from dataclasses import dataclass, field

import torch


@dataclass
class ExactCache:
    action_feature_source: object | None = None
    action_video_tokens: dict[int, torch.Tensor] = field(default_factory=dict)
    action_video_kv: dict[int, dict] = field(default_factory=dict)
    action_state_kv: dict[int, dict] = field(default_factory=dict)
    action_state_embedding: torch.Tensor | None = None
    action_history_embedding: torch.Tensor | None = None
    action_rope: tuple[torch.Tensor, torch.Tensor] | None = None
    video_context: tuple[torch.Tensor, int] | None = None
    video_context_kv: dict[int, dict] = field(default_factory=dict)
    video_rope: tuple[torch.Tensor, torch.Tensor] | None = None
    view_rope: tuple[torch.Tensor, torch.Tensor] | None = None

    def bind_action_features(self, features) -> None:
        if features is self.action_feature_source:
            return
        self.action_feature_source = features
        self.action_video_tokens.clear()
        self.action_video_kv.clear()

    def clear(self) -> None:
        self.action_feature_source = None
        self.action_video_tokens.clear()
        self.action_video_kv.clear()
        self.action_state_kv.clear()
        self.action_state_embedding = None
        self.action_history_embedding = None
        self.action_rope = None
        self.video_context = None
        self.video_context_kv.clear()
        self.video_rope = None
        self.view_rope = None


class TimeConditionCache:
    def __init__(self, max_bytes=192 * 1024**2):
        if (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or max_bytes < 1
        ):
            raise ValueError("max_bytes must be a positive integer")
        self.max_bytes = max_bytes
        self._entries = OrderedDict()
        self._model_signatures = {}
        self._bytes = 0
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _model_signature(model):
        parameters = (
            *model.time_embedding.parameters(),
            *model.time_projection.parameters(),
        )
        return (
            model.freq_dim,
            model.dim,
            tuple(
                (
                    id(parameter),
                    parameter._version,
                    parameter.data_ptr(),
                    tuple(parameter.shape),
                    parameter.dtype,
                    parameter.device,
                )
                for parameter in parameters
            ),
        )

    @staticmethod
    def _value_bytes(value):
        if isinstance(value, torch.Tensor):
            return value.numel() * value.element_size()
        if isinstance(value, (tuple, list)):
            return sum(TimeConditionCache._value_bytes(item) for item in value)
        raise TypeError(f"unsupported time cache value: {type(value).__name__}")

    def _drop_model(self, model_id):
        for key in [key for key in self._entries if key[:2] == model_id]:
            _, size = self._entries.pop(key)
            self._bytes -= size

    def get_or_create(self, namespace, model, key, factory):
        model_id = (namespace, id(model))
        signature = self._model_signature(model)
        if self._model_signatures.get(model_id) != signature:
            self._drop_model(model_id)
            self._model_signatures[model_id] = signature

        cache_key = (*model_id, key)
        cached = self._entries.get(cache_key)
        if cached is not None:
            self._entries.move_to_end(cache_key)
            self.hits += 1
            return cached[0]

        self.misses += 1
        value = factory()
        size = self._value_bytes(value)
        if size > self.max_bytes:
            return value
        while self._entries and self._bytes + size > self.max_bytes:
            _, (_, removed_size) = self._entries.popitem(last=False)
            self._bytes -= removed_size
        self._entries[cache_key] = (value, size)
        self._bytes += size
        return value

    def clear(self):
        self._entries.clear()
        self._model_signatures.clear()
        self._bytes = 0
        self.hits = 0
        self.misses = 0

    @property
    def allocated_bytes(self):
        return self._bytes

    def __len__(self):
        return len(self._entries)
