"""Inference execution horizon is independent of trained prediction geometry."""
from types import SimpleNamespace

import pytest
import torch

from wall_x.model.vga.mot.policy import MotChunkARPolicy


@pytest.mark.parametrize('steps,cadence', [(32, 4), (16, 2), (24, 2)])
def test_partial_execution_history_and_prefill(steps, cadence):
    policy = MotChunkARPolicy.__new__(MotChunkARPolicy)
    policy._window = None
    policy.action_chunk_size = 32
    policy.history_stride = 2
    policy.history_clip = policy.rolling_context = True
    policy.context_actions = False
    policy.joint_history_chunks = 0
    policy.text_tower = None
    policy.action_tower = SimpleNamespace(uses_content_memory=True)
    policy.configure_execution(execution_steps=steps, chunks_per_plan=cadence)
    assert policy.action_chunk_size == 32
    assert policy.execution_steps == steps
    seen = []
    class Buffer:
        def __len__(self):return 1
        def append(self, frames, timestamps):seen.extend(timestamps)
    policy._clip_buffer = Buffer()
    policy._ingest_recent_frames([torch.zeros(1)]*(steps//2-1), steps)
    assert seen == list(range(2, steps, 2))
    with pytest.raises(ValueError):
        policy._ingest_recent_frames([], steps)
    assert policy.needs_prefill()
    policy._window = SimpleNamespace(next_chunk_index=cadence-1)
    assert not policy.needs_prefill()
    policy._window.next_chunk_index += 1
    assert policy.needs_prefill()
    with pytest.raises(ValueError):
        policy.configure_execution(execution_steps=steps, chunks_per_plan=cadence)
