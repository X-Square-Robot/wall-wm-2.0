"""Check production state selection without loading model weights."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch


def policy():
    source = Path(__file__).resolve().parents[1] / 'wall_x/model/vga/mot/policy.py'
    cls = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.ClassDef) and n.name == 'MotChunkARPolicy')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'compact_finished_slots')
    namespace = {'torch': torch}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), namespace)
    State = type('State', (), {'compact_finished_slots': namespace['compact_finished_slots']})
    p = State()
    p.rolling_context = p.history_clip = True
    p.joint_history_chunks = 0
    p.text_tower = None
    p._batch_size = 3
    p._window = object()
    p.needs_prefill = lambda: True
    p._history_frames = [torch.tensor([[10.], [20.], [30.]])]
    p._history_frame_env_steps = [32]
    p._clip_buffer = NS(frames=[torch.tensor([[11.], [21.], [31.]])], steps=[32])
    p._interaction = NS(completed=[torch.tensor([[12.], [22.], [32.]])],
                        pending=torch.tensor([[13.], [23.], [33.]]))
    p._episode_step_counter_per_slot = [128, 128, 128]
    return p


def test_compaction_keeps_row_identity_history_and_pending_action():
    p = policy()
    p.compact_finished_slots([2, 0])
    assert p._batch_size == 2 and p._window is None
    assert p._history_frames[0].flatten().tolist() == [30, 10]
    assert p._clip_buffer.frames[0].flatten().tolist() == [31, 11]
    assert p._interaction.completed[0].flatten().tolist() == [32, 12]
    assert p._interaction.pending.flatten().tolist() == [33, 13]
    assert p._episode_step_counter_per_slot == [128, 128]
    assert p._history_frame_env_steps == p._clip_buffer.steps == [32]


@pytest.mark.parametrize('indices', [[], [1, 1], [3], [-1]])
def test_bad_indices_do_not_mutate_state(indices):
    p = policy()
    with pytest.raises(ValueError): p.compact_finished_slots(indices)
    assert p._batch_size == 3 and p._window is not None


def test_no_compaction_inside_existing_video_plan_or_unsupported_state():
    p = policy()
    p.needs_prefill = lambda: False
    with pytest.raises(ValueError, match='boundary'): p.compact_finished_slots([0])
    p.needs_prefill = lambda: True
    p.text_tower = object()
    with pytest.raises(ValueError, match='base'): p.compact_finished_slots([0])
