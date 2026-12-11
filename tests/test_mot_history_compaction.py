import torch
from types import SimpleNamespace

from wall_x.model.vga.mot import rolling_context


def test_vision_only_history_compaction_preserves_time_and_positions(monkeypatch):
    monkeypatch.setenv("WALLX_MOT_HISTORY_COMPACT", "1")
    captured = {}

    def fake_prefill(*args, **kwargs):
        captured.update(kwargs)
        return "memory"

    monkeypatch.setattr(rolling_context, "prefill_joint_history", fake_prefill)
    latents = torch.arange(8, dtype=torch.float32).reshape(1, 2, 4, 1, 1, 1)
    result = rolling_context.encode_contexts(
        SimpleNamespace(training=True),
        None,
        latents=latents,
        valid=torch.tensor([[False, False, True, True]]),
        position_ids=torch.tensor([[10, 11, 12, 13]]),
        context=torch.empty(1, 2, 3),
        chunk_size=4,
        action_rope_anchor=0,
    )
    assert result == "memory"
    torch.testing.assert_close(captured["observation_latents"], latents[:, :, 2:])
    torch.testing.assert_close(
        captured["observation_position_ids"], torch.tensor([[12, 13]])
    )
    torch.testing.assert_close(
        captured["layout"].observation_steps,
        torch.tensor([[-4, 0]]),
    )
    assert captured["layout"].observation_valid.all()
    assert captured["actions"].shape[1] == 0


def test_history_compaction_does_not_change_action_history_mode(monkeypatch):
    captured = {}

    def fake_prefill(*args, **kwargs):
        captured.update(kwargs)
        return None

    monkeypatch.setattr(rolling_context, "prefill_joint_history", fake_prefill)
    latents = torch.arange(8, dtype=torch.float32).reshape(1, 2, 4, 1, 1, 1)
    actions = torch.zeros(1, 12, 3)
    rolling_context.encode_contexts(
        None,
        None,
        latents=latents,
        valid=torch.tensor([[False, False, True, True]]),
        position_ids=torch.tensor([[10, 11, 12, 13]]),
        context=torch.empty(1, 2, 3),
        chunk_size=4,
        action_rope_anchor=0,
        actions=actions,
        action_valid=torch.ones(1, 12, dtype=torch.bool),
    )
    torch.testing.assert_close(captured["observation_latents"], latents)
    torch.testing.assert_close(
        captured["observation_position_ids"], torch.tensor([[10, 11, 12, 13]])
    )
    assert captured["layout"].observation_valid.shape == (1, 4)
