import torch

from wall_x.model.vga.mot.forward import MoTActionRef, MoTJointBlock


def test_joint_block_preserves_video_state_keys_and_fqn():
    from torch.distributed.checkpoint.state_dict import _get_fqns

    video = torch.nn.Linear(4, 4)
    action = torch.nn.Linear(4, 4)
    joint = MoTJointBlock(video, action)
    state = joint.state_dict()
    assert "weight" in state and "bias" in state
    assert "video.weight" not in state
    assert "action.weight" not in state
    assert _get_fqns(joint, "weight")

    restored = MoTJointBlock(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    restored.load_state_dict(state, strict=True)
    x = torch.randn(2, 4)
    torch.testing.assert_close(restored.video(x), video(x))


def test_joint_block_single_forward_boundary():
    video = torch.nn.Linear(4, 4)
    action = torch.nn.Linear(4, 4)
    joint = MoTJointBlock(video, action)
    calls = []

    def step(module, vx, ax):
        calls.append(module)
        return module.video(vx), module.action(ax), vx, ax

    vx, ax = torch.randn(2, 4), torch.randn(2, 4)
    out_v, out_a, _, _ = joint(vx, ax, step_fn=step)
    assert calls == [joint]
    torch.testing.assert_close(out_v, video(vx))
    torch.testing.assert_close(out_a, action(ax))


def test_action_ref_preserves_state_without_duplicate_parameters():
    action = torch.nn.Linear(4, 4)
    ref = MoTActionRef(action)
    assert len(list(ref.parameters())) == 0
    state = ref.state_dict()
    assert "weight" in state and "bias" in state
    x = torch.randn(2, 4)
    torch.testing.assert_close(ref(x), action(x))
    restored = MoTActionRef(torch.nn.Linear(4, 4))
    restored.load_state_dict(state, strict=True)
    torch.testing.assert_close(restored(x), action(x))
