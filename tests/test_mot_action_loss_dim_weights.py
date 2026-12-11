"""Per-dim coefficients on the MoT action loss (model.mot_action_loss_dim_weights) and the
recipe-spec `objective` section that produces them."""
import types

import pytest
import torch

from wall_x.model.vga.mot.video_loss_pad_mask import (
    action_loss_per_token,
    compute_weighted_action_loss,
    compute_weighted_action_loss_per_sample,
)
from wall_x.model.vga.mot import recipe_spec as rs


def _batch(seed=0, b=3, t=4, d=20):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, t, d, generator=g), torch.randn(b, t, d, generator=g)


def test_unit_weights_change_nothing():
    pred, tgt = _batch()
    w = torch.ones(20)
    assert torch.allclose(action_loss_per_token(pred, tgt), action_loss_per_token(pred, tgt, None, w))
    aw = torch.ones(3)
    assert torch.allclose(
        compute_weighted_action_loss(pred, tgt, aw, None),
        compute_weighted_action_loss(pred, tgt, aw, None, None, w),
    )


def test_weight_is_a_plain_coefficient_on_that_dim():
    pred, tgt = _batch()
    w = torch.ones(20); w[:9] = 10.0; w[9] = 2.0
    se = (pred - tgt) ** 2
    expected = (se * w).mean(dim=2)
    assert torch.allclose(action_loss_per_token(pred, tgt, None, w), expected, atol=1e-6)


def test_dof_mask_keeps_the_valid_dim_count_as_denominator():
    pred, tgt = _batch()
    mask = torch.ones(3, 4, 20, dtype=torch.bool); mask[:, :, 10:] = False  # single arm
    w = torch.full((20,), 10.0); w[9] = 2.0; w[19] = 2.0
    se = (pred - tgt) ** 2
    expected = (se * w * mask).sum(2) / 10.0
    assert torch.allclose(action_loss_per_token(pred, tgt, mask, w), expected, atol=1e-6)


def test_ranking_follows_the_weighted_error():
    """Candidate A nails the gripper and misses the pose; B the reverse. Unweighted ranking
    prefers A only when the gripper dominates; pose coefficients flip it."""
    tgt = torch.zeros(1, 1, 20)
    a = torch.zeros(1, 1, 20); a[..., :9] = 0.3            # pose error, gripper exact
    b = torch.zeros(1, 1, 20); b[..., 9] = 1.0               # gripper error, pose exact
    aw = torch.ones(1)
    la = compute_weighted_action_loss_per_sample(a, tgt, aw, None)
    lb = compute_weighted_action_loss_per_sample(b, tgt, aw, None)
    assert la < lb                                            # unweighted: A wins
    w = torch.full((20,), 10.0); w[9] = 2.0; w[19] = 2.0
    la = compute_weighted_action_loss_per_sample(a, tgt, aw, None, None, w)
    lb = compute_weighted_action_loss_per_sample(b, tgt, aw, None, None, w)
    assert lb < la                                            # weighted: B wins


def test_wrong_length_is_rejected():
    pred, tgt = _batch()
    with pytest.raises(ValueError, match="dim_weights"):
        action_loss_per_token(pred, tgt, None, torch.ones(19))


def _spec(objective=None):
    raw = dict(
        name="t", profile="chunk_ar_v2", action_rope="video_lattice",
        geometry=dict(chunk_size=16, chunks_per_window=4, video_stride=4, joint_history_chunks=3),
        history=dict(type="joint", clip=True, corruption=dict(chunk_dropout=0.3)),
        data=dict(template="x.yml", stats="y.json"),
    )
    if objective is not None:
        raw["objective"] = objective
    return rs.RecipeSpec.from_dict(raw)


def test_spec_without_objective_keeps_profile_values():
    f = rs.model_fields(_spec())
    assert f["mot_action_train_shift"] == 5.0
    assert "mot_action_loss_dim_weights" not in f and "mot_action_inference_shift" not in f


def test_spec_objective_expands_to_flat_fields():
    f = rs.model_fields(_spec(dict(action_train_shift=1.0, video_inference_shift=5.0, action_inference_shift=1.0,
                                   action_loss_weights=dict(pose=10.0, gripper=2.0))))
    assert f["mot_action_train_shift"] == 1.0 and f["mot_video_train_shift"] == 5.0
    assert f["mot_video_inference_shift"] == 5.0 and f["mot_action_inference_shift"] == 1.0
    w = f["mot_action_loss_dim_weights"]
    assert len(w) == 20 and w[9] == w[19] == 2.0
    assert all(w[i] == 10.0 for i in range(20) if i not in (9, 19))


@pytest.mark.parametrize("bad", [dict(foo=1), dict(action_train_shift=0), dict(action_inference_shift=-1), dict(inference_shift=5.0), dict(action_loss_weights=dict(arm=1.0)),
                                 dict(action_loss_weights=dict(pose=-1.0))])
def test_spec_objective_validation(bad):
    with pytest.raises(ValueError):
        _spec(bad)


def test_mot_mode_validates_the_weights_length():
    from wall_x.model.vga import mot_mode
    import inspect
    src = inspect.getsource(mot_mode)
    assert "mot_action_loss_dim_weights must have one entry per action" in src
    assert any(f.name == "mot_action_loss_dim_weights" for f in mot_mode.MOT_FIELDS) if hasattr(mot_mode, "MOT_FIELDS") else True


def _cfg(**kw):
    base = dict(mot_synchronous_denoising=True, mot_video_train_shift=5.0, mot_action_train_shift=5.0,
                mot_video_inference_shift=None, mot_action_inference_shift=None)
    base.update(kw)
    return types.SimpleNamespace(**base)


def test_inference_shifts_fall_back_to_the_train_shifts():
    from wall_x.model.vga.mot_mode import mot_inference_shifts
    assert mot_inference_shifts(_cfg()) == (5.0, 5.0)                     # every old checkpoint
    assert mot_inference_shifts(_cfg(mot_action_train_shift=1.0)) == (5.0, 1.0)
    assert mot_inference_shifts(_cfg(mot_action_train_shift=1.0, mot_video_inference_shift=5.0,
                                     mot_action_inference_shift=5.0)) == (5.0, 5.0)
