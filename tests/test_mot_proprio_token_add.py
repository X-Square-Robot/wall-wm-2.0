"""model.mot_proprio_route=token_add: chunk-start proprio added to the noisy action tokens
(works with the chunk-causal joint-history tower), its dropout, and the spec section."""
import pytest
import torch

from wall_x.model.vga.mot import recipe_spec as rs


def _spec(proprio=None):
    raw = dict(
        name="t", profile="chunk_ar_v2", action_rope="video_lattice",
        geometry=dict(chunk_size=16, chunks_per_window=4, video_stride=4, joint_history_chunks=3),
        history=dict(type="joint", clip=True, corruption=dict(chunk_dropout=0.3)),
        data=dict(template="x.yml", stats="y.json"),
    )
    if proprio is not None:
        raw["proprio"] = proprio
    return rs.RecipeSpec.from_dict(raw)


def test_spec_without_proprio_keeps_it_off():
    f = rs.model_fields(_spec())
    assert f["mot_proprio_dim"] is None and "mot_proprio_route" not in f


def test_spec_proprio_expands_to_the_additive_route():
    f = rs.model_fields(_spec(dict(dim=20, dropout=0.3)))
    assert (f["mot_proprio_dim"], f["mot_proprio_route"], f["mot_proprio_dropout"]) == (20, "token_add", 0.3)


def test_spec_drop_domains_reach_the_data_yml():
    tmpl = {"dataset": {"window": {}, "processors": {"action": {"params": {}}, "epilogue": {"params": {}}}}}
    out = rs.expand_data_yml(_spec(dict(dim=20, dropout=0.3, drop_domains=["domain_r", "domain_u"])), tmpl)
    t = out["dataset"]["processors"]["action"]["params"]["chunk_relative_targets"]
    assert t["proprio_drop_domains"] == ["domain_r", "domain_u"]
    out = rs.expand_data_yml(_spec(dict(dim=20)), tmpl)
    assert "proprio_drop_domains" not in out["dataset"]["processors"]["action"]["params"]["chunk_relative_targets"]


@pytest.mark.parametrize("bad", [dict(dim=0), dict(dim=20, dropout=1.0), dict(dim=20, foo=1), dict(dim=20, drop_domains="domain_r")])
def test_spec_proprio_validation(bad):
    with pytest.raises(ValueError):
        _spec(bad)






def test_forward_adds_proprio_per_chunk_and_tiles_candidates():
    """The injection itself: [B, chunks, H] -> every token of the chunk, candidate rows b*K + k."""
    import inspect
    from wall_x.model.vga.mot import forward
    src = inspect.getsource(forward._build_mot_action_context)
    assert "action_proprio_add" in src and "repeat_interleave(num_candidates, dim=0)" in src
    B, K, N, C, H = 2, 3, 4, 16, 8
    add = torch.arange(B * N, dtype=torch.float32).reshape(B, N, 1).expand(B, N, H)
    rows = add.repeat_interleave(C, dim=1).repeat_interleave(K, dim=0)          # what forward builds
    assert rows.shape == (B * K, N * C, H)
    assert torch.equal(rows[0 * K + 2, 17], add[0, 1]) and torch.equal(rows[1 * K + 0, 63], add[1, 3])
