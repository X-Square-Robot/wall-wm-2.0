from wall_x.trainer.fsdp_trainer.distribution_strategy import (
    resolve_reshard_after_forward,
)
from wall_x.model.optimizations import apply_model_optimizations
from wall_x.model.vga.modeling.modeling_wan_act import (
    mot_block_reshard_after_forward,
)


def test_reshard_defaults_and_override(monkeypatch):
    monkeypatch.delenv("WALLX_FSDP_RESHARD_AFTER_FORWARD", raising=False)
    assert resolve_reshard_after_forward("full_shard")
    assert not resolve_reshard_after_forward("shard_grad_op")
    assert not resolve_reshard_after_forward("_hybrid_shard_zero2")
    monkeypatch.setenv("WALLX_FSDP_RESHARD_AFTER_FORWARD", "0")
    assert not resolve_reshard_after_forward("full_shard")
    monkeypatch.setenv("WALLX_FSDP_RESHARD_AFTER_FORWARD", "true")
    assert resolve_reshard_after_forward("shard_grad_op")
    monkeypatch.setenv("WALLX_FSDP_RESHARD_AFTER_FORWARD", "invalid")
    try:
        resolve_reshard_after_forward("full_shard")
    except ValueError as exc:
        assert "WALLX_FSDP_RESHARD_AFTER_FORWARD" in str(exc)
    else:
        raise AssertionError("invalid override must fail closed")


def test_selective_checkpoint_block_reshard(monkeypatch):
    monkeypatch.delenv("WALLX_FSDP_RESHARD_CHECKPOINTED_BLOCKS", raising=False)
    assert not mot_block_reshard_after_forward(False, 0, 20)
    assert not mot_block_reshard_after_forward(False, 20, 20)

    apply_model_optimizations(
        "wan", {"fsdp_reshard_checkpointed_blocks": True}
    )
    assert mot_block_reshard_after_forward(False, 0, 20)
    assert mot_block_reshard_after_forward(False, 19, 20)
    assert not mot_block_reshard_after_forward(False, 20, 20)
    assert not mot_block_reshard_after_forward(False, 39, 20)
    assert mot_block_reshard_after_forward(True, 20, 20)
    assert not mot_block_reshard_after_forward(False, 0, 0)
