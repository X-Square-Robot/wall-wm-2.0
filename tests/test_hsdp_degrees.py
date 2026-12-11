import pytest

from wall_x.trainer.fsdp_trainer.distribution_strategy import resolve_hsdp_degrees


@pytest.mark.parametrize(
    "world_size,expected",
    [(8, (1, 8)), (16, (2, 8)), (32, (4, 8)), (64, (8, 8))],
)
def test_hsdp_defaults_to_node_local_sharding(world_size, expected, monkeypatch):
    monkeypatch.delenv("WALLX_HSDP_REPLICATE_DEGREE", raising=False)
    assert resolve_hsdp_degrees({}, world_size, 8) == expected


def test_hsdp_explicit_override_and_validation(monkeypatch):
    monkeypatch.setenv("WALLX_HSDP_REPLICATE_DEGREE", "4")
    assert resolve_hsdp_degrees({}, 16, 8) == (4, 4)
    assert resolve_hsdp_degrees({"hsdp_replicate_size": 2}, 16, 8) == (2, 8)
    with pytest.raises(ValueError, match="not divisible"):
        resolve_hsdp_degrees({"hsdp_replicate_size": 3}, 16, 8)
    monkeypatch.delenv("WALLX_HSDP_REPLICATE_DEGREE", raising=False)
    with pytest.raises(ValueError, match="Invalid local world size"):
        resolve_hsdp_degrees({}, 16, 7)
