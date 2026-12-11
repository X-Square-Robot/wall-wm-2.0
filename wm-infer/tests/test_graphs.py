import pytest
import torch

from wm_infer.runtime.graphs import GraphCache
from wm_infer.runtime.tensors import own, refresh


def test_refresh_keeps_layout_and_validates_before_write():
    source = torch.arange(12).reshape(3, 4)
    tree = {"transposed": source.T, "broadcast": source[:, :1].expand(3, 5), "count": 3}
    stored = own(tree)
    for name in ("transposed", "broadcast"):
        assert stored[name].stride() == tree[name].stride()
        assert (
            not stored[name].untyped_storage().data_ptr()
            == tree[name].untyped_storage().data_ptr()
        )
    baseline = stored["transposed"].clone()
    with pytest.raises(ValueError):
        refresh(stored, {**tree, "transposed": source.T + 9, "count": 4})
    assert torch.equal(stored["transposed"], baseline)
    source.add_(5)
    refresh(stored, tree)
    assert torch.equal(stored["broadcast"], tree["broadcast"])


def test_overlapping_destinations_follow_copy_order():
    base = torch.zeros(4)
    refresh((base[:3], base[1:]), (torch.ones(3), torch.full((3,), 2.0)))
    assert base.tolist() == [1, 2, 2, 2]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_replay_ownership_and_invalidation():
    device = torch.device("cuda")
    cache = GraphCache(max_entries=2)
    weight = torch.tensor(2.0, device=device)
    x = torch.arange(5.0, device=device)
    factory = lambda inputs: lambda: weight * inputs
    with torch.inference_mode():
        first = cache.run("scale", factory, x)
        second = cache.run("scale", factory, x + 1)
        assert torch.equal(first, x * 2)
        assert torch.equal(second, (x + 1) * 2)
        assert cache.stats["captures"] == 1
        cache.clear()
        assert not cache.entries
        weight.fill_(3)
        result = cache.run("scale", factory, x)
        assert torch.equal(result, x * 3)
        assert cache.stats["captures"] == 2
