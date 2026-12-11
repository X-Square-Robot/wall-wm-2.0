import pytest
import torch

from wall_x.model.core.ops import rmsnorm
from wall_x.model.vga.modeling.wan_vae import VideoVAE_


@pytest.fixture(autouse=True)
def _pytorch_rmsnorm(monkeypatch):
    monkeypatch.setattr(rmsnorm, "_resolved_fn", rmsnorm._pytorch_fallback)
    monkeypatch.setattr(rmsnorm, "_backend", "pytorch")


def _tiny_vae(seed=0):
    torch.manual_seed(seed)
    vae = VideoVAE_(
        dim=16,
        z_dim=4,
        dim_mult=[1, 2, 2, 2],
        num_res_blocks=1,
        attn_scales=[],
        temperal_downsample=[False, True, True],
        dropout=0.0,
    )
    with torch.no_grad():
        for p in vae.parameters():
            p.copy_(torch.randn_like(p) * 0.2)
    return vae.eval()


def test_full_sequence_encode_matches_chunked_encode():
    vae = _tiny_vae()
    scale = [torch.zeros(4), torch.ones(4)]
    x = torch.randn(2, 3, 9, 32, 48)
    with torch.no_grad():
        chunked = vae.encode(x, scale)
        full = vae.encode(x, scale, full_sequence=True)
    assert chunked.shape == full.shape == (2, 4, 3, 4, 6)
    assert torch.allclose(chunked, full, atol=1e-5, rtol=1e-5), (
        (chunked - full).abs().max()
    )


def test_full_sequence_encode_rejects_non_4n_plus_1_frames():
    vae = _tiny_vae()
    scale = [torch.zeros(4), torch.ones(4)]
    with pytest.raises(ValueError, match="4N\\+1"):
        vae.encode(torch.randn(1, 3, 8, 32, 48), scale, full_sequence=True)
