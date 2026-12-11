"""Optional VAE38 execution chunks, not a change to video sampling/latents.

CPU coverage runs by default. The real BF16 test is opt-in via
VAP_TEST_VAE_WEIGHTS=/.../Wan2.2_VAE.pth and uses one visible GPU only.
"""

import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from wall_x.model.core.ops import rmsnorm
from wall_x.model.vap.runtime.data import VAPBatchChunks
from wall_x.model.vap.runtime.wan_bridge import encode_video_sequence, encode_first_frame_memory
from wall_x.model.vga.modeling.wan_vae import VideoVAE38_, WanVideoVAE, WanVideoVAE38, patchify


@pytest.fixture
def tiny(monkeypatch):
    torch.set_num_threads(1)
    torch.manual_seed(411)
    monkeypatch.setattr(rmsnorm, "_resolved_fn", rmsnorm._pytorch_fallback)
    monkeypatch.setattr(rmsnorm, "_backend", "pytorch")
    net = VideoVAE38_(dim=16, z_dim=4, dec_dim=16, dim_mult=[1, 2, 2, 2],
                      num_res_blocks=1, attn_scales=[],
                      temperal_downsample=[False, True, True], dropout=0.)
    with torch.no_grad():
        for p in net.parameters():
            p.copy_(torch.randn_like(p) * .15)
    return net.eval().requires_grad_(False)


def legacy_encode(net, x, scale):
    """Independent copy of the deployed pre-change 4-frame loop."""
    net.clear_cache()
    x = patchify(x, patch_size=2)
    for i in range(1 + (x.shape[2] - 1) // 4):
        net._enc_conv_idx = [0]
        if i == 0:
            out = net.encoder(x[:, :, :1], feat_cache=net._enc_feat_map,
                              feat_idx=net._enc_conv_idx)
        else:
            part = net.encoder(x[:, :, 1 + 4 * (i - 1):1 + 4 * i],
                               feat_cache=net._enc_feat_map, feat_idx=net._enc_conv_idx)
            out = torch.cat([out, part], 2)
    mu = net.conv1(out).chunk(2, dim=1)[0]
    result = (mu - scale[0].view(1, net.z_dim, 1, 1, 1)) * scale[1].view(1, net.z_dim, 1, 1, 1)
    net.clear_cache()
    return result


@pytest.mark.parametrize("frames", [1, 5, 9, 13, 17, 33, 41])
def test_latents_lengths_tail_cache_rng_and_baseline(tiny, frames):
    x = torch.randn(2, 3, frames, 32, 48)
    scale = [torch.randn(4), torch.rand(4) + .5]
    state = torch.get_rng_state().clone()
    reference = legacy_encode(tiny, x, scale)
    assert reference.shape == (2, 4, 1 + (frames - 1) // 4, 2, 3)
    torch.testing.assert_close(tiny.encode(x, scale), reference, rtol=0, atol=0)
    for size in (4, 8, 16):
        with patch.object(tiny.encoder, "forward", wraps=tiny.encoder.forward) as calls:
            actual = tiny.encode(x, scale, temporal_chunk_size=size)
        lengths = [call.args[0].shape[2] for call in calls.call_args_list]
        assert lengths == [1] + [min(size, frames - start) for start in range(1, frames, size)]
        assert actual.shape == reference.shape
        torch.testing.assert_close(actual, reference, rtol=2e-5, atol=2e-5)
        assert all(item is None for item in tiny._enc_feat_map)
    assert torch.equal(torch.get_rng_state(), state)
    # No cached history leaks into the next independent clip.
    other = x * .7 + .2
    torch.testing.assert_close(tiny.encode(other, scale, temporal_chunk_size=8),
                               legacy_encode(tiny, other, scale), rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("size", [4, 8, 16])
def test_no_future_leakage_and_ivava_boundary(tiny, size):
    x = torch.randn(1, 3, 33, 32, 32)
    scale = [torch.zeros(4), torch.ones(4)]
    a = tiny.encode(x, scale, temporal_chunk_size=size)
    changed = x.clone()
    changed[:, :, 17:] = torch.randn_like(changed[:, :, 17:]) * 3
    b = tiny.encode(changed, scale, temporal_chunk_size=size)
    # I plus all four V0 latents cannot see changed V1 frames.
    torch.testing.assert_close(a[:, :, :5], b[:, :, :5], rtol=0, atol=0)
    assert not torch.allclose(a[:, :, 5:], b[:, :, 5:])


@pytest.mark.parametrize("size", [0, 1, 5, 32, "8", True])
def test_invalid_chunk_fails_before_encoding(tiny, size):
    with pytest.raises(ValueError, match="temporal_chunk_size"):
        tiny.encode(torch.zeros(1, 3, 9, 32, 32), [torch.zeros(4), torch.ones(4)], size)


@pytest.mark.parametrize("frames", [0, 2, 8, 32])
def test_non_4n_plus_1_rejected(tiny, frames):
    for size in (8, 16):
        with pytest.raises(ValueError, match="4N\\+1"):
            tiny.encode(torch.zeros(1, 3, frames, 32, 32), None, size)


def chunks():
    batch = 2
    frames = torch.rand(batch, 2, 16, 16, 16, 3)
    return VAPBatchChunks(
        video_prefix={"view0": torch.rand(batch, 1, 16, 16, 3)},
        video_chunks={"view0": frames}, actions=torch.zeros(batch, 2, 32, 4),
        dof_mask=torch.ones(batch, 2, 32, 4), proprio=torch.zeros(batch, 1, 4),
        metadata={"memory_valid": torch.tensor([[1, 0, 1, 1], [1, 1, 0, 0]], dtype=torch.bool),
                  "memory_age_steps": torch.tensor([[96, 64, 32, 0], [96, 64, 32, 0]])},
        episode_first_video={"view0": torch.rand(batch, 4, 16, 16, 3)},
    )


class FakeVAE:
    def __init__(self):
        self.calls = []

    def encode(self, video, **kwargs):
        self.calls.append((video.shape, kwargs))
        return video[:, :, ::4, ::2, ::2]


@pytest.mark.parametrize("value", [None, "4", "8", "16"])
def test_bridge_optin_memory_unchanged(monkeypatch, value):
    monkeypatch.delenv("VAP_VAE_ENCODE_CHUNK_SIZE", raising=False)
    if value is not None:
        monkeypatch.setenv("VAP_VAE_ENCODE_CHUNK_SIZE", value)
    vae = FakeVAE()
    data = chunks()
    out = encode_video_sequence(vae, data, device="cpu", dtype=torch.float32)
    assert out.latents.shape[3] == 9 and out.future_latent_frames_per_chunk == 4
    assert out.condition_mask[:, :, :, 0].all() and not out.condition_mask[:, :, :, 1:].any()
    if value in ("8", "16"):
        assert vae.calls[0][1]["temporal_chunk_size"] == int(value)
    else:
        assert "temporal_chunk_size" not in vae.calls[0][1]
    memory = encode_first_frame_memory(vae, data, device="cpu", dtype=torch.float32)
    assert vae.calls[1][0][0] == 5 and vae.calls[1][0][2] == 1
    assert "temporal_chunk_size" not in vae.calls[1][1]
    assert torch.equal(memory.valid, data.metadata["memory_valid"])


def test_bad_env_and_explicit_baseline_override(monkeypatch):
    monkeypatch.setenv("VAP_VAE_ENCODE_CHUNK_SIZE", "auto")
    with pytest.raises(ValueError, match="VAP_VAE_ENCODE_CHUNK_SIZE"):
        encode_video_sequence(FakeVAE(), chunks(), device="cpu", dtype=torch.float32)
    vae = FakeVAE()
    encode_video_sequence(vae, chunks(), device="cpu", dtype=torch.float32, temporal_chunk_size=4)
    assert "temporal_chunk_size" not in vae.calls[0][1]
    for kwargs in (dict(tiled=True), dict(vae_temporal_stride=2)):
        with pytest.raises(ValueError, match="untiled stride-4"):
            encode_video_sequence(vae, chunks(), device="cpu", dtype=torch.float32,
                                  temporal_chunk_size=8, **kwargs)


def test_public_wrapper_preserves_legacy_and_rejects_unsupported(tiny):
    wrapper = WanVideoVAE38.__new__(WanVideoVAE38)
    nn.Module.__init__(wrapper)
    wrapper.model = tiny
    wrapper.scale = [torch.zeros(4), torch.ones(4)]
    x = torch.randn(2, 3, 33, 32, 32)
    baseline = wrapper.encode(x, "cpu")
    for size in (8, 16):
        torch.testing.assert_close(wrapper.encode(x, "cpu", temporal_chunk_size=size),
                                   baseline, rtol=2e-5, atol=2e-5)
        with pytest.raises(ValueError, match="tiled"):
            wrapper.encode(x, "cpu", tiled=True, temporal_chunk_size=size)
    legacy = WanVideoVAE.__new__(WanVideoVAE)
    nn.Module.__init__(legacy)
    legacy.model = SimpleNamespace(encode=lambda x, scale: x)
    legacy.scale = None
    assert torch.equal(legacy.encode(x, "cpu"), x)
    with pytest.raises(ValueError, match="VAE38"):
        legacy.encode(x, "cpu", temporal_chunk_size=8)


@pytest.mark.skipif(not torch.cuda.is_available() or not os.environ.get("VAP_TEST_VAE_WEIGHTS"),
                    reason="opt-in real Wan2.2 weights + spare CUDA GPU required")
def test_real_wan_bf16_latents_and_peak_memory():
    """Production weights/shape. Numerical, not bitwise, equivalence for BF16.

    Predeclared gates: normalized RMSE <=1%, cosine >=.9999, per-value
    atol=.05/rtol=.02. Report errors/time/memory even if a gate fails.
    """
    torch.manual_seed(412)
    torch.backends.cudnn.benchmark = False
    vae = WanVideoVAE38()
    weights = torch.load(os.environ["VAP_TEST_VAE_WEIGHTS"], map_location="cpu", weights_only=True)
    weights = vae.state_dict_converter().from_civitai(weights)
    vae.load_state_dict(weights, strict=True)
    del weights
    vae = vae.eval().requires_grad_(False).to(device="cuda", dtype=torch.bfloat16)
    # Three views per sample; B=8 -> 24 independent streams.
    streams = int(os.environ.get("VAP_TEST_VAE_STREAMS", "3"))
    x = torch.rand(streams, 3, 33, 256, 320, device="cuda", dtype=torch.bfloat16) * 2 - 1
    results = []
    with torch.no_grad():
        for size in (4, 8, 16):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            actual = vae.encode(x, "cuda", temporal_chunk_size=size)
            end.record()
            torch.cuda.synchronize()
            assert actual.shape == (streams, 48, 9, 16, 20)
            peak = torch.cuda.max_memory_allocated()
            if size == 4:
                reference = actual.detach().clone()
            diff = actual.float() - reference.float()
            rel_rmse = (diff.square().mean() / reference.float().square().mean()).sqrt().item()
            cosine = torch.nn.functional.cosine_similarity(actual.float().flatten(), reference.float().flatten(), dim=0).item()
            record = dict(streams=streams, chunk=size, max_abs=diff.abs().max().item(),
                          mean_abs=diff.abs().mean().item(), relative_rmse=rel_rmse,
                          cosine=cosine, encoder_ms=start.elapsed_time(end), peak_allocated_gib=peak / 2**30)
            results.append(record)
            print("VAE_CHUNK_CHECK " + json.dumps(record), flush=True)
            assert rel_rmse <= .01 and cosine >= .9999
            torch.testing.assert_close(actual, reference, rtol=.02, atol=.05)
        # Independent history memory always stays on the original T=1 route.
        memory = vae.encode(x[:min(streams, 4), :, :1], "cuda")
        assert memory.shape[2] == 1
        assert all(item is None for item in vae.model._enc_feat_map)
