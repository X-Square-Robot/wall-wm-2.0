import numpy as np
import pytest
import torch

from wm_infer import create_pipeline
from wm_infer.config import UniConfig, read_config
from wm_infer.models.uni.data import history_arrays, pixel_tensor


def test_uni_recipe_defaults():
    recipe = read_config("uni")
    assert recipe.execution_profile == "uni"
    assert (recipe.mode, recipe.steps, recipe.seed, recipe.engine) == ("ti2va", 10, 42, "auto")
    assert UniConfig().steps == recipe.steps
    assert read_config("uni", engine="eager").engine == "eager"
    with pytest.raises(ValueError, match="10 steps"):
        read_config("uni", steps=1)
    with pytest.raises(ValueError, match="requires a CUDA device"):
        create_pipeline(recipe, weights="model.safetensors", device="cpu")


def test_uni_preserves_fp32_mosaics_and_masked_first_frame():
    pixels = np.array([[[0.12345, -0.625, 1.0 + np.finfo(np.float32).eps]]], dtype=np.float32)
    history = dict(history_frames=np.stack([pixels] * 5), history_valid=[0, 0, 0, 0, 1],
                   history_temporal_ids=np.arange(0, 40, 8), history_current_episode_position=32,
                   history_episode_positions=np.arange(-128, 1, 32))
    result = history_arrays(history, {"num_history_frames": 5, "history_sampling": "sparse"},
                            (1, 1), normalized=True)
    current = pixel_tensor(pixels, normalized=True, field="image")
    assert current.is_contiguous()
    np.testing.assert_array_equal(current.numpy(), pixels.transpose(2, 0, 1))
    np.testing.assert_array_equal(result["video_history"], history["history_frames"].transpose(3, 0, 1, 2))
    assert result["video_history_valid_mask"].tolist() == [False, False, False, False, True]


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False),
                    reason="requires native CUDA BF16")
@pytest.mark.parametrize("autocast", [False, True])
def test_fused_norms_preserve_eager_precision(autocast):
    pytest.importorskip("triton")
    from wm_infer.models.uni import inference_vae
    from wm_infer.models.uni.core.models.wan_video_vae import RMS_norm
    from wm_infer.models.uni.inference_ops import OrderedVideoOps

    vae_norm = RMS_norm(16, images=False).to(device="cuda", dtype=torch.bfloat16)
    image = torch.randn(1, 16, 1, 8, 8, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(1, 32, 3072, device="cuda", dtype=torch.bfloat16)
    shift, scale = torch.randn_like(x), torch.randn_like(x)
    layer_norm = torch.nn.LayerNorm(x.shape[-1], elementwise_affine=False)
    ops = OrderedVideoOps(ordered_layernorm=True)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        expected = vae_norm(image)
        torch.testing.assert_close(inference_vae.rms_norm(vae_norm, image), expected, rtol=0, atol=0)
        expected = layer_norm(x) * (1 + scale) + shift
        torch.testing.assert_close(ops.layernorm_modulate(layer_norm, x, shift, scale), expected, rtol=0, atol=0)
