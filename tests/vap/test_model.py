import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from wall_x.model.vap.runtime.layout import ParallelTeacherForcingLayout
from wall_x.model.vap.runtime.model import ExpertTimeConditioner, VAPTokenModel
from wall_x.model.vap.runtime.rope import action_position_ids, rope_cos_sin_4d
from wall_x.model.vap.runtime.training import (
    VAPTrainingModel,
    _select_action_xm_winners,
    _scheduled_action_soar_weight,
)
from wall_x.model.vap.runtime.wan_bridge import EncodedVideoSequence


def test_token_model_accepts_per_video_token_time_and_text_condition():
    model = VAPTokenModel(
        video_dim=8,
        action_dim=6,
        action_input_dim=4,
        video_output_dim=8,
        num_layers=1,
        num_heads=2,
        head_dim=8,
        video_ffn_dim=16,
        action_ffn_dim=12,
        num_chunks=2,
        rope_axes_dim=(2, 2, 2, 2),
        frequency_dim=8,
    )
    video = torch.randn(2, 5, 8)
    action = torch.randn(2, 6, 4)
    video_timestep = torch.tensor(
        [[0.0, 100.0, 100.0, 100.0, 100.0], [0.0, 200.0, 200.0, 200.0, 200.0]]
    )
    output = model(
        video,
        action,
        video_timestep=video_timestep,
        action_timestep=torch.tensor(
            [
                [50.0, 50.0, 50.0, 100.0, 100.0, 100.0],
                [60.0, 60.0, 60.0, 120.0, 120.0, 120.0],
            ]
        ),
        video_position_ids=torch.zeros(2, 5, 4, dtype=torch.long),
        condition_video_tokens=1,
        text_context=torch.randn(2, 5, 8),
        video_camera_ids=torch.zeros(2, 5, dtype=torch.long),
    )
    assert output.video_velocity.shape == video.shape
    assert output.action_velocity.shape == action.shape


def test_token_model_accepts_packed_parallel_teacher_forcing_layout():
    model = VAPTokenModel(
        video_dim=8,
        action_dim=6,
        action_input_dim=4,
        video_output_dim=8,
        num_layers=2,
        num_heads=2,
        head_dim=8,
        video_ffn_dim=16,
        action_ffn_dim=12,
        num_chunks=2,
        rope_axes_dim=(2, 2, 2, 2),
        frequency_dim=8,
        state_input_dim=5,
    )
    layout = ParallelTeacherForcingLayout(2, 1, 2, 3)
    clean_video = torch.randn(2, 5, 8)
    noisy_video = torch.randn(2, 5, 8)
    clean_action = torch.randn(2, 6, 4)
    noisy_action = torch.randn(2, 6, 4)
    video = layout.expand_video(clean_video, noisy_video)
    action = layout.expand_action(clean_action, noisy_action)
    base_video_positions = torch.zeros(2, 5, 4, dtype=torch.long)
    base_action_positions = action_position_ids(2, 2, 3)
    output = model(
        video,
        action,
        video_timestep=layout.expand_video(
            torch.zeros(2, 5, 1), torch.ones(2, 5, 1) * 100
        ).squeeze(-1),
        action_timestep=layout.expand_action(
            torch.zeros(2, 6, 1), torch.ones(2, 6, 1) * 50
        ).squeeze(-1),
        video_position_ids=layout.expand_video(
            base_video_positions, base_video_positions
        ),
        action_position_ids=layout.expand_action(
            base_action_positions, base_action_positions
        ),
        condition_video_tokens=1,
        video_camera_ids=torch.zeros(2, layout.num_video_tokens, dtype=torch.long),
        layout=layout,
        state_condition=torch.randn(2, 5),
    )
    assert output.video_velocity.shape[:2] == (2, layout.num_video_tokens)
    assert output.action_velocity.shape == action.shape
    assert layout.noisy_video(output.video_velocity).shape[1] == 4
    assert layout.noisy_action(output.action_velocity).shape[1] == 6


def test_state_film_is_optional_identity_initialized_and_broadcasts_s0():
    torch.manual_seed(11)
    model = VAPTokenModel(
        video_dim=8,
        action_dim=6,
        action_input_dim=4,
        video_output_dim=8,
        num_layers=1,
        num_heads=2,
        head_dim=8,
        video_ffn_dim=16,
        action_ffn_dim=12,
        num_chunks=2,
        rope_axes_dim=(2, 2, 2, 2),
        frequency_dim=8,
        state_input_dim=5,
        state_film_hidden_dim=7,
    ).eval()
    assert model.state_film is not None
    video = torch.randn(2, 5, 8)
    action = torch.randn(2, 6, 4)
    kwargs = dict(
        video_timestep=torch.zeros(2),
        action_timestep=torch.zeros(2),
        video_position_ids=torch.zeros(2, 5, 4, dtype=torch.long),
        condition_video_tokens=1,
        video_camera_ids=torch.zeros(2, 5, dtype=torch.long),
    )
    s0 = torch.randn(2, 5)
    with_s0 = model(video, action, state_condition=s0, **kwargs)
    with_explicit_chunks = model(
        video, action, state_condition=s0[:, None].expand(-1, 2, -1), **kwargs
    )
    assert torch.equal(with_s0.action_hidden, with_explicit_chunks.action_hidden)

    encoded = model.action_identity(model.action_encoder(action))
    assert torch.equal(model.state_film(encoded, s0, layout=with_s0.layout), encoded)


def test_state_film_requires_state_only_when_enabled():
    common = dict(
        video_dim=8,
        action_dim=6,
        action_input_dim=4,
        video_output_dim=8,
        num_layers=1,
        num_heads=2,
        head_dim=8,
        video_ffn_dim=16,
        action_ffn_dim=12,
        num_chunks=2,
        rope_axes_dim=(2, 2, 2, 2),
        frequency_dim=8,
    )
    video = torch.randn(1, 5, 8)
    action = torch.randn(1, 6, 4)
    kwargs = dict(
        video_timestep=torch.zeros(1),
        action_timestep=torch.zeros(1),
        video_position_ids=torch.zeros(1, 5, 4, dtype=torch.long),
        condition_video_tokens=1,
        video_camera_ids=torch.zeros(1, 5, dtype=torch.long),
    )
    disabled = VAPTokenModel(**common)
    assert disabled.state_film is None
    assert not any(key.startswith("state_film.") for key in disabled.state_dict())
    disabled(video, action, **kwargs)
    with pytest.raises(ValueError, match="disabled"):
        disabled(video, action, state_condition=torch.zeros(1, 5), **kwargs)

    enabled = VAPTokenModel(**common, state_input_dim=5)
    with pytest.raises(ValueError, match="not provided"):
        enabled(video, action, **kwargs)


def test_state_film_dropout_is_sample_locked_and_disabled_in_eval(monkeypatch):
    model = VAPTokenModel(
        video_dim=8,
        action_dim=6,
        action_input_dim=4,
        video_output_dim=8,
        num_layers=1,
        num_heads=2,
        head_dim=8,
        video_ffn_dim=16,
        action_ffn_dim=12,
        num_chunks=2,
        rope_axes_dim=(2, 2, 2, 2),
        frequency_dim=8,
        state_input_dim=5,
        state_film_hidden_dim=7,
        state_film_dropout_probability=0.3,
    )
    assert model.state_film is not None
    torch.nn.init.zeros_(model.state_film.net[-1].weight)
    torch.nn.init.zeros_(model.state_film.net[-1].bias)
    with torch.no_grad():
        model.state_film.net[-1].bias[model.action_dim :].fill_(1.0)
    # Parallel teacher forcing carries clean/noisy Action branches, so the
    # FiLM input has 2 chunks * 3 tokens * 2 branches.
    action = torch.randn(2, 12, 6)
    states = torch.randn(2, 5)
    layout = ParallelTeacherForcingLayout(
        num_chunks=2,
        condition_video_tokens=1,
        video_tokens_per_chunk=2,
        action_tokens_per_chunk=3,
    )

    def fake_rand(size, *, device):
        assert tuple(size) == (2, 1, 1)
        return torch.tensor([[[0.1]], [[0.9]]], device=device)

    monkeypatch.setattr(torch, "rand", fake_rand)
    model.train()
    dropped = model.state_film(action, states, layout=layout)
    assert torch.equal(dropped[0], action[0])
    assert not torch.equal(dropped[1], action[1])

    model.eval()
    evaluated = model.state_film(action, states, layout=layout)
    assert not torch.equal(evaluated[0], action[0])
    assert torch.allclose(evaluated - action, torch.ones_like(action))


def test_prefix_only_action_stages_and_kv_cache_match_full_causal_forward():
    torch.manual_seed(7)
    model = VAPTokenModel(
        video_dim=8,
        action_dim=6,
        action_input_dim=4,
        video_output_dim=8,
        num_layers=3,
        num_heads=2,
        head_dim=8,
        video_ffn_dim=16,
        action_ffn_dim=12,
        num_chunks=2,
        rope_axes_dim=(2, 2, 2, 2),
        frequency_dim=8,
        attention_backend="sdpa",
        state_input_dim=5,
        state_film_hidden_dim=7,
    ).eval()
    # The Action head is intentionally zero-initialized in production. Make it
    # nontrivial so this test verifies every cached block and the output head.
    torch.nn.init.normal_(model.action_head.head.weight, std=0.1)
    torch.nn.init.normal_(model.action_head.head.bias, std=0.1)
    torch.nn.init.normal_(model.state_film.net[-1].weight, std=0.05)
    torch.nn.init.normal_(model.state_film.net[-1].bias, std=0.05)

    video = torch.randn(1, 5, 8)
    action = torch.randn(1, 6, 4)
    video_positions = torch.zeros(1, 5, 4)
    action_positions = action_position_ids(1, 2, 3)
    camera_ids = torch.tensor([[0, 1, 0, 1, 0]])
    text_context = torch.randn(1, 4, 8)
    state_condition = torch.randn(1, 5)

    stage_inputs = (
        (
            0,
            1,
            torch.tensor([[0.0, 1000.0, 1000.0, 1000.0, 1000.0]]),
            torch.tensor([[700.0, 700.0, 700.0, 1000.0, 1000.0, 1000.0]]),
        ),
        (
            1,
            6,
            torch.tensor([[0.0, 0.0, 0.0, 1000.0, 1000.0]]),
            torch.tensor([[0.0, 0.0, 0.0, 700.0, 700.0, 700.0]]),
        ),
    )
    for chunk, expected_prefix_tokens, video_timestep, action_timestep in stage_inputs:
        rank = 2 * chunk + 1
        active_start = chunk * 3
        active_end = active_start + 3
        with torch.no_grad():
            full, full_cache = model(
                video,
                action,
                video_timestep=video_timestep,
                action_timestep=action_timestep,
                video_position_ids=video_positions,
                action_position_ids=action_positions,
                condition_video_tokens=1,
                video_camera_ids=camera_ids,
                text_context=text_context,
                capture_action_prefix_rank=rank,
                state_condition=state_condition,
            )
            prefix_velocity, prefix_cache = (
                model.forward_action_stage_with_prefix_cache(
                    video,
                    action,
                    active_action_chunk=chunk,
                    video_timestep=video_timestep,
                    action_timestep=action_timestep,
                    video_position_ids=video_positions,
                    action_position_ids=action_positions,
                    condition_video_tokens=1,
                    video_camera_ids=camera_ids,
                    text_context=text_context,
                    state_condition=state_condition,
                )
            )
            cached_velocity = model.forward_active_action_with_prefix_cache(
                action[:, active_start:active_end],
                action_timestep=action_timestep[:, active_start:active_end],
                prefix_cache=prefix_cache,
                state_condition=state_condition,
            )

        assert len(prefix_cache.layers) == 3
        assert (
            prefix_cache.layers[0].self_attention.key.shape[-2]
            == expected_prefix_tokens
        )
        # Global anchor adds one token to the four input text tokens.
        assert prefix_cache.layers[0].text_attention.key.shape[-2] == 5
        for full_layer, prefix_layer in zip(full_cache.layers, prefix_cache.layers):
            torch.testing.assert_close(
                prefix_layer.self_attention.key,
                full_layer.self_attention.key,
                rtol=2e-5,
                atol=2e-5,
            )
            torch.testing.assert_close(
                prefix_layer.self_attention.value,
                full_layer.self_attention.value,
                rtol=2e-5,
                atol=2e-5,
            )
        expected_velocity = full.action_velocity[:, active_start:active_end]
        torch.testing.assert_close(
            prefix_velocity, expected_velocity, rtol=2e-5, atol=2e-5
        )
        torch.testing.assert_close(
            cached_velocity, expected_velocity, rtol=2e-5, atol=2e-5
        )


def test_prefix_inference_builds_rope_once_per_modality_and_reuses_active_phase():
    model = VAPTokenModel(
        video_dim=8,
        action_dim=6,
        action_input_dim=4,
        video_output_dim=8,
        num_layers=3,
        num_heads=2,
        head_dim=8,
        video_ffn_dim=16,
        action_ffn_dim=12,
        num_chunks=2,
        rope_axes_dim=(2, 2, 2, 2),
        frequency_dim=8,
        attention_backend="sdpa",
    ).eval()
    video = torch.randn(1, 5, 8)
    action = torch.randn(1, 6, 4)
    video_timestep = torch.tensor([[0.0, 0.0, 0.0, 1000.0, 1000.0]])
    action_timestep = torch.tensor([[0.0, 0.0, 0.0, 700.0, 700.0, 700.0]])
    action_positions = action_position_ids(1, 2, 3)
    state_keys = tuple(model.state_dict())

    with torch.no_grad(), patch(
        "wall_x.model.vap.runtime.rope.rope_cos_sin_4d",
        wraps=rope_cos_sin_4d,
    ) as phase_builder:
        _, prefix_cache = model.forward_action_stage_with_prefix_cache(
            video,
            action,
            active_action_chunk=1,
            video_timestep=video_timestep,
            action_timestep=action_timestep,
            video_position_ids=torch.zeros(1, 5, 4),
            action_position_ids=action_positions,
            condition_video_tokens=1,
            video_camera_ids=torch.zeros(1, 5, dtype=torch.long),
            text_context=torch.randn(1, 4, 8),
        )
        assert phase_builder.call_count == 3  # Video, Action, Text.
        phase_pointer = prefix_cache.active_action_rope.cos.data_ptr()
        for _ in range(2):
            model.forward_active_action_with_prefix_cache(
                action[:, 3:],
                action_timestep=action_timestep[:, 3:],
                prefix_cache=prefix_cache,
            )
        assert phase_builder.call_count == 3
        assert prefix_cache.active_action_rope.cos.data_ptr() == phase_pointer
        assert tuple(model.state_dict()) == state_keys
        assert not any("rope_cache" in key for key in state_keys)


def test_camera_and_modality_embeddings_are_zero_init_and_non_metric():
    model = VAPTokenModel(
        video_dim=8,
        action_dim=6,
        action_input_dim=4,
        video_output_dim=8,
        num_layers=1,
        num_heads=2,
        head_dim=8,
        video_ffn_dim=16,
        action_ffn_dim=12,
        rope_axes_dim=(2, 2, 2, 2),
        frequency_dim=8,
        max_views=4,
    )
    video = torch.randn(1, 5, 8)
    action = torch.randn(1, 6, 6)
    assert torch.equal(
        model.video_identity(video, torch.tensor([[0, 1, 2, 3, 0]])), video
    )
    assert torch.equal(model.action_identity(action), action)
    context = torch.randn(1, 3, 8)
    anchored = model.global_time_anchor(context)
    assert anchored.shape == (1, 4, 8)
    assert torch.equal(anchored[:, :1], torch.zeros_like(anchored[:, :1]))
    assert torch.equal(anchored[:, 1:], context)


class _FakePrompter:
    def __init__(self):
        self.text_encoder = nn.Linear(4, 4)
        self.last_prompt = None

    def encode_prompt(self, prompt, *, positive, device):
        assert positive is True
        self.last_prompt = prompt
        batch_size = len(prompt) if isinstance(prompt, list) else 1
        return torch.ones(batch_size, 3, 8, device=device)


def test_training_model_builds_t5_context_without_checkpointing_frozen_encoder():
    prompter = _FakePrompter()
    model = VAPTrainingModel(
        vae=nn.Identity(),
        core=nn.Linear(2, 2),
        config=SimpleNamespace(
            use_qwen25=False,
            prompt_template="{instruction}",
            qwen25_prompt_template=None,
            prompt_priority_order=None,
        ),
        prompter=prompter,
    )
    assert not any(
        parameter.requires_grad for parameter in prompter.text_encoder.parameters()
    )
    assert all("text_encoder" not in key for key in model.state_dict())

    context = model._encode_text_context(
        {
            "instruction": ["pick cup", "close drawer"],
            "subtask_generation": ["", ""],
            "distribute": ["", ""],
        },
        batch_size=2,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert prompter.last_prompt == ["pick cup", "close drawer"]
    assert context.shape == (2, 3, 8)


def test_training_model_compute_dtype_is_independent_from_master_weights():
    core = nn.Linear(2, 2, dtype=torch.float32)
    model = VAPTrainingModel(
        vae=nn.Identity(),
        core=core,
        config=SimpleNamespace(),
        torch_dtype=torch.bfloat16,
    )

    assert next(model.core.parameters()).dtype == torch.float32
    assert model.torch_dtype == torch.bfloat16


def test_pure_dmuon_policy_casts_only_patch_embedding_inputs():
    patch_weight = nn.Parameter(torch.empty(8, 3, 1, 2, 2))
    patch_policy = VAPTrainingModel._pure_dmuon_param_policy(
        "core.video_patch_embedding.weight", patch_weight
    )
    assert patch_policy == {
        "route": "adamw",
        "param_dtype": torch.bfloat16,
        "cast_forward_inputs": True,
        "muon_forward_unshard": "broadcast",
    }

    matrix = nn.Parameter(torch.empty(8, 8))
    matrix_policy = VAPTrainingModel._pure_dmuon_param_policy(
        "core.blocks.0.video_attention.to_q.weight", matrix
    )
    assert matrix_policy == {
        "route": "muon",
        "param_dtype": torch.bfloat16,
        "cast_forward_inputs": False,
        "muon_forward_unshard": "broadcast",
    }


def test_pure_dmuon_preparation_uses_live_forward_dtype():
    model = VAPTrainingModel(
        vae=nn.Linear(2, 2),
        core=nn.Linear(2, 2),
        config=SimpleNamespace(),
        torch_dtype=torch.bfloat16,
    )

    assert model.convert_to_pure_dmuon_mix_precision() is model
    assert next(model.core.parameters()).dtype == torch.bfloat16
    assert next(model.vae.parameters()).dtype == torch.bfloat16


def _materialize_bf16_parameters(module, _inputs):
    """Approximate DMuon's fp32-master -> bf16-live pre-forward swap."""

    for parameter in module.parameters():
        parameter.data = parameter.data.to(dtype=torch.bfloat16)


@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
def test_rmsnorm_restores_input_dtype(weight_dtype):
    from wall_x.model.vap.runtime.attention import RMSNorm, _rmsnorm_reference

    torch.manual_seed(193)
    norm = RMSNorm(8).to(dtype=weight_dtype)
    with torch.no_grad():
        norm.weight.copy_(torch.linspace(0.5, 1.5, 8).to(weight_dtype))
    inputs = torch.randn(2, 3, 8, dtype=torch.bfloat16)
    expected = _rmsnorm_reference(inputs, norm.weight, norm.eps)
    actual = norm(inputs)

    assert actual.dtype == inputs.dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _cuda_compiled_rmsnorm_results(input_dtype, weight_dtype, monkeypatch):
    from wall_x.model.vap.runtime.attention import RMSNorm

    torch.manual_seed(194)
    inputs = torch.randn(2, 3, 8, device="cuda", dtype=input_dtype)
    upstream = torch.randn_like(inputs)
    results = []
    for enabled in ("0", "1"):
        monkeypatch.setenv("VAP_COMPILE_RMSNORM", enabled)
        model = RMSNorm(8).to(device="cuda", dtype=weight_dtype)
        with torch.no_grad():
            model.weight.copy_(torch.linspace(0.5, 1.5, 8, device="cuda"))
        value = inputs.detach().clone().requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=input_dtype == torch.bfloat16):
            actual = model(value)
            actual.float().backward(upstream)
        results.append((actual, value.grad, model.weight.grad))
    return results


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.skipif(os.environ.get("TORCH_COMPILE_DISABLE") == "1", reason="torch.compile required")
@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
def test_cuda_compiled_rmsnorm_fp64_matches_eager_output_and_grad(
    weight_dtype, monkeypatch
):
    results = _cuda_compiled_rmsnorm_results(torch.float64, weight_dtype, monkeypatch)
    for name, expected, compiled in zip(("output", "input_grad", "weight_grad"), *results):
        assert compiled.dtype == expected.dtype
        torch.testing.assert_close(compiled, expected, msg=f"compiled/eager {name}")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.skipif(os.environ.get("TORCH_COMPILE_DISABLE") == "1", reason="torch.compile required")
@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
def test_cuda_compiled_rmsnorm_bf16_preserves_dtype_and_finite_grad(
    weight_dtype, monkeypatch
):
    results = _cuda_compiled_rmsnorm_results(torch.bfloat16, weight_dtype, monkeypatch)
    for actual, input_grad, weight_grad in results:
        for value, shape, dtype in (
            (actual, (2, 3, 8), torch.bfloat16),
            (input_grad, (2, 3, 8), torch.bfloat16),
            (weight_grad, (8,), weight_dtype),
        ):
            assert value is not None
            assert value.shape == shape
            assert value.dtype == dtype
            assert torch.isfinite(value).all()
    torch.testing.assert_close(results[0][0], results[1][0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.skipif(os.environ.get("TORCH_COMPILE_DISABLE") == "1", reason="torch.compile required")
@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.xfail(
    strict=True,
    reason="Known optional compiled/eager BF16 gradient rounding differences; not production parity evidence",
)
def test_cuda_compiled_rmsnorm_bf16_gradient_difference_is_explicit(
    weight_dtype, monkeypatch
):
    results = _cuda_compiled_rmsnorm_results(torch.bfloat16, weight_dtype, monkeypatch)
    for name, expected, compiled in zip(("input_grad", "weight_grad"), results[0][1:], results[1][1:]):
        # Production three-arm full-gradient checks retain independent fixed limits.
        torch.testing.assert_close(compiled, expected, msg=f"compiled/eager {name}")


def test_time_conditioner_does_not_derive_compute_dtype_from_master_weights():
    conditioner = ExpertTimeConditioner(dim=8, frequency_dim=4).float()
    conditioner.time_embedding.register_forward_pre_hook(_materialize_bf16_parameters)
    conditioner.time_projection.register_forward_pre_hook(_materialize_bf16_parameters)

    output = conditioner(torch.tensor([100.0]), dtype=torch.bfloat16)

    assert output.dtype == torch.bfloat16
    assert output.shape == (1, 6, 8)


def test_patchify_does_not_cast_latents_to_master_weight_dtype():
    core = VAPTokenModel(
        video_dim=8,
        action_dim=6,
        action_input_dim=4,
        video_output_dim=8,
        num_layers=1,
        num_heads=2,
        head_dim=4,
        video_ffn_dim=16,
        action_ffn_dim=12,
        rope_axes_dim=(2, 2, 2, 2),
        frequency_dim=4,
    )
    core.video_patch_embedding = nn.Conv3d(3, 8, kernel_size=1).float()
    core.video_patch_embedding.register_forward_pre_hook(_materialize_bf16_parameters)

    output = core.patchify(torch.randn(1, 3, 2, 2, 2, dtype=torch.bfloat16))

    assert output.dtype == torch.bfloat16


class _ToyPackedCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(()))
        self.last_layout = None
        self.last_actions = None
        self.last_action_timestep = None
        self.last_action_prefix_embedding_dropout_scale = None
        self.forward_calls = 0
        self.action_history = []

    def patchify(self, latents):
        return latents * self.weight

    def unpatchify(self, tokens, grid):
        frames, height, width = grid
        return tokens.transpose(1, 2).reshape(
            tokens.shape[0], tokens.shape[2], frames, height, width
        )

    def forward(
        self,
        video_tokens,
        noisy_actions,
        *,
        layout,
        action_timestep,
        **kwargs,
    ):
        self.forward_calls += 1
        self.action_history.append(noisy_actions.detach().clone())
        self.last_action_prefix_embedding_dropout_scale = kwargs.get(
            "action_prefix_embedding_dropout_scale"
        )
        self.last_layout = layout
        self.last_actions = noisy_actions.detach().clone()
        self.last_action_timestep = action_timestep.detach().clone()
        return SimpleNamespace(
            video_velocity=video_tokens * self.weight,
            action_velocity=noisy_actions * self.weight,
        )


def test_parallel_training_path_returns_all_four_stage_losses():
    core = _ToyPackedCore()
    config = SimpleNamespace(
        num_interleave_chunks=2,
        video_frames_per_chunk=2,
        action_steps_per_chunk=2,
        vae_temporal_stride=1,
        video_flow={"shift": 1.0, "train_timesteps": 1000},
        action_flow={"shift": 1.0, "train_timesteps": 1000},
        action_loss_weight=1.0,
        video_loss_weight=1.0,
        ar_loss_scale=2.0,
    )
    model = VAPTrainingModel(
        vae=nn.Identity(),
        core=core,
        config=config,
    )
    encoded = EncodedVideoSequence(
        latents=torch.randn(1, 1, 2, 5, 1, 1),
        view_keys=("view0",),
        raw_frames=5,
        num_chunks=2,
        future_latent_frames_per_chunk=2,
    )
    outputs = model._forward_parallel_teacher_forcing(
        encoded=encoded,
        clean_actions=torch.randn(1, 4, 2),
        dof_mask=torch.ones(1, 4, 2, dtype=torch.bool),
        view_ids=torch.zeros(1, 1, dtype=torch.long),
        text_context=None,
        generator=torch.Generator().manual_seed(29),
    )
    assert isinstance(core.last_layout, ParallelTeacherForcingLayout)
    assert core.last_layout.num_video_tokens == 7
    assert core.last_layout.num_action_tokens == 8
    # Physical packed storage is [A0_clean,A0_noisy,A1_clean,A1_noisy].
    assert torch.equal(core.last_action_timestep[:, :2], torch.zeros(1, 2))
    assert torch.equal(core.last_action_timestep[:, 4:6], torch.zeros(1, 2))
    assert not torch.equal(
        core.last_action_timestep[:, 2:4], core.last_action_timestep[:, 6:8]
    )
    for key in (
        "total_loss",
        "ar_stage_a0_loss",
        "ar_stage_v0_loss",
        "ar_stage_a1_loss",
        "ar_stage_v1_loss",
    ):
        assert torch.isfinite(outputs[key])
    assert outputs["ar_stage_a0_fraction"].item() == 1.0
    assert outputs["ar_stage_v1_fraction"].item() == 1.0


def test_parallel_training_action_prefix_noise_obeys_warmup_and_clean_role_only():
    core = _ToyPackedCore()
    config = SimpleNamespace(
        num_interleave_chunks=2,
        video_frames_per_chunk=2,
        action_steps_per_chunk=2,
        vae_temporal_stride=1,
        video_flow={"shift": 1.0, "train_timesteps": 1000},
        action_flow={"shift": 1.0, "train_timesteps": 1000},
        action_loss_weight=1.0,
        video_loss_weight=1.0,
        ar_loss_scale=2.0,
        action_prefix_noise_enabled=True,
        action_prefix_noise_probability=1.0,
        action_prefix_noise_std=0.02,
        action_prefix_noise_warmup_steps=10,
        action_prefix_noise_exclude_dims=(),
    )
    model = VAPTrainingModel(vae=nn.Identity(), core=core, config=config)
    encoded = EncodedVideoSequence(
        latents=torch.randn(1, 1, 2, 5, 1, 1),
        view_keys=("view0",),
        raw_frames=5,
        num_chunks=2,
        future_latent_frames_per_chunk=2,
    )
    clean_actions = torch.zeros(1, 4, 2)
    kwargs = dict(
        encoded=encoded,
        clean_actions=clean_actions,
        dof_mask=torch.ones_like(clean_actions, dtype=torch.bool),
        view_ids=torch.zeros(1, 1, dtype=torch.long),
        text_context=None,
    )

    before = model._forward_parallel_teacher_forcing(
        **kwargs,
        generator=torch.Generator().manual_seed(31),
        global_step=9,
    )
    before_actions = core.last_actions.clone()
    active = model._forward_parallel_teacher_forcing(
        **kwargs,
        generator=torch.Generator().manual_seed(31),
        global_step=10,
    )
    active_actions = core.last_actions

    assert before["action_prefix_noise_fraction"].item() == 0.0
    assert active["action_prefix_noise_fraction"].item() == 1.0
    assert active["action_prefix_noise_rms"].item() > 0.0
    assert not torch.equal(active_actions[:, :2], before_actions[:, :2])
    assert torch.equal(active_actions[:, 2:], before_actions[:, 2:])


def test_parallel_training_robust_a0_keeps_clean_chain_and_corrupts_only_copy():
    core = _ToyPackedCore()
    config = SimpleNamespace(
        num_interleave_chunks=2,
        video_frames_per_chunk=2,
        action_steps_per_chunk=2,
        vae_temporal_stride=1,
        video_flow={"shift": 1.0, "train_timesteps": 1000},
        action_flow={"shift": 1.0, "train_timesteps": 1000},
        action_loss_weight=1.0,
        video_loss_weight=1.0,
        ar_loss_scale=2.0,
        robust_a0=True,
        action_prefix_noise_enabled=True,
        action_prefix_noise_probability=1.0,
        action_prefix_noise_std=0.02,
        action_prefix_noise_warmup_steps=10,
        action_prefix_noise_exclude_dims=(),
    )
    model = VAPTrainingModel(vae=nn.Identity(), core=core, config=config)
    encoded = EncodedVideoSequence(
        latents=torch.randn(1, 1, 2, 5, 1, 1),
        view_keys=("view0",),
        raw_frames=5,
        num_chunks=2,
        future_latent_frames_per_chunk=2,
    )
    clean_actions = torch.zeros(1, 4, 2)
    kwargs = dict(
        encoded=encoded,
        clean_actions=clean_actions,
        dof_mask=torch.ones_like(clean_actions, dtype=torch.bool),
        view_ids=torch.zeros(1, 1, dtype=torch.long),
        text_context=None,
    )

    before = model._forward_parallel_teacher_forcing(
        **kwargs,
        generator=torch.Generator().manual_seed(37),
        global_step=9,
    )
    before_actions = core.last_actions.clone()
    before_timestep = core.last_action_timestep.clone()
    active = model._forward_parallel_teacher_forcing(
        **kwargs,
        generator=torch.Generator().manual_seed(37),
        global_step=10,
    )
    active_actions = core.last_actions

    assert core.last_layout.robust_a0 is True
    assert core.last_layout.num_action_tokens == 10
    assert active["action_prefix_noise_fraction"].item() == 1.0
    # Physical Action order, two tokens each:
    # [A0_clean,A0_robust,A0_noisy,A1_clean,A1_noisy].
    assert torch.equal(active_actions[:, :2], before_actions[:, :2])
    assert not torch.equal(active_actions[:, 2:4], before_actions[:, 2:4])
    assert torch.equal(active_actions[:, 4:], before_actions[:, 4:])
    # The robust copy is clean context metadata, not a third diffusion stage.
    assert torch.equal(before_timestep[:, :2], before_timestep[:, 2:4])
    assert torch.equal(
        core.last_action_timestep[:, :2], core.last_action_timestep[:, 2:4]
    )


def test_parallel_training_locked_a0_embedding_dropout_obeys_warmup():
    core = _ToyPackedCore()
    config = SimpleNamespace(
        num_interleave_chunks=2,
        video_frames_per_chunk=2,
        action_steps_per_chunk=2,
        action_expert_dim=64,
        vae_temporal_stride=1,
        video_flow={"shift": 1.0, "train_timesteps": 1000},
        action_flow={"shift": 1.0, "train_timesteps": 1000},
        action_loss_weight=1.0,
        video_loss_weight=1.0,
        ar_loss_scale=2.0,
        action_prefix_embedding_dropout_sample_probability=1.0,
        action_prefix_embedding_dropout_rate=0.5,
        action_prefix_embedding_dropout_warmup_steps=10,
    )
    model = VAPTrainingModel(vae=nn.Identity(), core=core, config=config)
    encoded = EncodedVideoSequence(
        latents=torch.randn(2, 1, 2, 5, 1, 1),
        view_keys=("view0",),
        raw_frames=5,
        num_chunks=2,
        future_latent_frames_per_chunk=2,
    )
    clean_actions = torch.zeros(2, 4, 2)
    kwargs = dict(
        encoded=encoded,
        clean_actions=clean_actions,
        dof_mask=torch.ones_like(clean_actions, dtype=torch.bool),
        view_ids=torch.zeros(2, 1, dtype=torch.long),
        text_context=None,
    )

    before = model._forward_parallel_teacher_forcing(
        **kwargs,
        generator=torch.Generator().manual_seed(41),
        global_step=9,
    )
    assert core.last_action_prefix_embedding_dropout_scale is None
    assert before["action_prefix_embedding_dropout_sample_fraction"].item() == 0.0

    active = model._forward_parallel_teacher_forcing(
        **kwargs,
        generator=torch.Generator().manual_seed(41),
        global_step=10,
    )
    scale = core.last_action_prefix_embedding_dropout_scale
    assert tuple(scale.shape) == (2, 1, 64)
    assert active["action_prefix_embedding_dropout_sample_fraction"].item() == 1.0
    assert 0.0 < active["action_prefix_embedding_dropout_channel_fraction"].item() < 1.0
    assert set(scale.unique().tolist()) == {0.0, 2.0}


def _toy_parallel_training_inputs(config):
    core = _ToyPackedCore()
    model = VAPTrainingModel(vae=nn.Identity(), core=core, config=config)
    encoded = EncodedVideoSequence(
        latents=torch.randn(1, 1, 2, 5, 1, 1),
        view_keys=("view0",),
        raw_frames=5,
        num_chunks=2,
        future_latent_frames_per_chunk=2,
    )
    clean_actions = torch.randn(1, 4, 2)
    return (
        core,
        model,
        dict(
            encoded=encoded,
            clean_actions=clean_actions,
            dof_mask=torch.ones_like(clean_actions, dtype=torch.bool),
            view_ids=torch.zeros(1, 1, dtype=torch.long),
            text_context=None,
        ),
    )


def test_action_xm_selects_one_joint_a0_a1_winner_per_sample():
    a0 = torch.tensor([3.0, 1.0, 2.0, 0.0, 4.0, 2.0], requires_grad=True)
    a1 = torch.tensor([3.0, 1.0, 2.0, 2.0, 0.0, 2.0], requires_grad=True)
    selected, winner, joint = _select_action_xm_winners(
        [a0, a1], batch_size=2, best_of_k=3
    )

    assert winner.tolist() == [1, 0]
    assert torch.equal(joint, torch.tensor([[3.0, 1.0, 2.0], [1.0, 2.0, 2.0]]))
    assert torch.equal(selected[0], torch.tensor([1.0, 0.0]))
    assert torch.equal(selected[1], torch.tensor([1.0, 2.0]))

    (selected[0].sum() + selected[1].sum()).backward()
    assert torch.equal(a0.grad, torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 0.0]))
    assert torch.equal(a1.grad, torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 0.0]))


def test_action_xm_parallel_path_expands_only_action_candidates_and_backprops():
    config = SimpleNamespace(
        num_interleave_chunks=2,
        video_frames_per_chunk=2,
        action_steps_per_chunk=2,
        vae_temporal_stride=1,
        video_flow={"shift": 1.0, "train_timesteps": 1000},
        action_flow={"shift": 1.0, "train_timesteps": 1000},
        action_loss_weight=1.0,
        video_loss_weight=1.0,
        ar_loss_scale=2.0,
        action_xm_best_of_k=2,
        action_soar_mode="off",
    )
    core = _ToyPackedCore()
    model = VAPTrainingModel(vae=nn.Identity(), core=core, config=config)
    encoded = EncodedVideoSequence(
        latents=torch.randn(2, 1, 2, 5, 1, 1),
        view_keys=("view0",),
        raw_frames=5,
        num_chunks=2,
        future_latent_frames_per_chunk=2,
    )
    clean_actions = torch.randn(2, 4, 2)
    outputs = model._forward_parallel_teacher_forcing(
        encoded=encoded,
        clean_actions=clean_actions,
        dof_mask=torch.ones_like(clean_actions, dtype=torch.bool),
        view_ids=torch.zeros(2, 1, dtype=torch.long),
        text_context=None,
        generator=torch.Generator().manual_seed(97),
    )

    assert core.forward_calls == 1
    assert core.last_actions.shape[0] == 4
    # repeat_interleave layout: adjacent candidates share clean Action context
    # and the same A0/A1 sigma, but receive independent noisy Action states.
    assert torch.equal(core.last_actions[0, :2], core.last_actions[1, :2])
    assert torch.equal(core.last_actions[2, :2], core.last_actions[3, :2])
    assert torch.equal(core.last_action_timestep[0], core.last_action_timestep[1])
    assert not torch.equal(core.last_actions[0, 2:4], core.last_actions[1, 2:4])
    assert outputs["action_xm_best_of_k"].item() == 2.0
    assert outputs["action_xm_improvement"].item() >= 0.0
    assert 0.0 <= outputs["action_xm_nonzero_winner_fraction"].item() <= 1.0

    outputs["total_loss"].backward()
    assert core.weight.grad is not None
    assert torch.isfinite(core.weight.grad)


def test_action_soar_off_is_an_exact_forward_and_rng_noop():
    common = dict(
        num_interleave_chunks=2,
        video_frames_per_chunk=2,
        action_steps_per_chunk=2,
        vae_temporal_stride=1,
        video_flow={"shift": 1.0, "train_timesteps": 1000},
        action_flow={
            "shift": 1.0,
            "train_timesteps": 1000,
            "inference_steps": 8,
        },
        action_loss_weight=1.0,
        video_loss_weight=1.0,
        ar_loss_scale=2.0,
    )
    baseline_core, baseline_model, kwargs = _toy_parallel_training_inputs(
        SimpleNamespace(**common)
    )
    off_core, off_model, _ = _toy_parallel_training_inputs(
        SimpleNamespace(action_soar_mode="off", **common)
    )
    # Use identical data and generators; explicit ``off`` must neither consume
    # another random number nor execute a second core pass.
    off_kwargs = dict(kwargs)
    off_kwargs["encoded"] = kwargs["encoded"]
    off_kwargs["clean_actions"] = kwargs["clean_actions"]
    off_kwargs["dof_mask"] = kwargs["dof_mask"]
    base_generator = torch.Generator().manual_seed(101)
    off_generator = torch.Generator().manual_seed(101)
    baseline = baseline_model._forward_parallel_teacher_forcing(
        **kwargs, generator=base_generator, global_step=5000
    )
    disabled = off_model._forward_parallel_teacher_forcing(
        **off_kwargs, generator=off_generator, global_step=5000
    )
    assert baseline_core.forward_calls == 1
    assert off_core.forward_calls == 1
    assert torch.equal(baseline["total_loss"], disabled["total_loss"])
    assert torch.equal(
        torch.rand(8, generator=base_generator),
        torch.rand(8, generator=off_generator),
    )
    assert disabled["action_soar_active"].item() == 0.0


def test_action_soar_full_runs_correction_with_shared_prefix_contract():
    config = SimpleNamespace(
        num_interleave_chunks=2,
        video_frames_per_chunk=2,
        action_steps_per_chunk=2,
        vae_temporal_stride=1,
        video_flow={"shift": 1.0, "train_timesteps": 1000},
        action_flow={
            "shift": 1.0,
            "train_timesteps": 1000,
            "inference_steps": 8,
        },
        action_loss_weight=1.0,
        video_loss_weight=1.0,
        ar_loss_scale=2.0,
        action_soar_mode="full",
        action_soar_every_n_steps=4,
        action_soar_correction_weight=0.2,
        action_soar_warmup_steps=0,
        action_soar_ramp_steps=0,
        action_soar_min_aux_sigma=0.05,
        action_soar_apply_stages=("a0", "a1"),
    )
    core, model, kwargs = _toy_parallel_training_inputs(config)
    outputs = model._forward_parallel_teacher_forcing(
        **kwargs,
        generator=torch.Generator().manual_seed(113),
        global_step=1,
    )
    assert core.forward_calls == 2
    assert outputs["action_soar_active"].item() == 1.0
    assert outputs["action_soar_weight"].item() == pytest.approx(0.2)
    assert outputs["action_soar_correction_loss"].item() > 0.0
    assert outputs["action_soar_rollout_rms"].item() >= 0.0
    # Clean A0/A1 slots are identical across base and correction passes; only
    # the noisy Action roles are replaced by SOAR auxiliary states.
    assert torch.equal(core.action_history[0][:, :2], core.action_history[1][:, :2])
    assert torch.equal(core.action_history[0][:, 4:6], core.action_history[1][:, 4:6])
    outputs["total_loss"].backward()
    assert core.weight.grad is not None
    assert torch.isfinite(core.weight.grad)


def test_action_soar_light_schedule_is_deterministic_and_ramped():
    config = SimpleNamespace(
        action_soar_mode="light",
        action_soar_every_n_steps=4,
        action_soar_correction_weight=0.2,
        action_soar_warmup_steps=1000,
        action_soar_ramp_steps=4000,
    )
    assert _scheduled_action_soar_weight(config, global_step=1000, training=True) == 0.0
    assert _scheduled_action_soar_weight(config, global_step=1001, training=True) == 0.0
    assert _scheduled_action_soar_weight(
        config, global_step=2000, training=True
    ) == pytest.approx(0.05)
    assert _scheduled_action_soar_weight(
        config, global_step=5000, training=True
    ) == pytest.approx(0.2)
    assert _scheduled_action_soar_weight(config, global_step=5001, training=True) == 0.0
