"""Forward-local RoPE: exact output/loss/gradient/RNG and GC lifetime checks.

Small real VAP blocks and real flow-matching losses; no external checkpoints
or dataset access. CUDA cases include BF16 autocast and compiled FlexAttention.
"""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import os
import torch
from torch import nn

from wall_x.model.vap.runtime import rope as base_rope
from wall_x.model.vap.runtime.model import VAPTokenModel as RuntimeVAPTokenModel
from wall_x.model.vap.runtime.layout import InterleaveLayout, ParallelTeacherForcingLayout
from wall_x.model.vap.runtime.wan_bridge import EncodedVideoSequence, EncodedFirstFrameMemory
from wall_x.model.vap.forward_rope import ForwardRoPECache, rope_forward_cache_enabled
from wall_x.model.vap.model import VAPTokenModel
from wall_x.model.vap.text import JointTextProjector


def core(backend="sdpa", layers=3, model_class=VAPTokenModel, runtime_class=RuntimeVAPTokenModel):
    net = model_class.from_existing(runtime_class(
        video_dim=8, action_dim=6, action_input_dim=4, video_output_dim=8,
        num_layers=layers, num_heads=1, head_dim=128,
        video_ffn_dim=16, action_ffn_dim=12, num_chunks=2,
        rope_axes_dim=(8, 36, 42, 42), frequency_dim=8,
        attention_backend=backend,
    ))
    net.text_input_projector = JointTextProjector(6, 8)
    nn.init.normal_(net.action_head.head.weight, std=0.1)
    return net


def inputs(robust=True, text_len=7, device="cpu"):
    layout = (InterleaveLayout(2, 3, 2, 2) if robust is None
              else ParallelTeacherForcingLayout(2, 3, 2, 2, robust))
    return dict(
        video_tokens=torch.randn(2, layout.num_video_tokens, 8, device=device),
        noisy_actions=torch.randn(2, layout.num_action_tokens, 4, device=device),
        video_timestep=torch.ones(2, device=device),
        action_timestep=torch.full((2,), 0.5, device=device),
        video_position_ids=torch.randint(-96, 16, (2, layout.num_video_tokens, 4), device=device),
        # Exercise the production A0/A1 clean/noisy expansion from base IDs.
        video_camera_ids=torch.zeros(2, layout.num_video_tokens, dtype=torch.long, device=device),
        condition_video_tokens=layout.condition_video_tokens,
        text_context=torch.randn(2, text_len, 6, device=device),
        text_valid_mask=torch.arange(text_len, device=device)[None, :] < torch.tensor([[2], [text_len]], device=device),
        memory_prefix_valid=torch.tensor([[1, 0], [1, 1]], dtype=torch.bool, device=device),
        layout=layout,
    )


def gradients(model):
    return {n: None if p.grad is None else p.grad.detach().clone()
            for n, p in model.named_parameters()}


def assert_exact(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for name in a:
            if a[name] is None:
                assert b[name] is None, name
            else:
                torch.testing.assert_close(a[name], b[name], rtol=0, atol=0, msg=name)
    else:
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("robust", [None, False, True])
@pytest.mark.parametrize("gc_layers", [0, 2])
@pytest.mark.parametrize("bf16", [False, True])
def test_cpu_exact_forward_loss_grad_rng(monkeypatch, robust, gc_layers, bf16):
    compare_forward(monkeypatch, "cpu", "sdpa", robust, gc_layers, bf16)


def compare_forward(monkeypatch, device, backend, robust, gc_layers, bf16):
    torch.set_num_threads(1)
    torch.manual_seed(184)
    net = core(backend).to(device)
    if gc_layers:
        net.gradient_checkpointing_enable(gc_layers)
    other = deepcopy(net)
    data = inputs(robust, text_len=160 if backend == "flex_attention" else 7, device=device)
    results = []
    for enabled, model in (("0", net), ("1", other)):
        monkeypatch.setenv("VAP_ROPE_FORWARD_CACHE", enabled)
        # Also test input gradients, not only trainable weights.
        batch = {k: v.detach().clone().requires_grad_(True)
                 if k in {"video_tokens", "noisy_actions", "text_context"} else v
                 for k, v in data.items()}
        rng_before = torch.get_rng_state().clone()
        with patch.object(base_rope, "rope_cos_sin_4d", wraps=base_rope.rope_cos_sin_4d) as build:
            with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                out = model(**batch)
                loss = out.video_velocity.float().square().mean() + out.action_velocity.float().square().mean()
            assert build.call_count == (3 if enabled == "1" else 9)
            loss.backward()
            assert build.call_count == (3 if enabled == "1" else 3 * (3 + gc_layers))
        assert torch.equal(rng_before, torch.get_rng_state())
        results.append(dict(
            video=out.video_velocity, action=out.action_velocity,
            video_hidden=out.video_hidden, action_hidden=out.action_hidden, loss=loss,
            **{"input_" + k: batch[k].grad for k in ("video_tokens", "noisy_actions", "text_context")},
            **gradients(model),
        ))
    assert_exact(results[0], results[1])
    assert_exact(net.state_dict(), other.state_dict())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("backend", ["sdpa", "flex_attention"])
@pytest.mark.parametrize("gc_layers", [0, 2])
@pytest.mark.parametrize("bf16", [False, True])
def test_cuda_exact_forward_loss_grad(monkeypatch, backend, gc_layers, bf16):
    compare_forward(monkeypatch, "cuda", backend, True, gc_layers, bf16)


@pytest.mark.skipif(os.environ.get("TORCH_COMPILE_DISABLE") == "1", reason="FlexAttention requires torch.compile")
def test_multiple_inflight_batches_different_lengths_and_coordinates(monkeypatch):
    torch.manual_seed(185)
    net = core()
    net.gradient_checkpointing_enable(2)
    other = deepcopy(net)
    batches = [inputs(text_len=7), inputs(text_len=4)]
    results = []
    for enabled, model in (("0", net), ("1", other)):
        monkeypatch.setenv("VAP_ROPE_FORWARD_CACHE", enabled)
        with patch.object(base_rope, "rope_cos_sin_4d", wraps=base_rope.rope_cos_sin_4d) as build:
            outputs = [model(**data) for data in batches]
            for out in reversed(outputs):
                (out.video_velocity.square().mean() + out.action_velocity.square().mean()).backward()
            if enabled == "1":
                assert build.call_count == 6  # No cross-batch or GC rebuild.
        results.append(gradients(model))
    assert_exact(*results)


@pytest.mark.parametrize("device,bf16", [("cpu", False), ("cpu", True), ("cuda", True)])
def test_real_flow_losses_robust_a0_history_and_rng(monkeypatch, device, bf16):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from wall_x.model.vap.training import VAPTrainingModel

    torch.manual_seed(186)
    cfg = SimpleNamespace(
        first_frame_memory_enabled=True, first_frame_memory_grid=(1, 1),
        first_frame_memory_position_mode="relative_age",
        first_frame_memory_injection_mode="prefix_self_attention",
        num_interleave_chunks=2, video_frames_per_chunk=2, action_steps_per_chunk=2,
        vae_temporal_stride=1, video_flow={"shift": 1., "train_timesteps": 1000},
        action_flow={"shift": 1., "train_timesteps": 1000},
        action_loss_weight=1., video_loss_weight=1., ar_loss_scale=2.,
        action_xm_best_of_k=1, action_soar_mode="off", robust_a0=True,
        action_loss_dimension_weights=[2., 2., 1., 1.],
        action_loss_dimension_weight_normalization="weighted_mean",
        action_prefix_noise_enabled=True, action_prefix_noise_probability=.5,
        action_prefix_noise_std=.02, action_prefix_noise_warmup_steps=0,
        action_prefix_noise_exclude_dims=(),
    )
    net = core()
    net.video_patch_embedding = nn.Conv3d(8, 8, 1)
    net.video_patch_size = (1, 1, 1)
    net._v2_text_valid_mask = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool, device=device)
    net.gradient_checkpointing_enable(2)
    model = VAPTrainingModel(vae=nn.Identity(), core=net, config=cfg, torch_dtype=torch.float32).to(device)
    models = [model, deepcopy(model)]
    actions = torch.randn(2, 4, 4, device=device)
    batch = dict(
        encoded=EncodedVideoSequence(torch.randn(2, 1, 8, 5, 1, 1, device=device), ("view1",), 5, 2, 2),
        first_frame_memory=EncodedFirstFrameMemory(
            torch.randn(2, 1, 8, 4, 1, 1, device=device), ("view1",),
            torch.tensor([[0, 0, 0, 0], [100, 0, 64, 32]], device=device),
            torch.tensor([[1, 0, 0, 0], [1, 0, 1, 1]], dtype=torch.bool, device=device),
        ),
        clean_actions=actions, dof_mask=torch.ones_like(actions, dtype=torch.bool),
        view_ids=torch.zeros(2, 1, dtype=torch.long, device=device),
        text_context=torch.randn(2, 3, 6, device=device),
    )
    results, rngs = [], []
    monkeypatch.setenv("VAP_OUTPUT_METRICS", "minimal")
    for index, current in enumerate(models):
        monkeypatch.setenv("VAP_ROPE_FORWARD_CACHE", str(index))
        generator = torch.Generator(device=device).manual_seed(509)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
            out = current._forward_parallel_teacher_forcing(**batch, generator=generator, global_step=1200)
        out["total_loss"].backward()
        results.append(dict(**out, **gradients(current)))
        rngs.append(generator.get_state())
    assert_exact(*results)
    assert_exact(*rngs)


def test_default_off_and_invalid_switch(monkeypatch):
    monkeypatch.delenv("VAP_ROPE_FORWARD_CACHE", raising=False)
    assert not rope_forward_cache_enabled()
    model = core()
    with patch("wall_x.model.vap.model.ForwardRoPECache", side_effect=AssertionError("must not build")):
        model(**inputs())
    for value in ("1", "true", "on"):
        monkeypatch.setenv("VAP_ROPE_FORWARD_CACHE", value)
        assert rope_forward_cache_enabled()
    monkeypatch.setenv("VAP_ROPE_FORWARD_CACHE", "auto")
    with pytest.raises(ValueError, match="VAP_ROPE_FORWARD_CACHE"):
        model(**inputs())


def test_dtype_binding_and_misuse_guards():
    ids = torch.zeros(2, 3, 4)
    cache = ForwardRoPECache(text=ids, video=ids, action=ids, head_dim=128, axes_dim=(8, 36, 42, 42))
    q = torch.randn(2, 3, 1, 128, dtype=torch.bfloat16)
    phase = cache.for_stream("text", q, q, ids)
    assert phase.cos.dtype == torch.float32 and not phase.cos.requires_grad
    assert cache.for_stream("text", q, q, ids) is phase
    assert cache.for_stream("text", q.float(), q.float(), ids) is phase
    with pytest.raises(ValueError, match="different position"):
        cache.for_stream("text", q, q, ids.clone())
    with pytest.raises(ValueError, match="matching Q/K"):
        cache.for_stream("text", q, q.float(), ids)


def test_legacy_vap_does_not_read_switch(monkeypatch):
    # The opt-in is VAP-only; VAP has no new config/state-dict contract.
    monkeypatch.setenv("VAP_ROPE_FORWARD_CACHE", "invalid")
    model = RuntimeVAPTokenModel(
        video_dim=8, action_dim=6, action_input_dim=4, video_output_dim=8,
        num_layers=1, num_heads=1, head_dim=128, video_ffn_dim=16,
        action_ffn_dim=12, num_chunks=2, frequency_dim=8,
    )
    batch = inputs(robust=None)
    batch.pop("text_valid_mask")
    batch.pop("memory_prefix_valid")
    batch["text_context"] = None
    model(**batch)


def test_against_deployed_baseline_snapshot(monkeypatch):
    """Deployment gate: old remote implementation versus both switch states."""
    import importlib
    import os
    import sys
    from types import ModuleType
    reference = os.environ.get("VAP_ROPE_REFERENCE_DIR")
    if not reference:
        pytest.skip("optional pre-deployment source snapshot not supplied")
    reference_root = os.path.abspath(reference)
    snapshot = ModuleType("wall_x.model.vapv2")
    snapshot.__path__ = [reference_root]
    snapshot.__package__ = snapshot.__name__
    monkeypatch.setitem(sys.modules, snapshot.__name__, snapshot)
    runtime = ModuleType("wall_x.model.vapv2.runtime")
    runtime.__path__ = [os.path.join(reference_root, "runtime")]
    runtime.__package__ = runtime.__name__
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
    # One import tree: absolute and relative old imports must share layout classes.
    reference_model = importlib.import_module("wall_x.model.vapv2.model")
    ref_cls = reference_model.VAPv2TokenModel
    reference_runtime = importlib.import_module("wall_x.model.vapv2.runtime.model")
    runtime_cls = reference_runtime.VAPTokenModel
    reference_layout = importlib.import_module("wall_x.model.vapv2.runtime.layout")
    assert reference_model.ParallelTeacherForcingLayout is reference_layout.ParallelTeacherForcingLayout
    torch.manual_seed(190)
    old = core(model_class=ref_cls, runtime_class=runtime_cls)
    data = inputs(True)
    old_data = dict(data)
    old_data["layout"] = reference_layout.ParallelTeacherForcingLayout(2, 3, 2, 2, True)
    monkeypatch.delenv("VAP_ROPE_FORWARD_CACHE", raising=False)
    before = old(**old_data)
    loss = before.video_velocity.square().mean() + before.action_velocity.square().mean()
    loss.backward()
    for value in ("0", "1"):
        new = core()
        new.load_state_dict(old.state_dict(), strict=True)
        monkeypatch.setenv("VAP_ROPE_FORWARD_CACHE", value)
        after = new(**data)
        new_loss = after.video_velocity.square().mean() + after.action_velocity.square().mean()
        new_loss.backward()
        assert_exact(loss, new_loss)
        assert_exact(before.video_velocity, after.video_velocity)
        assert_exact(before.action_velocity, after.action_velocity)
        assert_exact(gradients(old), gradients(new))


@pytest.mark.parametrize("fp32_cache", [0, 1])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA FSDP2 required")
def test_fsdp2_bf16_boundaries_exact(monkeypatch, tmp_path, fp32_cache):
    """One-rank wrapping smoke test, not a multi-node communication benchmark."""
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy

    assert not dist.is_initialized()
    dist.init_process_group("nccl", init_method=(tmp_path / "rdzv").as_uri(), rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cuda", (1,))
        monkeypatch.setenv("VAP_ROPE_FP32_CACHE", str(fp32_cache))
        # Match the J strategy: do not recast position IDs at block boundaries.
        mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16,
                                  cast_forward_inputs=False)
        torch.manual_seed(191)
        net = core().cuda()
        net.gradient_checkpointing_enable(2)
        models = [net, deepcopy(net)]
        data = inputs(device="cuda")
        results = []
        for enabled, model in enumerate(models):
            monkeypatch.setenv("VAP_ROPE_FORWARD_CACHE", str(enabled))
            for block in model.blocks:
                fully_shard(block, mesh=mesh, mp_policy=mp, reshard_after_forward=False)
            fully_shard(model, mesh=mesh, mp_policy=mp, reshard_after_forward=False)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(**data)
                loss = out.video_velocity.float().square().mean() + out.action_velocity.float().square().mean()
            loss.backward()
            grads = {n: None if p.grad is None else p.grad.to_local().clone()
                     for n, p in model.named_parameters()}
            results.append(dict(loss=loss, video=out.video_velocity, action=out.action_velocity, **grads))
        assert_exact(*results)
    finally:
        dist.destroy_process_group()
