"""Numerical regression for fused forward + input/weight gradients."""
import os
import pytest
import torch
from wall_x.model.core.ops import compiled
from wall_x.model.core.ops.norm import _rmsnorm_fallback
from wall_x.model.vga.mot.pointwise import (
    gated_residual,
    residual,
    modulated_norm,
    gated_residual_layer_norm,
    residual_modulated_norm,
    gated_residual_modulated_norm,
)

CUDA = os.environ.get('WALLX_TEST_CUDA') == '1'

@pytest.mark.parametrize('device,dtype', [('cpu',torch.float32),pytest.param('cuda',torch.float32,marks=pytest.mark.skipif(not CUDA,reason='explicit idle GPU test')),pytest.param('cuda',torch.bfloat16,marks=pytest.mark.skipif(not CUDA,reason='explicit idle GPU test'))])
@pytest.mark.parametrize('operation', ['rms','gate','norm'])
def test_forward_and_gradients(device,dtype,operation,monkeypatch):
    torch.manual_seed(23)
    shape=(2,31,128)
    values=[torch.randn(shape,device=device,dtype=dtype),torch.randn(128,device=device,dtype=dtype)] if operation=='rms' else [torch.randn(shape,device=device,dtype=dtype),torch.randn((2,1,128),device=device,dtype=dtype),torch.randn(shape,device=device,dtype=dtype)]
    upstream=torch.randn(shape,device=device,dtype=dtype)
    norm=torch.nn.LayerNorm(128,elementwise_affine=False,eps=1e-6).to(device)
    def compute(enabled):
        monkeypatch.setattr(compiled,'ENABLED',enabled)
        args=[x.detach().clone().requires_grad_(True) for x in values]
        if operation=='rms':out=_rmsnorm_fallback(*args,1e-6,False)
        elif operation=='gate':out=gated_residual(args[0],args[1],args[2])
        else:out=modulated_norm(args[0],norm,args[1],args[2])
        gradients=torch.autograd.grad(out,args,upstream)
        return out.detach(),gradients
    expected,eg=compute(False);actual,ag=compute(True)
    tol=dict(rtol=0.02,atol=0.02) if dtype==torch.bfloat16 else dict(rtol=3e-5,atol=3e-5)
    torch.testing.assert_close(actual,expected,**tol)
    for a,e in zip(ag,eg):torch.testing.assert_close(a,e,**tol)


@pytest.mark.skipif(not CUDA,reason='explicit idle GPU test')
@pytest.mark.parametrize('shape',[(2,128,3,8,8),(2,128,8,8)])
def test_vae_channel_first_matches_layout_conversion(shape,monkeypatch):
    from wall_x.model.vga.modeling.wan_vae import RMS_norm
    torch.manual_seed(7)
    module=RMS_norm(128,images=len(shape)==4).cuda().to(torch.bfloat16)
    x=torch.randn(shape,device='cuda',dtype=torch.bfloat16)
    monkeypatch.setattr(compiled,'ENABLED',False);expected=module(x)
    monkeypatch.setattr(compiled,'ENABLED',True);actual=module(x)
    torch.testing.assert_close(actual,expected,rtol=0.01,atol=0.01)


@pytest.mark.skipif(not CUDA,reason='explicit idle GPU test')
def test_fusion_preserves_checkpoint_early_stop_control_flow(monkeypatch):
    from torch.utils.checkpoint import checkpoint
    monkeypatch.setattr(compiled,'ENABLED',True)
    torch.manual_seed(19)
    values=[torch.randn(2,17,1536,device='cuda',dtype=torch.bfloat16) for _ in range(3)]
    def block(x,g,v):
        y=gated_residual(x,g,v)
        return gated_residual(y,g,y.sin()).square()
    def run(recompute):
        args=[x.detach().clone().requires_grad_() for x in values]
        out=checkpoint(block,*args,use_reentrant=False) if recompute else block(*args)
        return out.detach(),torch.autograd.grad(out.sum(),args)
    ref,ref_grad=run(False);actual,actual_grad=run(True)
    torch.testing.assert_close(actual,ref,rtol=0,atol=0)
    for a,b in zip(actual_grad,ref_grad):torch.testing.assert_close(a,b,rtol=0,atol=0)


@pytest.mark.skipif(not CUDA,reason='explicit idle GPU test')
def test_vae_fusion_handles_image_video_singletons_and_layouts(monkeypatch):
    from wall_x.model.vga.modeling.wan_vae import _channel_first_rms
    import itertools
    monkeypatch.setattr(compiled,'ENABLED',True)
    with torch.no_grad():
        for ndim,batch,dtype,channels_last in itertools.product([4,5],[1,2],[torch.bfloat16,torch.float32],[False,True]):
            shape=(batch,32,5,7) if ndim==4 else (batch,32,4,5,7)
            x=torch.randn(shape,device='cuda',dtype=dtype)
            if channels_last:x=x.contiguous(memory_format=torch.channels_last if ndim==4 else torch.channels_last_3d)
            w=torch.randn(32,device='cuda',dtype=dtype)
            actual=_channel_first_rms(x,w,1e-5)
            xf=x.float();expected=(xf*torch.rsqrt(xf.square().mean(1,keepdim=True)+1e-5)*w.reshape((1,32)+(1,)*(ndim-2))).to(dtype)
            torch.testing.assert_close(actual,expected,rtol=0.01,atol=0.01)


@pytest.mark.skipif(not CUDA, reason='explicit idle GPU test')
def test_checkpoint_with_interleaved_dynamic_shape_specializations(monkeypatch):
    from torch.utils.checkpoint import checkpoint
    monkeypatch.setattr(compiled, 'ENABLED', True)
    torch.manual_seed(51)
    norm = torch.nn.LayerNorm(128, elementwise_affine=False, eps=1e-6).cuda()
    def block(x, shift, scale):
        y = modulated_norm(x, norm, shift, scale)
        return gated_residual(x, scale, y).sin()
    # Live checkpoint graphs coexist with no-grad and different batch/sequence
    # specializations before their backward executes, as in MoT K selection.
    for iteration in range(3):
        pending = []
        for batch, seq in [(1, 8), (2, 8), (2, 17), (4, 17), (2, 8)]:
            args = [torch.randn(batch, seq, 128, device='cuda', dtype=torch.bfloat16).requires_grad_(),
                    torch.randn(batch, 1, 128, device='cuda', dtype=torch.bfloat16).requires_grad_(),
                    torch.randn(batch, 1, 128, device='cuda', dtype=torch.bfloat16).requires_grad_()]
            reference = [x.detach().clone().requires_grad_() for x in args]
            expected = block(*reference)
            out = checkpoint(block, *args, use_reentrant=False)
            with torch.no_grad():
                block(*args)
            pending.append((args, reference, out, expected))
        for args, reference, out, expected in reversed(pending):
            actual_grad = torch.autograd.grad(out.sum(), args)
            expected_grad = torch.autograd.grad(expected.sum(), reference)
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
            for a, b in zip(actual_grad, expected_grad):
                torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.skipif(not CUDA, reason='explicit idle GPU test')
def test_other_thread_compilation_flag_cannot_change_checkpoint_graph(monkeypatch):
    import threading
    from torch.utils.checkpoint import checkpoint
    monkeypatch.setattr(compiled, 'ENABLED', True)
    values = [torch.randn(2, 17, 128, device='cuda', dtype=torch.bfloat16, requires_grad=True),
              torch.randn(128, device='cuda', dtype=torch.bfloat16, requires_grad=True)]
    def block(x, weight):return _rmsnorm_fallback(x, weight, 1e-6, False).sin()
    # Warm both compiled forward/backward before modeling the concurrent
    # compiler flag. No tracing occurs on this main thread during the test.
    torch.autograd.grad(block(*values).sum(), values)
    out = checkpoint(block, *values, use_reentrant=False)
    entered, release = threading.Event(), threading.Event()
    def other_compiler():
        old = torch.compiler._is_compiling_flag
        try:
            torch.compiler._is_compiling_flag = True
            entered.set()
            assert release.wait(30)
        finally:torch.compiler._is_compiling_flag = old
    worker = threading.Thread(target=other_compiler)
    worker.start()
    try:
        assert entered.wait(10)
        gradients = torch.autograd.grad(out.sum(), values)
        assert all(torch.isfinite(g).all() for g in gradients)
    finally:
        release.set()
        worker.join()


@pytest.mark.skipif(not CUDA, reason='explicit idle GPU test')
def test_tiny_v4_joint_forward_backward_with_fusion_and_checkpoint(monkeypatch):
    import importlib.util
    from pathlib import Path
    from transformers import AutoTokenizer
    from wall_x.model.vga.mot.forward import mot_wan_forward
    spec = importlib.util.spec_from_file_location('fusion_v4_helpers', Path(__file__).with_name('test_mot_text_tower_v4.py'))
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    tokenizer_path = Path(os.environ.get('WALLX_QWEN_TOKENIZER', 'models/Qwen3-1.7B'))
    if not (tokenizer_path / 'tokenizer.json').is_file():
        pytest.skip('local Qwen3 tokenizer is required for the tiny v4 integration')
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    monkeypatch.setattr(compiled, 'ENABLED', True)
    dit, action = (m.cuda() for m in helpers.V2._video_towers())
    text = helpers.tower(tokenizer).cuda()
    for batch, frames in [(1, 5), (2, 9), (2, 5)]:
        args = dict(latents=torch.randn(batch, 8, frames, 4, 4, device='cuda'),
                    timestep=torch.full((batch,), 500., device='cuda'),
                    context=torch.randn(batch, 6, 32, device='cuda'),
                    action_tokens=torch.randn(batch, 32, 20, device='cuda'),
                    action_timestep=torch.full((batch,), 500., device='cuda'),
                    action_text_context=torch.randn(batch, 6, 32, device='cuda'),
                    video_attention_mask_mode='first_frame_causal', action_video_kv_window='full_window',
                    main_video_temporal_position_ids=torch.arange(frames, device='cuda'))
        gradients = []
        for recompute, count in [(False, None), (True, None), (True, 1)]:
            dit.gradient_checkpoint_num_layers = count
            state = text.serving_state(['pick up cup'] * batch, num_video_tokens=frames * 4,
                                       device=torch.device('cuda'), global_step=100)
            for m in (dit, action, text):m.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = mot_wan_forward(dit, action, **args, text_tower=text, text_state=state,
                                      use_gradient_checkpointing=recompute)
                loss = out['action_output'].float().square().mean() + out['video_output'].float().square().mean()
            loss.backward()
            gradients.append([p.grad.detach().clone() for m in (dit, action, text) for p in m.parameters() if p.grad is not None])
            assert torch.isfinite(loss)
        for candidate in gradients[1:]:
            assert len(gradients[0]) == len(candidate)
            for a, b in zip(gradients[0], candidate):torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_partial_checkpoint_budget_and_wan_strategy_hook():
    from types import SimpleNamespace
    from wall_x.model.vga.modeling.modeling_wan_act import WanTrainingModule
    from wall_x.model.vga.mot.forward import _checkpoint_layer_enabled
    dit = SimpleNamespace(blocks=[None] * 4)
    model = SimpleNamespace(model_config=SimpleNamespace(mot_enabled=True), pipe=SimpleNamespace(dit=dit))
    for count, expected in [(None, [True]*4), (2, [True, True, False, False]), (0, [False]*4), (9, [True]*4), (-1, [False]*4)]:
        WanTrainingModule.gradient_checkpointing_enable(model, num_layers=count)
        assert model.use_gradient_checkpointing and model.pipe.use_gradient_checkpointing
        assert [_checkpoint_layer_enabled(dit, i, True) for i in range(4)] == expected
        assert not any(_checkpoint_layer_enabled(dit, i, False) for i in range(4))


def test_residual_norm_fusion_cpu_forward_and_backward():
    torch.manual_seed(71)
    norm = torch.nn.LayerNorm(16, elementwise_affine=False, eps=1e-6)
    x = torch.randn(2, 5, 16, requires_grad=True)
    gate = torch.randn(2, 1, 16, requires_grad=True)
    shift = torch.randn(2, 1, 16, requires_grad=True)
    scale = torch.randn(2, 1, 16, requires_grad=True)
    value = torch.randn(2, 5, 16, requires_grad=True)

    expected_x = x.float() + gate * value.float()
    expected_norm = norm(expected_x)
    actual_x, actual_norm = gated_residual_layer_norm(x, gate, value, norm)
    torch.testing.assert_close(actual_x, expected_x)
    torch.testing.assert_close(actual_norm, expected_norm)

    expected_mod = modulated_norm(expected_x, norm, shift, scale)
    expected_res_mod = modulated_norm(x.float() + value.float(), norm, shift, scale)
    _, actual_mod = residual_modulated_norm(x, value, norm, shift, scale)
    torch.testing.assert_close(actual_mod, expected_res_mod)
    _, actual_gated_mod = gated_residual_modulated_norm(x, gate, value, norm, shift, scale)
    torch.testing.assert_close(actual_gated_mod, expected_mod)

    grads = torch.autograd.grad(
        (actual_x.sum() + actual_norm.sum() + actual_mod.sum() + actual_gated_mod.sum()),
        (x, gate, value, shift, scale),
    )
    expected_grads = torch.autograd.grad(
        (expected_x.sum() + expected_norm.sum() + expected_mod.sum() + expected_res_mod.sum()),
        (x, gate, value, shift, scale),
    )
    for actual, expected in zip(grads, expected_grads):
        torch.testing.assert_close(actual, expected)
