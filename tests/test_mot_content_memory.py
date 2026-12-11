"""Base-only content memory: math, masks, train/cache/serve and gradients."""
import dataclasses
import os
from pathlib import Path

import pytest
import torch

from wall_x.model.vga.mot.content_memory import content_memory_attention, ContentKVCache
from wall_x.model.vga.mot.action_tower import ActionTower
from wall_x.model.vga.modeling.wan_dit import WanModel
from wall_x.model.vga.mot.rolling_context import encode_contexts, read_contexts
from wall_x.model.vga.mot.forward import (
    mot_wan_forward, mot_prefill_video_tokens_and_editor_cache as mot_video_prefill,
    mot_action_only_forward,
)
from wall_x.model.vga.mot.inference import mot_video_denoising_step, mot_action_denoising_step


def reference(qc, ql, ka, va, km, vm, heads, mask):
    def h(x):
        return x.reshape(x.shape[0], x.shape[1], heads, -1).transpose(1, 2)
    qc, ql, ka, va, km, vm = map(h, (qc, ql, ka, va, km, vm))
    s = torch.cat((qc @ km.transpose(-1, -2), ql @ ka.transpose(-1, -2)), -1)
    s = (s * qc.shape[-1] ** -.5).masked_fill(~mask, -torch.inf)
    y = s.softmax(-1) @ torch.cat((vm, va), -2)
    return y.transpose(1, 2).flatten(2)


def test_joint_softmax_matches_explicit_reference_and_all_gradients():
    torch.manual_seed(7)
    values = [torch.randn(2, n, 16, dtype=torch.float64, requires_grad=True)
              for n in (6, 6, 6, 6, 9, 9)]
    mask = torch.rand(2, 1, 6, 15) > .3
    mask[..., 0] = True
    out = content_memory_attention(*values, num_heads=2, mask=mask)
    ref = reference(*values, 2, mask)
    torch.testing.assert_close(out, ref)
    probe = torch.randn_like(out)
    g1 = torch.autograd.grad((out * probe).sum(), values, retain_graph=True)
    g2 = torch.autograd.grad((ref * probe).sum(), values)
    for a,b in zip(g1,g2): torch.testing.assert_close(a,b)


def fixture():
    torch.manual_seed(12)
    dit = WanModel(dim=64, in_dim=8, ffn_dim=128, out_dim=8, text_dim=32,
                   freq_dim=32, eps=1e-6, patch_size=(1,2,2), num_heads=2,
                   num_layers=2, has_image_input=False, enable_sp=False).eval()
    tower = ActionTower(hidden_dim=64, action_dim=20, ffn_dim=128, text_dim=32,
                        freq_dim=32, eps=1e-6, num_heads=2, attn_head_dim=32,
                        num_layers=2, obs_patch_dim=16, action_chunk_size=4,
                        has_cross_attn=False, rope_mode='content_memory', rope_unit_steps=2).eval()
    ctx = torch.randn(1, 3, 32)
    clips = torch.randn(2, 8, 3, 4, 4)
    def memory(clips=clips, shift=0):
        return encode_contexts(dit,tower,latents=clips,
            valid=torch.tensor([[False,True,True],[True,True,True]])[:clips.shape[0]],
            position_ids=torch.arange(8,11)[None].expand(clips.shape[0],-1)+shift,
            context=ctx.expand(clips.shape[0],-1,-1), chunk_size=4,
            steps_per_latent=2,action_rope_anchor=10,export_content_keys=True)
    video = dict(latents=torch.randn(1,8,5,4,4),timestep=torch.tensor([400.]),
                 context=ctx,main_video_temporal_position_ids=torch.arange(10,15),
                 video_attention_mask_mode='first_frame_causal')
    action = dict(action_tokens=torch.randn(1,8,20),action_timestep=torch.tensor([500.]),
                  action_text_context=ctx,action_video_kv_window='full_window',
                  action_memory=read_contexts(memory(),batch=1,plan_tokens=20),
                  action_chunk_causal=True)
    return dit,tower,video,action,memory,clips


def test_context_rebase_and_local_action_positions_ignore_call_number():
    dit,tower,video,action,memory,_=fixture()
    for (ka,va),(kb,vb) in zip(memory(shift=0).layers,memory(shift=12).layers):
        torch.testing.assert_close(ka,kb,rtol=0,atol=0)
        torch.testing.assert_close(va,vb,rtol=0,atol=0)
    args=dict(action_tokens=action['action_tokens'][:,:4],timestep=torch.tensor([1.]),
              context=video['context'],rope_time_anchor=10)
    for a,b in zip(tower.pre_forward(**args,noisy_position_offset=0)['freqs'],
                   tower.pre_forward(**args,noisy_position_offset=12)['freqs']):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    with pytest.raises(ValueError,match='planner requires'):
        memory().planner_inputs(torch.zeros(2,dtype=torch.long),20)


def test_joint_split_and_inference_match_and_export_does_not_change_video():
    dit,tower,video,action,memory,_=fixture()
    joint=mot_wan_forward(dit,tower,**video,**action)
    pre=mot_video_prefill(dit,tower,**video,action_video_kv_window='full_window')
    assert isinstance(pre['editor_cache'],ContentKVCache)
    split=mot_action_only_forward(dit,tower,editor_cache=pre['editor_cache'],
                                   action_rope_anchor=10,**action)
    torch.testing.assert_close(joint['action_output'],split['action_output'])
    v=mot_video_denoising_step(dit,**video,export_content_keys=True)
    old=mot_video_denoising_step(dit,**video)
    torch.testing.assert_close(v['video_output'],old['video_output'],rtol=0,atol=0)
    assert not torch.allclose(v['video_kv_cache'][0][0],old['video_kv_cache'][0][0])
    served=mot_action_denoising_step(dit,tower,video_kv_cache=v['video_kv_cache'],
                                    video_tokens_per_frame=4,action_rope_anchor=10,**action)
    torch.testing.assert_close(served['action_output'],joint['action_output'])
    with pytest.raises(ValueError,match='key mode'):
        mot_action_only_forward(dit,tower,editor_cache=list(pre['editor_cache']),action_rope_anchor=10,**action)
    with pytest.raises(ValueError,match='key mode'):
        mot_action_denoising_step(dit,tower,video_kv_cache=old['video_kv_cache'],
                                  video_tokens_per_frame=4,action_rope_anchor=10,**action)


def test_masks_candidates_context_sensitivity_and_chunk_serving_parity():
    dit,tower,video,action,memory,clips=fixture()
    pre=mot_video_prefill(dit,tower,**video,action_video_kv_window='full_window')
    def run(a,**extra):
        return mot_action_only_forward(dit,tower,editor_cache=pre['editor_cache'],
                action_rope_anchor=10,**a,**extra)['action_output']
    base=run(action)
    other=dict(action,action_tokens=action['action_tokens'].clone())
    other['action_tokens'][:,4:]+=9
    torch.testing.assert_close(base[:,:4],run(other)[:,:4],atol=1e-6,rtol=1e-5)
    changed=clips.clone();changed[1]+=5
    other=dict(action,action_memory=read_contexts(memory(clips=changed),batch=1,plan_tokens=20))
    out=run(other)
    torch.testing.assert_close(base[:,:4],out[:,:4],atol=1e-6,rtol=1e-5)
    assert not torch.allclose(base[:,4:],out[:,4:])
    candidates=dict(action,action_tokens=torch.stack((action['action_tokens'],action['action_tokens']+1),1))
    result=run(candidates,num_candidates=2)
    torch.testing.assert_close(base,result[:,0],atol=1e-6,rtol=1e-5)
    candidates['action_tokens'][:,1]+=8
    torch.testing.assert_close(result[:,0],run(candidates,num_candidates=2)[:,0],atol=1e-6,rtol=1e-5)
    mem=memory()
    for c in range(2):
        m=dataclasses.replace(mem,layers=tuple((k[c:c+1],v[c:c+1]) for k,v in mem.layers),
            layout=dataclasses.replace(mem.layout,observation_valid=mem.layout.observation_valid[c:c+1],
                observation_steps=mem.layout.observation_steps[c:c+1],
                action_steps=mem.layout.action_steps[c:c+1],action_valid=mem.layout.action_valid[c:c+1]))
        solo=dict(action,action_tokens=action['action_tokens'][:,c*4:c*4+4],
                  action_memory=read_contexts(m,batch=1,plan_tokens=20))
        for call_index in (0,1,3):
            torch.testing.assert_close(base[:,c*4:c*4+4],run(solo,noisy_action_position_offset=call_index*4),atol=1e-6,rtol=1e-5)


def test_video_and_action_receive_gradients_with_checkpointing():
    dit,tower,video,action,_,_=fixture()
    dit.train();tower.train()
    pre=mot_video_prefill(dit,tower,**video,action_video_kv_window='full_window',use_gradient_checkpointing=True)
    out=mot_action_only_forward(dit,tower,editor_cache=pre['editor_cache'],
        action_rope_anchor=10,**action,use_gradient_checkpointing=True)['action_output']
    out.square().mean().backward()
    for model in (dit,tower):
        grads=[p.grad for p in model.blocks[0].self_attn.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert sum(g.abs().sum() for g in grads)>0


@pytest.mark.parametrize('candidates',[1,10])
def test_real_rolling_training_loss_backward(candidates):
    from wall_x.model.vga.mot.loss import mot_training_loss
    from wall_x.model.vga.mot.scheduler_continuous import WanContinuousFlowMatchScheduler
    dit,tower,video,action,_,clips=fixture()
    dit.train();tower.train()
    rc=dict(num_chunks=2,chunk_size=4,steps_per_latent=2,action_rope_anchor=10,
        planner_latents=clips[:1],planner_valid=torch.ones(1,3,dtype=torch.bool),
        planner_position_ids=torch.arange(8,11)[None],
        context_latents=clips,context_valid=torch.tensor([[False,False,True],[True,True,True]]),
        context_position_ids=torch.arange(8,11)[None]+torch.tensor([[0],[2]]),
        dropped_fraction=torch.tensor(.5))
    loss,metrics=mot_training_loss(dit,tower,
        video_scheduler=WanContinuousFlowMatchScheduler(shift=3.),
        action_scheduler=WanContinuousFlowMatchScheduler(shift=1.),
        input_latents=video['latents'],context=video['context'],
        action=action['action_tokens'],action_chunk_size=4,
        main_video_temporal_position_ids=video['main_video_temporal_position_ids'],
        synchronous_denoising=True,action_chunk_causal=True,
        action_loss_noise_candidates=candidates,action_loss_noise_select='chunk',
        action_loss_time_weight='constant',video_loss_time_weight='constant',
        rolling_context_inputs=rc,use_gradient_checkpointing=True,
        proprio_add=torch.randn(1,2,64))
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in tower.parameters())
    assert torch.isfinite(metrics['loss_action'])




def test_existing_weights_load_strictly_without_new_parameters():
    _,tower,_,_,_,_=fixture()
    original=ActionTower(hidden_dim=64,action_dim=20,ffn_dim=128,text_dim=32,
        freq_dim=32,eps=1e-6,num_heads=2,attn_head_dim=32,num_layers=2,
        obs_patch_dim=16,action_chunk_size=4,has_cross_attn=False,
        rope_mode='video_lattice',rope_unit_steps=2)
    tower.load_state_dict(original.state_dict(),strict=True)
    assert tower.state_dict().keys()==original.state_dict().keys()


@pytest.mark.skipif(os.environ.get('MOT_CONTENT_CUDA_TEST')!='1',reason='explicit opt-in on shared GPUs')
def test_cuda_bf16_fused_reference_and_candidate_scale_backward():
    torch.manual_seed(13)
    # Production head geometry; a small explicit reference, then a larger
    # K=10 folded-query probe without ever constructing reference logits.
    for qlen,mlen in [(32,256),(1280,4440)]:
        xs=[torch.randn(1,n,24*128,device='cuda',dtype=torch.bfloat16,requires_grad=True)
            for n in (qlen,qlen,qlen,qlen,mlen,mlen)]
        mask=torch.ones(1,1,qlen,mlen+qlen,device='cuda',dtype=torch.bool)
        mask[...,32:48]=False
        out=content_memory_attention(*xs,num_heads=24,mask=mask)
        if qlen==32:
            ref=reference(*(x.float() for x in xs),24,mask)
            torch.testing.assert_close(out.float(),ref,atol=.012,rtol=.025)
        out.float().square().mean().backward()
        assert torch.isfinite(out).all()
        assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in xs)
