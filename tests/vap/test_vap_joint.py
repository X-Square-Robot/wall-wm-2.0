"""Causal, padding, history, RoPE and GC contracts for unified VAP."""
from copy import deepcopy
import pytest
import torch
from torch import nn
from wall_x.model.vap.runtime.model import VAPTokenModel
from wall_x.model.vap.runtime.layout import InterleaveLayout, ParallelTeacherForcingLayout
from wall_x.model.vap.model import VAPTokenModel
from wall_x.model.vap.text import JointTextProjector
from wall_x.model.vap.layout import JointConditionLayout, _structural_block_mask
from wall_x.model.vap.rope import text_position_ids


def core(layers=2, backend="sdpa", head_dim=8):
    base = VAPTokenModel(
        video_dim=8, action_dim=6, action_input_dim=4, video_output_dim=8,
        num_layers=layers, num_heads=1, head_dim=head_dim, video_ffn_dim=16,
        action_ffn_dim=12, num_chunks=2, rope_axes_dim=(head_dim // 4,) * 4,
        frequency_dim=8, attention_backend=backend,
    )
    result = VAPTokenModel.from_existing(base)
    result.text_input_projector = JointTextProjector(6,8)
    # Real Wan initializes this head; the tiny VAP fixture zeroes it by default.
    nn.init.normal_(result.action_head.head.weight, std=0.1)
    return result


def inputs(layout=None):
    if layout is None:
        layout = InterleaveLayout(2,3,2,2)
    return dict(
        video_tokens=torch.randn(2,layout.num_video_tokens,8),
        noisy_actions=torch.randn(2,layout.num_action_tokens,4),
        video_timestep=torch.ones(2),
        action_timestep=torch.full((2,),0.5),
        video_position_ids=torch.randint(-96,16,(2,layout.num_video_tokens,4)),
        action_position_ids=torch.randint(0,32,(2,layout.num_action_tokens,4)),
        video_camera_ids=torch.zeros(2,layout.num_video_tokens,dtype=torch.long),
        condition_video_tokens=layout.condition_video_tokens,
        text_context=torch.randn(2,4,6),
        text_valid_mask=torch.tensor([[1,1,0,0],[1,1,1,1]],dtype=torch.bool),
        memory_prefix_valid=torch.tensor([[1,0],[1,1]],dtype=torch.bool),
        layout=layout,
    )


@pytest.mark.parametrize("robust", [None,False,True])
def test_visibility_and_base_generated_submatrix(robust):
    base = InterleaveLayout(2,3,2,2) if robust is None else ParallelTeacherForcingLayout(2,3,2,2,robust)
    text = torch.tensor([[1,1,0],[1,1,1]],dtype=torch.bool)
    memory = torch.tensor([[1,0],[1,1]],dtype=torch.bool)
    joint = JointConditionLayout(base,text,memory)
    mask = joint.attention_mask()
    c=joint.condition_end
    assert not mask[:,:c,c:].any()  # no labels can enter condition state
    assert mask[:,c:,:2].all()  # every A/V branch can read text
    assert torch.equal(mask[:,c:,c:],base.attention_mask()[None,3:,3:].expand(2,-1,-1))
    assert mask[0,0,3] and mask[0,3,0]  # Text <-> valid Memory
    assert mask[0,0,5] and mask[0,5,0]  # Text <-> I
    for index in (2,4):  # invalid text and invalid Memory: diagonal only
        expected=torch.zeros(joint.sequence_length,dtype=torch.bool);expected[index]=True
        assert torch.equal(mask[0,:,index],expected)
        assert torch.equal(mask[0,index,:],expected)
    assert mask.any(-1).all()
    text.zero_();memory.zero_()
    assert torch.equal(joint.attention_mask(),mask)  # GC immutable snapshot


def test_text_rope_real_length_not_padding_and_no_av_mutation():
    valid=torch.tensor([[1,1,0,0],[1,1,1,1]],dtype=torch.bool)
    pos=text_position_ids(valid)
    assert pos[0,:,0].tolist()==[-2,-1,0,0]
    assert pos[1,:,0].tolist()==[-4,-3,-2,-1]
    assert not pos[...,1:].any()
    model=core()
    data=inputs()
    vp,ap=data["video_position_ids"].clone(),data["action_position_ids"].clone()
    seen=[]
    def capture(module,args,kwargs):
        seen.append((kwargs["video_position_ids"].clone(),kwargs["action_position_ids"].clone()))
    handle=model.blocks[0].attention.register_forward_pre_hook(capture,with_kwargs=True)
    model(**data)
    handle.remove()
    torch.testing.assert_close(seen[0][0],vp)
    torch.testing.assert_close(seen[0][1],ap)


def test_one_attention_per_block_text_carries_layers_and_no_unused_parameters():
    model=core(3)
    data=inputs()
    text_in,text_out=[],[]
    calls=[]
    handles=[]
    for block in model.blocks:
        handles.append(block.register_forward_pre_hook(lambda m,a: text_in.append(a[2].detach().clone())))
        handles.append(block.register_forward_hook(lambda m,a,o: text_out.append(o[2].detach().clone())))
        handles.append(block.attention.register_forward_hook(lambda *args:calls.append(1)))
    out=model(**data)
    for h in handles:h.remove()
    assert len(calls)==3
    torch.testing.assert_close(text_in[1],text_out[0])
    torch.testing.assert_close(text_in[2],text_out[1])
    assert not torch.equal(text_in[0],text_out[0])
    assert not any("text_attention" in name or "condition_joint" in name for name,_ in model.named_modules())
    assert len(list(model.named_parameters(remove_duplicate=False)))==len(list(model.named_parameters()))
    (out.video_velocity.square().mean()+out.action_velocity.square().mean()).backward()
    assert not [n for n,p in model.named_parameters() if p.requires_grad and p.grad is None]


@pytest.mark.parametrize("robust", [False,True])
def test_padding_memory_mask_and_no_multilayer_future_leak(robust):
    model=core(3).eval()
    layout=ParallelTeacherForcingLayout(2,3,2,2,robust)
    data=inputs(layout)
    reference=model(**data)
    altered=deepcopy(data)
    altered["text_context"][0,2:]=float("nan")
    altered["video_tokens"][0,1]=float("nan")
    actual=model(**altered)
    torch.testing.assert_close(actual.video_hidden,reference.video_hidden)
    torch.testing.assert_close(actual.action_hidden,reference.action_hidden)
    # Changing every generated label cannot change condition-prefix outputs,
    # even indirectly via evolving text state across multiple blocks.
    altered=deepcopy(data)
    altered["video_tokens"][:,3:]+=10
    altered["noisy_actions"]+=10
    actual=model(**altered)
    torch.testing.assert_close(actual.video_hidden[:,:3],reference.video_hidden[:,:3])
    changed=deepcopy(data);changed["text_context"][:,:2]+=2
    actual=model(**changed)
    assert not torch.allclose(actual.action_hidden,reference.action_hidden)
    assert not torch.allclose(actual.video_hidden[:,3:],reference.video_hidden[:,3:])


@pytest.mark.parametrize("gc_layers",[1,2])
def test_gc_forward_backward_equal_and_multiple_inflight_batches(gc_layers):
    plain=core()
    gc=deepcopy(plain);gc.gradient_checkpointing_enable(gc_layers)
    data=inputs(ParallelTeacherForcingLayout(2,3,2,2,True))
    a=plain(**data);b=gc(**data)
    torch.testing.assert_close(a.action_velocity,b.action_velocity)
    torch.testing.assert_close(a.video_velocity,b.video_velocity)
    loss=lambda out:out.video_velocity.square().mean()+out.action_velocity.square().mean()
    loss(a).backward()
    # A later batch with a different mask must not mutate the first GC graph.
    later=deepcopy(data);later["text_valid_mask"].fill_(True);later["memory_prefix_valid"].fill_(True)
    gc(**later)
    loss(b).backward()
    for (n,p),(ng,pg) in zip(plain.named_parameters(),gc.named_parameters()):
        assert n==ng
        torch.testing.assert_close(p.grad,pg.grad,rtol=2e-5,atol=2e-6)


def test_fail_closed_on_legacy_cache_and_missing_validity():
    model=core()
    data=inputs();data.pop("text_valid_mask")
    with pytest.raises(ValueError,match="explicit"):
        model(**data)
    for method in (model.forward_action_stage_with_prefix_cache,model.forward_active_action_with_prefix_cache):
        with pytest.raises(NotImplementedError,match="prefix KV"):
            method()


def test_real_parallel_training_history3_loss_and_dmuon_boundaries():
    from types import SimpleNamespace
    from wall_x.model.vap.runtime.training import VAPTrainingModel
    from wall_x.model.vap.runtime.wan_bridge import EncodedVideoSequence, EncodedFirstFrameMemory
    cfg=SimpleNamespace(
        first_frame_memory_enabled=True,first_frame_memory_grid=(1,1),
        first_frame_memory_position_mode="relative_age",
        first_frame_memory_injection_mode="prefix_self_attention",
        num_interleave_chunks=2,video_frames_per_chunk=2,action_steps_per_chunk=2,
        vae_temporal_stride=1,video_flow={"shift":1.,"train_timesteps":1000},
        action_flow={"shift":1.,"train_timesteps":1000},action_loss_weight=1.,
        video_loss_weight=1.,ar_loss_scale=2.,action_xm_best_of_k=1,
        action_soar_mode="off",robust_a0=True,
        action_loss_dimension_weights=[2.,2.,1.,1.],
        action_loss_dimension_weight_normalization="weighted_mean",
    )
    # Construct the existing training facade without changing its data/loss
    # pipeline. The Qwen provider is replaced only by explicit raw test features.
    net=core()
    net.video_patch_embedding=nn.Conv3d(8,8,1)
    net.video_patch_size=(1,1,1)
    model=VAPTrainingModel(vae=nn.Identity(),core=net,config=cfg,torch_dtype=torch.float32)
    net._v2_text_valid_mask=torch.tensor([[1,1,0],[1,1,1]],dtype=torch.bool)
    encoded=EncodedVideoSequence(torch.randn(2,1,8,5,1,1),("view1",),5,2,2)
    valid=torch.tensor([[1,0,0,0],[1,0,1,1]],dtype=torch.bool)
    bank=EncodedFirstFrameMemory(torch.randn(2,1,8,4,1,1),("view1",),
        torch.tensor([[0,0,0,0],[100,0,64,32]]),valid)
    action=torch.randn(2,4,4)
    seen=[]
    def hook(module,args,kw):
        seen.append((kw["video_position_ids"].detach().clone(),kw["joint_layout"]))
    handle=net.blocks[0].attention.register_forward_pre_hook(hook,with_kwargs=True)
    out=model._forward_parallel_teacher_forcing(
        encoded=encoded,first_frame_memory=bank,clean_actions=action,
        dof_mask=torch.ones_like(action,dtype=torch.bool),
        view_ids=torch.zeros(2,1,dtype=torch.long),text_context=torch.randn(2,3,6),
        generator=torch.Generator().manual_seed(5),
    )
    handle.remove()
    assert seen[0][0][1,:4,0].tolist()==[-100,0,-64,-32]
    assert torch.equal(seen[0][1].memory_valid,valid)
    assert seen[0][1].base.robust_a0
    assert torch.isfinite(out["total_loss"])
    out["total_loss"].backward()
    assert not [n for n,p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not [n for n,p in model.named_parameters()
                if p.requires_grad and model._pure_dmuon_hook_boundary(n,p) is None]


def test_checkpoint_contract_rejects_old_architecture(tmp_path):
    import yaml
    from wall_x.model.vap.configure import validate_checkpoint_architecture
    source=tmp_path/"config.yml"
    target=dict(architecture_version="vap.qwen_joint_ivava.v2",
        text_injection_mode="joint_ivava_prefix",text_position_mode="negative_time_4d",
        action_expert_dim=1024)
    config={"model":target,"checkpoint":{"resume_from":str(tmp_path)}}
    source.write_text(yaml.safe_dump({"model":dict(target,architecture_version="vap.qwen_joint_condition.v1")}))
    with pytest.raises(ValueError,match="architecture_version"):
        validate_checkpoint_architecture(config)
    source.write_text(yaml.safe_dump({"model":target}))
    validate_checkpoint_architecture(config)


def test_flex_structure_score_matches_dense_and_reuses_static_mask(monkeypatch):
    import torch.nn.attention.flex_attention as flex
    create=flex.create_block_mask
    def eager_create(*a,**kw):
        kw["_compile"]=False
        return create(*a,**kw)
    monkeypatch.setattr(flex,"create_block_mask",eager_create)
    base=ParallelTeacherForcingLayout(2,3,2,2,True)
    valid=torch.tensor([[1,1,0],[1,1,1]],dtype=torch.bool)
    mem=torch.tensor([[1,0],[1,1]],dtype=torch.bool)
    joint=JointConditionLayout(base,valid,mem)
    block=joint.flex_block_mask(torch.device("cpu"))
    other=JointConditionLayout(base,torch.ones_like(valid),torch.ones_like(mem))
    assert other.flex_block_mask(torch.device("cpu")) is block
    n=joint.sequence_length
    b=torch.arange(2)[:,None,None];q=torch.arange(n)[None,:,None];k=torch.arange(n)[None,None,:]
    static=block.mask_mod(b,torch.tensor(0),q,k)
    scores=joint.flex_score_mod(torch.zeros(2,n,n),b,torch.tensor(0),q,k)
    assert torch.equal(static & scores.isfinite(),joint.attention_mask())
    assert not torch.equal(joint.attention_mask(),other.attention_mask())


@pytest.mark.skipif(not torch.cuda.is_available(),reason="requires CUDA Flex kernel")
@pytest.mark.parametrize("mixed_precision", [False, True])
def test_cuda_flex_sdpa_forward_backward(mixed_precision):
    torch.manual_seed(17)
    # Flex requires head_dim >= 16; use the production-sized attention head.
    dense=core(1, head_dim=128).cuda()
    sparse=deepcopy(dense)
    sparse.attention_backend="flex_attention"
    sparse.blocks[0].attention.attention_backend="flex_attention"
    data=inputs(ParallelTeacherForcingLayout(2,3,2,2,True))
    # Include full structural blocks with dynamic padding inside them.
    data["text_context"]=torch.randn(2,160,6)
    data["text_valid_mask"]=torch.arange(160)[None,:] < torch.tensor([[73],[150]])
    data={k:v.cuda() if isinstance(v,torch.Tensor) else v for k,v in data.items()}
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed_precision):
        a,b=dense(**data),sparse(**data)
    rtol,atol=(0.05,0.005) if mixed_precision else (3e-3,3e-4)
    torch.testing.assert_close(a.action_velocity,b.action_velocity,rtol=rtol,atol=atol)
    torch.testing.assert_close(a.video_velocity,b.video_velocity,rtol=rtol,atol=atol)
    for out in (a,b):
        (out.action_velocity.square().mean()+out.video_velocity.square().mean()).backward()
    for p,q in zip(dense.parameters(),sparse.parameters()):
        torch.testing.assert_close(p.grad,q.grad,rtol=max(rtol,1e-2),atol=max(atol,1e-3))
