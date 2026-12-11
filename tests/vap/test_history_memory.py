from types import SimpleNamespace
import numpy as np
import os
import pytest
import torch
from wall_x.model.vap.runtime.history import select_history, HistoryObservationBuffer
from wall_x.model.vap.runtime.history_mask import MemoryValidityLayout
from wall_x.model.vap.runtime.layout import InterleaveLayout, ParallelTeacherForcingLayout
from wall_x.model.vap.runtime.config import VAPModelConfig
from wall_x.model.vap.runtime.wan_bridge import EncodedFirstFrameMemory, EncodedVideoSequence, patchify_video_sequence_with_memory, encode_first_frame_memory
from wall_x.model.vap.runtime.model import VAPTokenModel


def test_selection_boundaries_and_buffer_match_training():
    offsets = (32, 64, 96)
    buf = HistoryObservationBuffer(offsets)
    for t in range(140):
        buf.append(t, t)
        indices, valid, ages = select_history(t, offsets)
        frames, bvalid, bages = buf.snapshot(t)
        assert bvalid == valid and ages == bages
        assert frames == [i if ok else None for i, ok in zip(indices, valid)]
        assert len(buf.frames) <= 97
    assert select_history(32, offsets)[1] == [True, False, False, False]
    buf.reset()
    with pytest.raises(ValueError): buf.snapshot(0)


def test_config_legacy_and_history_contract():
    assert VAPModelConfig().history_offsets == ()
    cfg = VAPModelConfig(first_frame_memory_enabled=True,
        first_frame_memory_injection_mode="prefix_self_attention",
        first_frame_memory_position_mode="relative_age",
        first_frame_memory_view_keys=("view1",), history_offsets=[32,64,96])
    assert cfg.history_offsets == (32,64,96)
    with pytest.raises(ValueError): VAPModelConfig(history_offsets=[32])


def test_dataset_selects_only_valid_frames_and_keeps_temporal_augmentation_seed():
    import random
    from wall_x.data.backends.x2robot_v2.first_frame_memory import EpisodeFirstObservationProcessor
    class Vision:
        _aug_seed = None
        _local_to_video_frame = staticmethod(lambda ep, i: ep.st_frame+i)
        def process_auto(self, decoded, *args, **kw):
            self.seed = self._aug_seed
            return {"camera_raw_names":list(decoded),
                    "image_observations":[values[:1] for values in decoded.values()],
                    "image_sequence":list(decoded.values())}
    class Decoder:
        def __init__(self): self.calls=[]
        def decode_frames(self, path, indices):
            self.calls.append(indices)
            return [np.full((2,2,3), i, dtype=np.uint8) for i in indices]
    vision,decoder=Vision(),Decoder()
    rng=random.Random(7); old=rng.getstate()
    data={"_episode":SimpleNamespace(st_frame=10, path="/episode",cam_mapping={"ego":"face"}),
          "_decoder":decoder,"_frame_local_idx":64,"_rng":rng,"_is_train":True}
    result=EpisodeFirstObservationProcessor(vision,(32,64,96))(data)
    assert decoder.calls == [[10],[42]]
    assert result["memory_valid"].tolist() == [True,False,False,True]
    assert result["memory_age_steps"].tolist() == [64,0,0,32]
    assert result["episode_first_obs"]["view1"].shape == (4,2,2,3)
    assert not result["episode_first_obs"]["view1"][1:3].any()
    assert rng.getstate() == old and vision._aug_seed is None


def test_runtime_bank_preserves_per_frame_ages_and_safe_cache_fallback(monkeypatch):
    from wall_x.model.vap.runtime.serving import VAPServingRuntime
    from wall_x.model.vap.runtime import sampling
    from wall_x.model.vap.runtime.loss import ARStage
    runtime=object.__new__(VAPServingRuntime)
    runtime.history_offsets=(32,64,96);runtime.first_frame_memory_enabled=True
    runtime.first_frame_memory_position_mode="relative_age"
    frame=EncodedFirstFrameMemory(torch.ones(1,1,2,1,2,2),("view1",))
    bank=runtime.assemble_history_memory([frame,None,None,frame],[True,False,False,True],[64,0,0,32])
    assert runtime._validate_first_frame_memory(bank,age_steps=999).age_steps.tolist()==[[64,0,0,32]]
    assert bank.latents.shape==(1,1,2,4,2,2)
    monkeypatch.setattr(sampling,"_denoise_stage",lambda *args: "full_forward")
    assert sampling._denoise_action_stage_with_prefix_kv_cache(SimpleNamespace(config=SimpleNamespace(history_offsets=(32,))),None,ARStage.A0)=="full_forward"


@pytest.mark.parametrize("robust", [False, True])
def test_mask_is_per_sample_readonly_and_has_no_empty_rows(robust):
    base = ParallelTeacherForcingLayout(2, 5, 2, 2, robust_a0=robust)
    valid = torch.tensor([[1,0,0,1], [1,1,1,1]], dtype=torch.bool)
    overlay = MemoryValidityLayout(base, valid)
    mask = overlay.attention_mask(torch.device("cpu"))
    assert mask.any(-1).all()
    assert not mask[0, 4:, 1:3].any()
    assert not mask[:, :4, 4:].any()
    assert torch.equal(mask[:,4:,4:], base.attention_mask()[None,4:,4:].expand(2,-1,-1))
    valid.zero_()  # a later batch must not mutate an in-flight GC mask
    assert torch.equal(mask, overlay.attention_mask(torch.device("cpu")))


def test_independent_vae_only_encodes_valid_frames():
    class VAE:
        def encode(self, x, **kw):
            assert x.shape == (5,3,1,2,2)  # not a four-frame temporal clip
            return x[:, :2]
    valid = torch.tensor([[1,0,0,0],[1,1,1,1]], dtype=torch.bool)
    pixels = torch.arange(2*4*2*2*3).reshape(2,4,2,2,3).to(torch.uint8)
    chunks = SimpleNamespace(episode_first_video={"view1":pixels}, video_prefix={"view1":pixels[:,:1]},
        metadata={"memory_valid":valid,"memory_age_steps":torch.tensor([[0,0,0,0],[100,96,64,32]])})
    bank = encode_first_frame_memory(VAE(), chunks, device="cpu",dtype=torch.float32)
    assert bank.latents.shape == (2,1,2,4,2,2)
    assert not bank.latents[0,:,:,1:].any()
    encoded = EncodedVideoSequence(torch.zeros(2,1,2,3,2,2), ("view1",),9,2,1)
    core = SimpleNamespace(patchify=lambda x:x)
    main,tokens=patchify_video_sequence_with_memory(core,encoded,bank,
        view_ids=torch.zeros(2,1,dtype=torch.long),memory_grid=(2,2),chunk_stride=32,position_mode="relative_age")
    assert tokens.tokens.shape == (2,16,2)
    assert tokens.valid.sum(1).tolist() == [4,16]
    assert tokens.position_ids[1,:,0].tolist() == [-100]*4+[-96]*4+[-64]*4+[-32]*4


def test_training_mask_expansion_for_xm_and_robust_a0():
    from tests.vap.test_first_frame_memory import _MemoryToyCore
    from wall_x.model.vap.runtime.training import VAPTrainingModel
    class Core(_MemoryToyCore):
        def forward(self, *args, **kw):
            self.seen_valid = kw.get("memory_prefix_valid")
            return super().forward(*args, **kw)
    core = Core()
    cfg = SimpleNamespace(first_frame_memory_enabled=True, first_frame_memory_grid=(1,1),
        first_frame_memory_position_mode="relative_age",first_frame_memory_injection_mode="prefix_self_attention",
        num_interleave_chunks=2,video_frames_per_chunk=2,action_steps_per_chunk=2,vae_temporal_stride=1,
        video_flow={"shift":1.,"train_timesteps":1000},action_flow={"shift":1.,"train_timesteps":1000},
        action_loss_weight=1.,video_loss_weight=1.,ar_loss_scale=2.,action_xm_best_of_k=2,action_soar_mode="off",robust_a0=True)
    model = VAPTrainingModel(vae=torch.nn.Identity(),core=core,config=cfg)
    encoded = EncodedVideoSequence(torch.randn(2,1,2,5,1,1),("view1",),5,2,2)
    valid=torch.tensor([[1,0,0,0],[1,0,1,1]],dtype=torch.bool)
    memory=EncodedFirstFrameMemory(torch.randn(2,1,2,4,1,1),("view1",),
        torch.tensor([[0,0,0,0],[70,0,64,32]]),valid)
    action=torch.randn(2,4,2)
    out=model._forward_parallel_teacher_forcing(encoded=encoded,first_frame_memory=memory,
        clean_actions=action,dof_mask=torch.ones_like(action,dtype=torch.bool),
        view_ids=torch.zeros(2,1,dtype=torch.long),text_context=None,generator=torch.Generator().manual_seed(5))
    assert torch.equal(core.seen_valid,valid.repeat_interleave(2,0))
    out["total_loss"].backward()
    assert torch.isfinite(core.weight.grad)


@pytest.mark.parametrize("gc", [False, True])
@pytest.mark.parametrize("backend", ["sdpa", "flex_attention"])
def test_multilayer_invalid_slots_cannot_change_outputs_and_backward(gc, backend):
    if backend == "flex_attention" and not torch.cuda.is_available():
        pytest.skip("requires CUDA Flex")
    if backend == "flex_attention" and os.environ.get("TORCH_COMPILE_DISABLE") == "1":
        pytest.skip("FlexAttention requires torch.compile")
    device = "cuda" if backend == "flex_attention" else "cpu"
    dtype = torch.bfloat16 if backend == "flex_attention" else torch.float32
    torch.manual_seed(9)
    model=VAPTokenModel(video_dim=8,action_input_dim=4,action_dim=8,video_output_dim=8,
        num_layers=2,num_heads=1,head_dim=16,video_ffn_dim=16,action_ffn_dim=16,
        num_chunks=2,rope_axes_dim=(4,4,4,4),frequency_dim=8,
        attention_backend=backend).to(device=device, dtype=dtype)
    model.gradient_checkpointing_enabled=gc
    model.gradient_checkpoint_num_layers=1
    valid=torch.tensor([[1,0,0,1],[1,1,1,1]],dtype=torch.bool,device=device)
    video=torch.randn(2,9,8,device=device,dtype=dtype,requires_grad=True)
    action=torch.randn(2,4,4,device=device,dtype=dtype)
    kwargs=dict(video_timestep=torch.zeros(2,device=device),action_timestep=torch.zeros(2,device=device),
        video_position_ids=torch.zeros(2,9,4,device=device),condition_video_tokens=5,
        video_camera_ids=torch.zeros(2,9,dtype=torch.long,device=device),memory_prefix_valid=valid)
    out=model(video,action,**kwargs)
    changed=video.detach().clone();changed[0,1:3]=torch.randn(2,8,device=device,dtype=dtype)*100
    other=model(changed,action,**kwargs)
    torch.testing.assert_close(out.action_hidden,other.action_hidden)
    torch.testing.assert_close(out.video_hidden[:,4:],other.video_hidden[:,4:])
    (out.action_hidden.square().sum()+out.video_hidden[:,4:].square().sum()).backward()
    assert torch.isfinite(video.grad).all()
    assert not video.grad[0,1:3].any()
    changed=video.detach().clone();changed[:,4:]+=10
    future=model(changed,action+10,**kwargs)
    torch.testing.assert_close(out.video_hidden[:,:4],future.video_hidden[:,:4])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA Flex")
@pytest.mark.skipif(os.environ.get("TORCH_COMPILE_DISABLE") == "1", reason="FlexAttention requires torch.compile")
def test_flex_matches_dense_and_different_batch_validity():
    from torch.nn.attention.flex_attention import flex_attention
    fused_flex = torch.compile(flex_attention)
    device=torch.device("cuda")
    base=ParallelTeacherForcingLayout(2,321,4,2,robust_a0=True)
    block = None
    pending = []
    for flags in ([[1,0,0,1],[1,1,1,1]], [[1,1,0,0],[1,0,1,0]], [[0,0,0,0],[1,0,0,0]]):
        q,k,v = [torch.randn(2,1,base.sequence_length,32,device=device,dtype=torch.bfloat16,requires_grad=True) for _ in range(3)]
        valid=torch.tensor(flags,dtype=torch.bool,device=device).repeat_interleave(80,1)
        layout=MemoryValidityLayout(base,valid)
        current = layout.flex_block_mask(device)
        if block is not None:
            assert current is block  # cross-batch structural cache, not validity
        block = current
        assert block.full_kv_num_blocks.sum() > 0  # score masking must cover full blocks
        sparse=fused_flex(q,k,v,block_mask=block,score_mod=layout.flex_score_mod)
        dense=torch.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=layout.attention_mask(device)[:,None])
        torch.testing.assert_close(sparse,dense,atol=2e-2,rtol=2e-2)  # BF16 production precision
        weight = torch.randn_like(sparse)
        pending.append((q,k,v,sparse,dense,weight))
        valid.logical_not_()  # caller reuse must not change this forward's backward
    for q,k,v,sparse,dense,weight in reversed(pending):
        grads = torch.autograd.grad((sparse*weight).sum(), (q,k,v))
        refs = torch.autograd.grad((dense*weight).sum(), (q,k,v))
        for actual, expected in zip(grads, refs):
            assert torch.isfinite(actual).all()
            torch.testing.assert_close(actual, expected, atol=3e-2, rtol=3e-2)


@pytest.mark.parametrize("robust", [False, True])
def test_static_structure_plus_score_equals_dense_contract(robust):
    base = ParallelTeacherForcingLayout(2,5,2,2,robust_a0=robust)
    valid = torch.tensor([[1,0,0,1],[0,0,0,0]], dtype=torch.bool)
    overlay = MemoryValidityLayout(base,valid)
    n = base.sequence_length
    q = torch.arange(n)[None,:,None]
    k = torch.arange(n)[None,None,:]
    b = torch.arange(2)[:,None,None]
    structural = torch.where(q < 4, k < 4, base.attention_mask()[None])
    scores = overlay.flex_score_mod(torch.zeros(2,n,n),b,0,q,k)
    assert torch.equal(structural & torch.isfinite(scores), overlay.attention_mask())
