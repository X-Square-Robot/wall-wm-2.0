"""VGA-35B training module: the shared DiT with its frozen encoders."""

import hashlib
import math
from functools import partial
from types import SimpleNamespace

import torch
from torch import nn

from wall_x.model.vga_35b.action_init import warm_start
from wall_x.utils.checkpoint import maybe_checkpoint
from wm_infer.models.vga_35b import loading
from wm_infer.models.vga_35b.model import FP32_MODULES, LoRALinear, inject_lora
from wm_infer.models.vga_35b.packing import pack_events


@torch.no_grad()
def init_lora(model, seed):
    """A ~ U(+-1/sqrt(in)) from a generator seeded by the module name, B = 0."""
    for name, module in model.named_modules():
        if not isinstance(module, LoRALinear):
            continue
        digest = hashlib.sha256(f"{int(seed)}|{name}".encode()).digest()
        g = torch.Generator("cpu").manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63) - 1))
        bound = 1.0 / math.sqrt(module.in_features)
        for part in ("_q", "_k", "_v") if module.heads else ("",):
            a = getattr(module, f"lora_A{part}")
            a.copy_(torch.empty(a.shape, dtype=torch.float32).uniform_(-bound, bound, generator=g))
            getattr(module, f"lora_B{part}").zero_()


class VGA35BTrainModel(nn.Module):
    def __init__(self, dit, text_encoder, vae, silence):
        super().__init__()
        self.dit = dit
        # The encoders are replicated on every rank and stay outside the module tree (and FSDP).
        self.encoders = SimpleNamespace(text=text_encoder, vae=vae, silence=silence)

    @classmethod
    def build(cls, cfg, device):
        """Full weights on every rank; FSDP shards them in ``convert_to_fsdp``."""
        action_stage = cfg.stage == "action_expert"
        dit, text, vae = loading.load_base(cfg.base_dir, device, action_expert=action_stage, decoder=False)
        if action_stage:
            loading.load_lora(dit, cfg.video_lora_path, cfg.lora_strength)
        else:
            inject_lora(dit, cfg.lora_rank, cfg.lora_rank)
        dit.requires_grad_(False)
        for name, param in dit.named_parameters():
            trainable = loading.is_action(name) if action_stage else ".lora_" in name
            if trainable:
                # fp32 master weights; FSDP computes in bf16.
                param.data = torch.empty_like(param, dtype=torch.float32)
                param.requires_grad_(True)
        if action_stage:
            warm_start(dit, cfg.video_lora_path, cfg.lora_strength, cfg.action_init_seed)
        else:
            init_lora(dit, cfg.lora_init_seed)
        return cls(dit, text, vae, loading.read_silence(cfg.silence_latents))

    def forward(self, events, actions=None):
        seq = pack_events(events, self.dit.spec)
        if actions is None:
            return seq, self.dit.forward_video(seq)
        return seq, self.dit.forward_paired(seq, actions)

    def gradient_checkpointing_enable(self, num_layers=None):
        for stage in self.dit.stages[:num_layers]:
            stage.forward = partial(maybe_checkpoint, stage.forward)

    def convert_to_fsdp(self, *, mesh, mp_policy, offload_policy=None, reshard_after_forward=True,
                        use_dmuon=False, dmuon_owner_kwargs=None):
        """One unit per refiner block and per paired stage; the fp32 I/O modules compute in fp32."""
        if use_dmuon or dmuon_owner_kwargs:
            raise ValueError("vga_35b supports FSDP2/AdamW, not DMuon")
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

        kwargs = dict(mesh=mesh, offload_policy=offload_policy, reshard_after_forward=reshard_after_forward)
        fp32 = MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=mp_policy.reduce_dtype,
                                    cast_forward_inputs=False)
        for name in FP32_MODULES:
            fully_shard(self.dit.get_submodule(name), mp_policy=fp32, **kwargs)
        for module in (*self.dit.token_refiner.blocks, *self.dit.stages, self):
            fully_shard(module, mp_policy=mp_policy, **kwargs)
        return self
