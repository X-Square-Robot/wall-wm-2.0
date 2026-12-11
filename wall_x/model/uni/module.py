"""Common-trainer module boundary for the isolated uni runtime."""

import os

import torch
from torch import nn


class UniTrainModule(nn.Module):
    """Expose uni through the same forward/FSDP lifecycle as Wall-X.

    Frozen codecs remain outside the trainable state, matching the source
    runtime. FSDP wraps the root exactly as uni's optimized trainer did;
    model-specific block wrapping can be introduced later behind a new flag.
    """

    def __init__(self, chunk_ar, *, reshard_after_forward=None):
        super().__init__()
        self.chunk_ar = chunk_ar
        self.register_buffer("_tva_sample_cursor", torch.zeros((), dtype=torch.long))
        self._uni_reshard_after_forward = reshard_after_forward

    def forward(self, sample, tasks):
        return self.chunk_ar.training_loss_tva(sample, tasks)

    def train(self, mode=True):
        super().train(mode)
        # The common trainer calls model.train() at every epoch. Frozen codecs
        # must nevertheless retain the source runtime's eval/no-grad contract.
        self.chunk_ar.vae.eval().requires_grad_(False)
        self.chunk_ar.text_encoder.eval().requires_grad_(False)
        return self

    def gradient_checkpointing_enable(self, num_layers=None):
        del num_layers
        self.chunk_ar.video_expert.use_gradient_checkpointing = True
        self.chunk_ar.action_expert.use_gradient_checkpointing = True

    def convert_to_fsdp(
        self, *, mesh, mp_policy, offload_policy=None,
        reshard_after_forward=True, use_dmuon=False, dmuon_owner_kwargs=None,
    ):
        if use_dmuon or dmuon_owner_kwargs:
            raise ValueError("uni currently supports FSDP2/AdamW, not DMuon")
        from torch.distributed.fsdp import fully_shard

        if self._uni_reshard_after_forward is not None:
            reshard_after_forward = self._uni_reshard_after_forward
        fully_shard(
            self,
            mesh=mesh,
            mp_policy=mp_policy,
            offload_policy=offload_policy,
            reshard_after_forward=reshard_after_forward,
        )
        return self

    def convert_to_mix_precision(self):
        self.chunk_ar.to(dtype=self.chunk_ar.torch_dtype)


def default_device():
    if not torch.cuda.is_available():
        return "cpu"
    return f"cuda:{int(os.environ.get('LOCAL_RANK', '0'))}"
