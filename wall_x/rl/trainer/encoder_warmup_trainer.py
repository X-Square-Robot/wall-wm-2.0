"""RLT encoder warmup on the existing strategy-backed supervised trainer."""

from wall_x.rl.adapters.rlt_encdec import RLTEncDecAdapter
from wall_x.trainer.adapters import ADAPTER_REGISTRY
from wall_x.trainer.fsdp_trainer import FSDPTrainer
from wall_x.trainer.fsdp_trainer.base_trainer import barrier, is_main_process

_registered_adapter = ADAPTER_REGISTRY.get("rlt")
if _registered_adapter not in (None, RLTEncDecAdapter):
    raise ValueError(
        "model_type 'rlt' is already registered to "
        f"{_registered_adapter.__name__}, cannot register RLTEncDecAdapter"
    )
ADAPTER_REGISTRY["rlt"] = RLTEncDecAdapter


class RLTEncoderWarmupTrainer(FSDPTrainer):
    """Semantic entry point for ``algorithm=sl, model_type=rlt``."""

    def save_checkpoint(self, epoch: int, step: int = 0):
        super().save_checkpoint(epoch, step)
        save_path = self.cfg.checkpoint.save_path
        ckpt_path = f"{save_path}/{epoch}_{step}" if step else f"{save_path}/{epoch}"
        try:
            if is_main_process():
                self.adapter.export_encoder_from_checkpoint(ckpt_path)
        finally:
            barrier()
