"""VGA-35B adapter for the shared Wall-X training lifecycle."""

import torch
import torch.distributed as dist

from wall_x.model.uni.module import default_device
from wall_x.trainer.adapters.base_adapter import ModelAdapter


def apply_numerics():
    """Tighten ``hyperparams.deterministic_algorithms`` to strict determinism without TF32.

    Runs after the trainer's last ``seed_all``, which enables deterministic algorithms in warn-only mode.
    """
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


class VGA35BAdapter(ModelAdapter):
    MODEL_TYPE = "vga_35b"

    @property
    def save_trainable_only(self):
        """Read by the trainer when it saves a checkpoint."""
        return self.cfg.model.save_trainable_only

    def load_processor(self, action_statistic_dof):
        del action_statistic_dof
        return {
            "processor": None,
            "data_config": self.cfg.data,
            "tokenizer_mixin": None,
            "train_action_tokenizer": None,
            "val_action_tokenizer": None,
            "action_mapper": None,
            "num_added_tokens": 0,
        }

    def build_model_config(self):
        return self.cfg.model

    def create_model(self, processor, tokenizer_mixin, model_config):
        del processor, tokenizer_mixin
        from wall_x.model.vga_35b.model import VGA35BTrainModel

        return VGA35BTrainModel.build(model_config, default_device())

    def load_weights(self, model, normalizer_action, normalizer_propri, **kwargs):
        # create_model loads the base, the adapters and the initial trainable weights.
        del model, normalizer_action, normalizer_propri, kwargs

    def get_transformer_layer_cls(self):
        return ()

    @staticmethod
    def log_attention_implementation(logger, model):
        del logger, model

    def convert_to_mix_precision_hint(self, model, *, device, use_fsdp=None, backend=None, log_fn=None):
        # create_model already placed the model and made the trainable weights fp32.
        del model, device, use_fsdp, backend, log_fn

    def load_dataset(self, data_config, processor, rank, world_size, **kwargs):
        del data_config, processor
        from wall_x.data.backends.vga_35b.build import build

        if self.cfg.hyperparams.deterministic_algorithms:
            apply_numerics()
        return build(self.cfg, rank=rank, world_size=world_size, dataset_state=kwargs.get("dataset_state"))

    def forward(self, model, batch, **kwargs):
        from wall_x.model.vga_35b.batch import prepare
        from wall_x.model.vga_35b.losses import action_mse, region_weight_map, video_mse
        from wm_infer.models.vga_35b.packing import unpack

        cfg = self.cfg.model
        prep = prepare(batch, model.encoders, cfg, self.cfg.hyperparams.seed, kwargs["global_step"])
        # Losses are normalized by the event counts of this step on all ranks; `world` undoes the FSDP
        # gradient averaging.
        counts = torch.tensor([len(prep.events), len(prep.action_targets)], dtype=torch.float64,
                              device=prep.events[0].video.device)
        world = 1
        if dist.is_initialized():
            dist.all_reduce(counts)
            world = dist.get_world_size()
        if prep.actions is None:
            # The audio rows carry silence and have no loss.
            seq, (video, audio) = model(prep.events)
            spec = cfg.region_weight
            losses = [video_mse(pred, target, region_weight_map(spec, ev, target.shape[-2:]) if spec else None)
                      for pred, target, ev in zip(unpack(seq, video, audio)[0], prep.video_targets, batch["events"])]
            return {"total_loss": torch.stack(losses).sum() * (world / float(counts[0]))}
        _, out = model(prep.events, prep.actions)
        if not prep.action_targets:
            # A zero loss over the output keeps the backward pass, and its collectives,
            # in step with the other ranks.
            return {"total_loss": 0.0 * out.float().sum()}
        cu = prep.actions.cu_seqlens.tolist()
        losses = [action_mse(out[s:e], *target) for s, e, target in zip(cu[:-1], cu[1:], prep.action_targets)]
        return {"total_loss": torch.stack(losses).sum() * (world / float(counts[1]))}

    def extract_loss(self, outputs):
        return outputs["total_loss"]
