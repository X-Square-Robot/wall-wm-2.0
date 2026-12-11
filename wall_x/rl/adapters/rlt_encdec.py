"""RLTEncDecAdapter — encoder warmup supervised-learning adapter.

The algorithm stays RLT-specific while model wrapping, gradient coordination,
checkpointing, and the outer supervised loop come from the common trainer.
"""

import logging
import os

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from wall_x.trainer.adapters.base_adapter import ModelAdapter
from wall_x.trainer.adapters.pi0_model_adapter import PI0Adapter
from wall_x.rl.adapters._pi0_view import make_pi0_subcfg_view
from wall_x.rl.models.encoder import RLTEncoderDecoder
from wall_x.rl.base_policy import make_base_policy_extractor

_logger = logging.getLogger(__name__)


class RLTEncDecAdapter(ModelAdapter):
    def __init__(self, *, cfg=None, logger=None, model_type: str = "rlt"):
        super().__init__(cfg=cfg, logger=logger, model_type=model_type)
        # _pi0_adapter is KEPT for load_processor / load_dataset (SL data
        # pipeline is backend-independent; only base-policy model build and
        # feature-extraction calls move to _extractor).
        # Wrap cfg so PI0Adapter's ``self.cfg.model.{processor_path,
        # pretrained_path, ...}`` reads hit the RLTModelConfig.pi0 sub-config
        # (the actual PI0ModelConfig) rather than the top-level RLTModelConfig
        # which has encoder/actor/critic/pi0 nested sub-configs instead. Other cfg
        # accesses (task / data / distributed / hyperparams) pass through.
        self._pi0_adapter = PI0Adapter(
            cfg=make_pi0_subcfg_view(cfg) if cfg is not None else None
        )
        # _extractor is set in create_model via make_base_policy_extractor(cfg).
        self._extractor = None
        # Lazy device guard: True once _extractor has been moved to the model device.
        self._extractor_on_device: bool = False

    # ---- processor (delegates to Pi 0.5 SL pipeline) ----
    def load_processor(self, action_statistic_dof):
        return self._pi0_adapter.load_processor(action_statistic_dof)

    # ---- model ----
    def create_model(self, processor, tokenizer_mixin, model_config) -> nn.Module:
        # 1. Build extractor via factory (owns its own frozen Pi 0.5 construction
        #    + weight loading + freeze/eval lifecycle). self.cfg is the top-level
        #    RLTModelConfig; factory reads cfg.model.base_policy_backend.
        self._extractor = make_base_policy_extractor(self.cfg)
        self._extractor_on_device = False

        # 2. 构造 trainable RLTEncoderDecoder — nested encoder sub-config matches
        #    RLTTD3Adapter's ``cfg.model.encoder.*`` access pattern (RLTModelConfig
        #    yaml schema, both SL + off_policy paths share one shape).
        enc = model_config.encoder
        return RLTEncoderDecoder(
            dim=enc.dim,
            n_image_tokens=enc.n_image_tokens,
            encoder_layers=enc.encoder_layers,
            decoder_layers=enc.decoder_layers,
            num_heads=enc.num_heads,
            ffn_inner_dim=enc.ffn_inner_dim,
            bc_head_hidden_dim=enc.bc_head_hidden_dim,
            bc_action_horizon=enc.bc_action_horizon,
            bc_action_dim=enc.bc_action_dim,
        )

    def build_model_config(self):
        return self.cfg.model

    @staticmethod
    def log_attention_implementation(logger, model):
        """Compatibility hook required by the common supervised trainer.

        RLTEncoderDecoder uses its own RLTBlock attention and has no selectable
        attention backend to report.
        """

    def load_weights(self, model, normalizer_action, normalizer_propri, **kwargs):
        """encoder 从头训; 无预训练 weights 加载. ModelAdapter ABC 要求实现, 保留 stub."""
        return model

    def get_transformer_layer_cls(self):
        from wall_x.rl.models.encoder import RLTBlock

        return {RLTBlock}

    def convert_to_mix_precision_hint(
        self,
        model,
        *,
        device,
        use_fsdp=None,
        backend=None,
        log_fn=None,
    ):
        """Prepare the small RLT encoder for the selected strategy."""
        if backend == "ddp":
            dtype = torch.bfloat16 if self.cfg.distributed.bf16 else torch.float32
            model.to(device=device, dtype=dtype)
            if log_fn is not None:
                log_fn(f"RLT DDP mode: params converted to {dtype}")
            return
        super().convert_to_mix_precision_hint(
            model,
            device=device,
            use_fsdp=use_fsdp,
            backend=backend,
            log_fn=log_fn,
        )

    def load_dataset(self, data_config, processor, rank, world_size, **kwargs):
        """复用既有 SL dataset."""
        kwargs["model_config"] = self.cfg.model.pi0
        return self._pi0_adapter.load_dataset(
            data_config, processor, rank, world_size, **kwargs
        )

    # ---- forward / loss ----
    def forward(self, model, batch, **kwargs) -> dict:
        # 1. Lazy device guard: move extractor to the same device as the encoder
        #    model on first forward (DDP path; real device via next(parameters())).
        if not self._extractor_on_device:
            self._extractor.to(next(model.parameters()).device)
            self._extractor_on_device = True

        # 2. Frozen base policy → z_images (extractor owns freeze/no_grad)
        with torch.no_grad():
            z_images = self._extractor.extract_image_embeddings(batch)

        # 3. Encoder forward (trainable)
        compute_dtype = self._model_compute_dtype(model)
        z_images = z_images.to(dtype=compute_dtype)
        outputs = model(z_images)
        recon_loss = F.mse_loss(outputs["reconstructed"], z_images)
        loss = recon_loss
        ret = {"loss": loss, "recon_loss": recon_loss}

        # 4. Optional BC aux loss (only if bc_head enabled AND batch has action_chunk)
        if "bc_pred" in outputs and "action_chunk" in batch:
            bc_loss = F.mse_loss(outputs["bc_pred"], batch["action_chunk"])
            loss = loss + self.cfg.model.bc_aux_weight * bc_loss
            ret["loss"] = loss
            ret["bc_aux_loss"] = bc_loss

        with torch.no_grad():
            z_rl = outputs["z_rl"]
            ret["z_rl_std"] = z_rl.float().std()
            ret["z_rl_mean"] = z_rl.float().mean()
        return ret

    def extract_loss(self, outputs) -> torch.Tensor:
        return outputs["loss"]

    @staticmethod
    def _model_compute_dtype(model: nn.Module) -> torch.dtype:
        raw_model = model.module if hasattr(model, "module") else model
        fsdp_dtype = getattr(raw_model, "_fsdp_compute_dtype", None)
        return fsdp_dtype or next(model.parameters()).dtype

    def collect_output_stats(
        self,
        outputs,
        step_stats,
        reduce_tensor_fn,
        true_gather_fn,
        tokenizer_mixin=None,
    ):
        del true_gather_fn, tokenizer_mixin
        for key in ("recon_loss", "bc_aux_loss", "z_rl_std", "z_rl_mean"):
            value = outputs.get(key)
            if torch.is_tensor(value) and value.numel() == 1:
                step_stats[key] = reduce_tensor_fn(value.detach()).item()

    @torch.no_grad()
    def run_validation(
        self,
        *,
        model,
        val_dataloader,
        rank,
        world_size,
        device,
        autocast_context,
        reduce_fn,
        gather_fn,
        logger,
        global_step,
        output_path,
        tokenizer_mixin=None,
    ):
        """Validate reconstruction quality and latent collapse signals."""
        del world_size, autocast_context, gather_fn, output_path, tokenizer_mixin
        model.eval()
        if not self._extractor_on_device:
            self._extractor.to(device)
            self._extractor_on_device = True

        dim = self.cfg.model.encoder.dim
        packed = torch.zeros(2 * dim + 5, dtype=torch.float64, device=device)
        n_batches = 0
        max_batches = int(getattr(self.cfg.logging, "val_max_batches", 0) or 0)
        compute_dtype = self._model_compute_dtype(model)

        for batch in val_dataloader:
            if max_batches and n_batches >= max_batches:
                break
            from wall_x.trainer.utils import move_batch_to_device

            batch = move_batch_to_device(batch, device)
            z_images = self._extractor.extract_image_embeddings(batch).float()
            outputs = model(z_images.to(dtype=compute_dtype))
            reconstructed = outputs["reconstructed"].float()
            diff = reconstructed - z_images
            flattened = z_images.reshape(-1, dim).double()
            z_rl = outputs["z_rl"].double()

            packed[:dim] += flattened.sum(0)
            packed[dim : 2 * dim] += (flattened * flattened).sum(0)
            packed[2 * dim] += (diff * diff).sum(dtype=torch.float64)
            packed[2 * dim + 1] += flattened.shape[0]
            packed[2 * dim + 2] += z_rl.sum()
            packed[2 * dim + 3] += (z_rl * z_rl).sum()
            packed[2 * dim + 4] += z_rl.numel()
            n_batches += 1

        model.train()
        if n_batches == 0:
            if rank == 0:
                _logger.info("RLT validation skipped: empty validation loader")
            return

        if dist.is_available() and dist.is_initialized():
            packed = reduce_fn(packed, average=False)

        sum_z = packed[:dim]
        sumsq_z = packed[dim : 2 * dim]
        ss_res, n_rows = packed[2 * dim], packed[2 * dim + 1]
        zrl_sum, zrl_sumsq, zrl_n = packed[-3], packed[-2], packed[-1]
        mean_feat = sum_z / n_rows
        ss_tot = (sumsq_z - n_rows * mean_feat * mean_feat).sum()
        metrics = {
            "val/recon_mse": (ss_res / (n_rows * dim)).item(),
            "val/r2": (1.0 - ss_res / ss_tot).item(),
            "val/z_rl_std": (
                (zrl_sumsq / zrl_n - (zrl_sum / zrl_n).square())
                .clamp_min(0.0)
                .sqrt()
                .item()
            ),
        }
        if rank == 0:
            _logger.info(
                "[RLT val] step=%d recon_mse=%.5f r2=%.4f z_rl_std=%.4f",
                global_step,
                metrics["val/recon_mse"],
                metrics["val/r2"],
                metrics["val/z_rl_std"],
            )
            if logger is not None:
                logger.log(metrics, step=global_step)

    # ---- export (encoder-only ckpt for downstream RL phase) ----
    @staticmethod
    def _encoder_only_state(state: dict[str, torch.Tensor]):
        encoder_state = {
            k: v
            for k, v in state.items()
            if k in ("e_rl", "encoder_pos_embed") or k.startswith("encoder.")
        }
        return encoder_state

    def export_encoder_ckpt(self, model: RLTEncoderDecoder, path: str):
        """Export exactly the parameters consumed by ``RLTEncoderDecoder.encode``."""
        encoder_state = self._encoder_only_state(model.state_dict())
        torch.save(encoder_state, path)

    def export_encoder_from_checkpoint(self, checkpoint_path: str) -> None:
        """Derive the Stage-2 encoder package from the common full checkpoint."""
        full_model_path = os.path.join(checkpoint_path, "model.safetensors")
        encoder_path = os.path.join(checkpoint_path, "encoder_frozen.pt")
        state = load_file(full_model_path, device="cpu")
        encoder_state = self._encoder_only_state(state)
        if not encoder_state:
            raise RuntimeError(
                f"RLT encoder export found no encoder tensors in {full_model_path}"
            )
        torch.save(encoder_state, encoder_path)
        _logger.info(
            "Exported RLT encoder package (%d tensors) to %s",
            len(encoder_state),
            encoder_path,
        )
