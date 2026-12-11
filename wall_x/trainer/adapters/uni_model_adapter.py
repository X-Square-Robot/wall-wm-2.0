"""uni adapter for the shared Wall-X training lifecycle."""

import torch

from wall_x.model.uni.config import UniModelConfig
from wall_x.model.uni.module import UniTrainModule, default_device
from wall_x.trainer.adapters.base_adapter import ModelAdapter
from wall_x.trainer.fsdp_trainer.frozen_input_prefetch import PREFETCHED_INPUTS_KEY
from wall_x.trainer.metrics.module_performance import (
    ModulePerformanceSpec,
    linear_flops,
    tensor_rows,
)


def _uni_block_flops(module, args, kwargs, output):
    del kwargs, output
    if not args or not torch.is_tensor(args[0]):
        return 0.0
    hidden = args[0]
    flops = linear_flops(module, tensor_rows(hidden))
    if len(args) > 1 and torch.is_tensor(args[1]) and args[1].ndim >= 2:
        context = args[1]
        flops += (
            4.0 * hidden.shape[0] * hidden.shape[1] * context.shape[1]
            * hidden.shape[-1]
        )
    return flops


def _uni_text_flops(module, args, kwargs, output):
    del kwargs, output
    return linear_flops(module, tensor_rows(args[0]) if args else 0)


def _uni_mot_flops(module, args, kwargs, output):
    del output
    if len(args) < 2 or not isinstance(args[0], dict) or not isinstance(args[1], dict):
        return 0.0
    video, action = args[0], args[1]
    video_tokens, action_tokens = video["tokens"], action["tokens"]
    batch, sv, dv = map(int, video_tokens.shape)
    sa, da = int(action_tokens.shape[1]), int(action_tokens.shape[-1])
    video_expert, action_expert = module.mixtures["video"], module.mixtures["action"]
    flops = linear_flops(video_expert.blocks, batch * sv)
    flops += linear_flops(action_expert.blocks, batch * sa)
    history_cache = kwargs.get(
        "history_cache", args[5] if len(args) > 5 else None
    )
    history = 0
    if history_cache:
        history = int(history_cache[0]["k"].shape[1])
    action_reads_history = bool(
        kwargs.get(
            "action_reads_history", args[7] if len(args) > 7 else False
        )
    )
    action_history = history if action_reads_history else 0
    layers = len(video_expert.blocks)
    flops += layers * 4.0 * batch * (
        dv * sv * (sv + sa + history)
        + da * sa * (sv + sa + action_history)
    )
    return flops


class UniAdapter(ModelAdapter):
    MODEL_TYPE = "uni"

    def __init__(self, *, cfg=None, logger=None, model_type=None):
        super().__init__(cfg=cfg, logger=logger, model_type=model_type)
        if not isinstance(cfg.model, UniModelConfig):
            raise TypeError("uni requires UniModelConfig")
        if cfg.action_dim != cfg.model.action_dim:
            raise ValueError(
                f"task DOF sum ({cfg.action_dim}) != model.action_dim ({cfg.model.action_dim})"
            )
        self._device = default_device()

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
        return {
            "model": self.cfg.model.legacy_model_dict(),
            "data": dict(self.cfg._raw_data or {}),
        }

    def create_model(self, processor, tokenizer_mixin, model_config):
        del processor, tokenizer_mixin
        from wall_x.model.uni.runtime.config import build_model

        chunk_ar = build_model(model_config, device=self._device)
        model = UniTrainModule(
            chunk_ar,
            reshard_after_forward=self.cfg.model.optimizations.fsdp_reshard_after_forward,
        )
        if self.cfg.model.optimizations.compile_mot:
            chunk_ar.mot.forward = torch.compile(chunk_ar.mot.forward, dynamic=False)
            chunk_ar.mot.prefill_history = torch.compile(
                chunk_ar.mot.prefill_history, dynamic=False
            )
        return model

    def load_weights(self, model, normalizer_action, normalizer_propri, **kwargs):
        # build_model performs the source runtime's strict asset loading. A
        # later single-file resume is handled by the common checkpoint layer.
        del model, normalizer_action, normalizer_propri, kwargs

    def get_transformer_layer_cls(self):
        return ()

    def get_module_performance_specs(self, model):
        chunk = self._chunk_ar(model)
        video, action = chunk.mot.mixtures["video"], chunk.mot.mixtures["action"]
        specs = [
            ModulePerformanceSpec(
                "uni.mot", (chunk.mot,), flops_fn=_uni_mot_flops,
                flops_scope="linear_and_mixed_attention_dense_estimate", nested=False,
                backward=False,
            ),
        ]
        # Inductor inlines the internal blocks. Registering Python hooks on
        # them would emit misleading zero-call records, so compiled mode keeps
        # only the reliable outer MoT boundary. Eager diagnostics expose both
        # expert families with measured forward/backward events.
        if not self.cfg.model.optimizations.compile_mot:
            # UniCore manually decomposes blocks for mixed attention;
            # block(...) itself is never called. Instrument the real post-
            # attention execution units instead of empty block containers.
            for expert_name, expert in (("video", video), ("action", action)):
                specs.extend([
                    ModulePerformanceSpec(
                        f"uni.{expert_name}.self_attention_output",
                        tuple(block.self_attn.o for block in expert.blocks),
                        flops_fn=_uni_block_flops,
                        flops_scope="self_attention_output_linear", nested=True,
                    ),
                    ModulePerformanceSpec(
                        f"uni.{expert_name}.ffn",
                        tuple(block.ffn for block in expert.blocks),
                        flops_fn=_uni_block_flops,
                        flops_scope="ffn_linear", nested=True,
                    ),
                ])
                # Fused QKV also decomposes cross-attention and invokes only
                # its output projection. The unfused path calls the module.
                cross_modules = (
                    tuple(block.cross_attn.o for block in expert.blocks)
                    if chunk.mot.fuse_qkv
                    else tuple(block.cross_attn for block in expert.blocks)
                )
                specs.append(
                    ModulePerformanceSpec(
                        f"uni.{expert_name}.cross_attention_output",
                        cross_modules, flops_fn=_uni_block_flops,
                        flops_scope=(
                            "cross_attention_output_linear" if chunk.mot.fuse_qkv
                            else "cross_attention_linear_and_scores"
                        ),
                        nested=True,
                    )
                )
        specs.extend([
            ModulePerformanceSpec(
                "uni.text_encoder", (chunk.text_encoder,),
                flops_fn=_uni_text_flops, flops_scope="encoder_dense_linear",
                backward=False, nested=True,
            ),
        ])
        vae = getattr(chunk.vae, "model", chunk.vae)
        if callable(getattr(vae, "encode", None)):
            specs.append(
                ModulePerformanceSpec(
                    "uni.vae.encode", (vae,), backward=False,
                    flops_scope="timing_only_conv_encoder", nested=True,
                    method_name="encode",
                )
            )
        return specs

    @staticmethod
    def log_attention_implementation(logger, model):
        del logger, model


    def convert_to_mix_precision_hint(
        self, model, *, device, use_fsdp=None, backend=None, log_fn=None,
    ):
        del use_fsdp, backend, log_fn
        # Match the source trainer exactly: FP32 master parameters for every
        # trainable floating-point tensor, with BF16/FP32 forward compute and
        # reduction selected by the common FSDP policy. Frozen codecs retain
        # their configured dtype and remain outside the trainable state.
        for parameter in model.parameters():
            if parameter.requires_grad and parameter.is_floating_point():
                parameter.data = parameter.data.float()
        model.to(device)

    def load_dataset(self, data_config, processor, rank, world_size, **kwargs):
        del data_config, processor
        from wall_x.data.backends.uni.build import build_uni_dataloader

        return build_uni_dataloader(
            self.cfg,
            model=self._model_for_data,
            rank=rank,
            world_size=world_size,
            dataset_state=kwargs.get("dataset_state"),
        )

    @property
    def _model_for_data(self):
        # DataLoader collation needs only lightweight cache/history fields, not
        # the trainable model. This also keeps worker payloads small/picklable.
        from wall_x.data.backends.uni.build import UniBatchSpec

        return UniBatchSpec(
            num_history_frames=self.cfg.model.num_history_frames,
            history_sampling=self.cfg.model.history_sampling,
            vae_latent_cache_size=self.cfg.model.optimizations.vae_latent_cache_size,
        )

    def _chunk_ar(self, model):
        module = model.module if hasattr(model, "module") else model
        return module.chunk_ar

    def forward(self, model, batch, **kwargs):
        del kwargs
        sample = dict(batch)
        tasks = sample.pop("_uni_tasks")
        next_cursor = int(sample.pop("_uni_next_cursor"))
        prefetched = sample.pop(PREFETCHED_INPUTS_KEY, None)
        prompts = sample.pop("prompts")
        if prefetched is None:
            context, context_mask = self._chunk_ar(model).encode_prompt(prompts)
        else:
            context, context_mask = prefetched["context"], prefetched["context_mask"]
        sample["context"], sample["context_mask"] = context, context_mask
        loss, metrics = model(sample, tasks)
        module = model.module if hasattr(model, "module") else model
        module._tva_sample_cursor.fill_(next_cursor)
        return {"total_loss": loss, "uni_metrics": metrics}

    def extract_loss(self, outputs):
        return outputs["total_loss"]

    def collect_output_stats(
        self, outputs, step_stats, reduce_tensor_fn, true_gather_fn, tokenizer_mixin=None,
    ):
        del true_gather_fn, tokenizer_mixin
        metrics = outputs["uni_metrics"]
        loss = outputs["total_loss"]
        for key in sorted(metrics):
            value = metrics[key]
            if not torch.is_tensor(value):
                value = torch.tensor(float(value), device=loss.device)
            else:
                # H0 history_len is created on CPU by the source runtime;
                # NCCL reductions must use the training device on every rank.
                value = value.to(device=loss.device)
            step_stats[key] = reduce_tensor_fn(value.detach()).item()
        step_stats["video_loss"] = step_stats["loss_video"]
        step_stats["action_loss"] = step_stats["loss_action"]

    def supports_prefetched_inputs(self, model):
        del model
        return True

    def build_prefetched_inputs(self, model, batch):
        context, context_mask = self._chunk_ar(model).encode_prompt(batch["prompts"])
        return {"context": context, "context_mask": context_mask}

    def prepare_prefetched_inputs(self, model, batch, device):
        del model, device
        return batch

    @property
    def default_action_lr_keywords(self):
        return ["action_expert", "mixtures.action"]
