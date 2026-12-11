import os
from typing import Dict, Optional

import torch

from wall_x.trainer.adapters.base_adapter import ModelAdapter
from wall_x.trainer.metrics.mfu import resolve_gpu_specs
from wall_x.utils.profile_zones import zone, Z


class PI0Adapter(ModelAdapter):
    """Adapter for PI0/PI05 flow-matching action models."""

    def __init__(self, *, cfg=None, logger=None, model_type=None):
        super().__init__(cfg=cfg, logger=logger, model_type=model_type)
        self._processor = None
        self._pi0_config = None
        self._avm_debug_printed = False

    # ---- processor ----
    def load_processor(self, action_statistic_dof):
        from transformers import AutoProcessor

        from wall_x.trainer.adapters.base_adapter import load_x2r_data_config

        processor = AutoProcessor.from_pretrained(
            self.cfg.model.processor_path, use_fast=True
        )
        self._processor = processor

        data_config = load_x2r_data_config(self.cfg)

        return {
            "processor": processor,
            "data_config": data_config,
            "tokenizer_mixin": None,
            "train_action_tokenizer": None,
            "val_action_tokenizer": None,
            "action_mapper": None,
            "num_added_tokens": None,
        }

    # ---- model ----
    def build_model_config(self):
        """PI0 does not use a separate JSON config file; return None."""
        return None

    def create_model(self, processor, tokenizer_mixin, model_config):
        from wall_x.model.pi0.pi0_pytorch import PI0Pytorch
        from wall_x.model.pi0.pi0_config import PI0Config

        m = self.cfg.model
        t = self.cfg.task
        d = self.cfg.distributed
        pi0_config = PI0Config(
            dtype=getattr(m, "dtype", "bfloat16"),
            batch_size=self.cfg.hyperparams.batch_size_per_gpu,
            paligemma_variant=m.paligemma_variant,
            action_expert_variant=m.action_expert_variant,
            pi05=m.pi05,
            use_state_string_representation=t.use_state_string_representation or m.pi05,
            action_dim=self.cfg.action_dim,
            action_horizon=t.action_horizon,
            max_token_len=m.max_token_len,
            max_state_dim=m.max_state_dim,
            max_action_dim=m.max_action_dim,
            proj_width=m.proj_width,
            num_steps=m.num_steps,
            max_delay=getattr(m, "max_delay", 0),
            mask_padded_action_loss=getattr(m, "mask_padded_action_loss", False),
            zero_padded_noise=getattr(m, "zero_padded_noise", False),
            include_padded_action_in_loss=getattr(
                m, "include_padded_action_in_loss", False
            ),
            attn_implementation=getattr(m, "attn_implementation", None),
            use_fused_projections=getattr(m, "use_fused_projections", True),
            use_batched_vision_encoder=getattr(m, "use_batched_vision_encoder", True),
            sdpa_force_flash_attn=getattr(m, "sdpa_force_flash_attn", False),
            sdpa_enable_gqa=getattr(m, "sdpa_enable_gqa", False),
            rope_backend=getattr(m, "rope_backend", "native"),
            use_fused_rmsnorm=getattr(m, "use_fused_rmsnorm", False),
            use_xcompute_adarms=getattr(m, "use_xcompute_adarms", False),
            use_fused_layernorm=getattr(m, "use_fused_layernorm", False),
            use_fused_geglu=getattr(m, "use_fused_geglu", False),
            dof_config=t.dof_config,
            agent_pos_config=t.agent_pos_config,
        )
        self._pi0_config = pi0_config

        model = PI0Pytorch(pi0_config)

        if d.use_gradient_checkpointing:
            num_layers = getattr(d, "gradient_checkpoint_num_layers", None)
            ckpt_vision = getattr(d, "gradient_checkpoint_vision_tower", True)
            model.gradient_checkpointing_enable(
                num_layers=num_layers, ckpt_vision_tower=ckpt_vision
            )
            if self.logger:
                self.logger.info(
                    "Enabled gradient checkpointing for PI0 model (num_layers=%s, ckpt_vision_tower=%s)",
                    num_layers if num_layers is not None else "all",
                    ckpt_vision,
                )

        return model

    def load_weights(self, model, normalizer_action, normalizer_propri, **kwargs):
        pretrained_path = self.cfg.model.pretrained_path
        if not pretrained_path:
            return model

        model_path = os.path.join(pretrained_path, "model.safetensors")
        if not os.path.exists(model_path):
            if self.logger:
                self.logger.info(
                    f"Pretrained weights not found at {model_path}, skipping"
                )
            return model

        from safetensors import safe_open

        state_dict = {}
        with safe_open(model_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                new_key = key
                if new_key.startswith("model."):
                    new_key = new_key[6:]

                if "paligemma_with_expert.paligemma.language_model.model." in new_key:
                    new_key = new_key.replace(
                        "paligemma_with_expert.paligemma.language_model.model.",
                        "paligemma_with_expert.paligemma.model.language_model.",
                        1,
                    )
                elif (
                    "paligemma_with_expert.paligemma.language_model.lm_head" in new_key
                ):
                    new_key = new_key.replace(
                        "paligemma_with_expert.paligemma.language_model.lm_head",
                        "paligemma_with_expert.paligemma.lm_head",
                        1,
                    )
                elif (
                    "paligemma_with_expert.paligemma.model.language_model.lm_head"
                    in new_key
                ):
                    new_key = new_key.replace(
                        "paligemma_with_expert.paligemma.model.language_model.lm_head",
                        "paligemma_with_expert.paligemma.lm_head",
                        1,
                    )
                elif (
                    "paligemma_with_expert.paligemma.multi_modal_projector." in new_key
                ):
                    new_key = new_key.replace(
                        "paligemma_with_expert.paligemma.multi_modal_projector.",
                        "paligemma_with_expert.paligemma.model.multi_modal_projector.",
                        1,
                    )
                elif (
                    "paligemma_with_expert.paligemma.vision_tower." in new_key
                    and "paligemma_with_expert.paligemma.model.vision_tower."
                    not in new_key
                ):
                    new_key = new_key.replace(
                        "paligemma_with_expert.paligemma.vision_tower.",
                        "paligemma_with_expert.paligemma.model.vision_tower.",
                        1,
                    )

                state_dict[new_key] = f.get_tensor(key)

        # Filter out shape-mismatched keys
        model_state = model.state_dict()
        skipped_keys = []
        for key in list(state_dict.keys()):
            if key in model_state and state_dict[key].shape != model_state[key].shape:
                skipped_keys.append(
                    f"{key}: checkpoint {state_dict[key].shape} vs model {model_state[key].shape}"
                )
                del state_dict[key]
        if skipped_keys and self.logger:
            self.logger.info(
                f"Skipped {len(skipped_keys)} shape-mismatched keys: {skipped_keys}"
            )

        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        matched = len(state_dict) - len(unexpected_keys)
        if self.logger:
            self.logger.info(
                f"Loaded pretrained PI0 weights from {pretrained_path} "
                f"(matched {matched}/{len(state_dict)} keys)"
            )
            if missing_keys:
                self.logger.info(
                    f"Missing keys: {len(missing_keys)} (sample: {missing_keys[:5]})"
                )
            if unexpected_keys:
                self.logger.info(
                    f"Unexpected keys: {len(unexpected_keys)} (sample: {unexpected_keys[:5]})"
                )

        # Merge legacy split q/k/v + gate/up checkpoint weights into the model's
        # fused projections. No-op when the checkpoint already has fused weights
        # or when the model uses split projections.
        merged = self._merge_fused_weights(model, state_dict)
        if merged and self.logger:
            self.logger.info(
                "Merged %s legacy split projections into fused tensors "
                "(qkv_proj/gate_up_proj)",
                merged,
            )
        return model

    @staticmethod
    def _merge_fused_weights(model, checkpoint_state_dict):
        """Merge legacy split weights into fused projections.

        ``load_state_dict(strict=False)`` silently skips split q_proj/k_proj/v_proj
        (or gate_proj/up_proj) when the model has fused qkv_proj (or gate_up_proj),
        leaving those tensors at their random init. Cat them here explicitly.

        Returns the number of fused tensors populated.
        """
        current_state = model.state_dict()
        updates: dict = {}

        for key in current_state:
            # QKV fusion: qkv_proj ← cat(q_proj, k_proj, v_proj) along dim 0.
            if key.endswith(".self_attn.qkv_proj.weight"):
                base = key[: -len(".qkv_proj.weight")]
                parts = [base + f".{n}.weight" for n in ("q_proj", "k_proj", "v_proj")]
                if all(p in checkpoint_state_dict for p in parts):
                    updates[key] = torch.cat(
                        [checkpoint_state_dict[p] for p in parts], dim=0
                    )
            elif key.endswith(".self_attn.qkv_proj.bias"):
                base = key[: -len(".qkv_proj.bias")]
                parts = [base + f".{n}.bias" for n in ("q_proj", "k_proj", "v_proj")]
                if all(p in checkpoint_state_dict for p in parts):
                    updates[key] = torch.cat(
                        [checkpoint_state_dict[p] for p in parts], dim=0
                    )
            # Gate+up fusion: gate_up_proj ← cat(gate_proj, up_proj) along dim 0.
            elif key.endswith(".mlp.gate_up_proj.weight"):
                base = key[: -len(".gate_up_proj.weight")]
                parts = [base + f".{n}.weight" for n in ("gate_proj", "up_proj")]
                if all(p in checkpoint_state_dict for p in parts):
                    updates[key] = torch.cat(
                        [checkpoint_state_dict[p] for p in parts], dim=0
                    )

        if updates:
            current_state.update(updates)
            model.load_state_dict(current_state, strict=False)
        return len(updates)

    # ---- FSDP wrapping ----
    def get_transformer_layer_cls(self):
        layer_classes = set()
        try:
            from wall_x.model.pi0.siglip.modeling_siglip import SiglipEncoderLayer

            layer_classes.add(SiglipEncoderLayer)
        except ImportError:
            pass
        return layer_classes if layer_classes else None

    # ---- dataset ----
    def load_dataset(self, data_config, processor, rank, world_size, **kwargs):
        dataset_type = getattr(self.cfg.data, "dataset_type", "x2robot_v1")
        if dataset_type == "x2robot_v2":
            import copy

            from wall_x.data import BuildContext, build_data

            resume_state = None
            if (kwargs.get("resume_indices") or kwargs.get("dataset_state")
                    or kwargs.get("training_checkpoint")):
                resume_state = {
                    "indices": kwargs.get("resume_indices"),
                    "dataset_state": kwargs.get("dataset_state"),
                    "training_checkpoint": kwargs.get("training_checkpoint"),
                }

            ctx = BuildContext(
                rank=rank,
                world_size=world_size,
                processor=processor,
                tokenizer_mixin=kwargs.get("tokenizer_mixin"),
                normalizer_action=copy.deepcopy(kwargs.get("normalizer_action")),
                normalizer_propri=copy.deepcopy(kwargs.get("normalizer_propri")),
                model_config=kwargs.get("model_config"),
                resume_state=resume_state,
            )
            bundle = build_data(self.cfg, ctx)
            # Stash the full bundle (non-breaking; callers still get the 3-tuple)
            # so consumers that want the held-out split — e.g.
            # RLTEncoderWarmupTrainer.val_loop — can reach bundle.val_loader /
            # val_iters without changing this method's return contract.
            self.last_data_bundle = bundle
            return bundle.dataset, bundle.train_loader, bundle.train_iters

        from wall_x.data import data_backend

        normalizer_action = kwargs.get("normalizer_action")
        normalizer_propri = kwargs.get("normalizer_propri")

        episode_start_index = 0
        multimodal_episode_start_index = 0
        resume_indices = kwargs.get("resume_indices")
        if resume_indices is not None:
            episode_start_index = resume_indices["episode_start_index"]
            multimodal_episode_start_index = resume_indices[
                "multimodal_episode_start_index"
            ]

        if data_config["multimodal_data_ratio"] == 1:
            primary_pool_start_index = multimodal_episode_start_index
            secondary_pool_start_index = episode_start_index
        else:
            primary_pool_start_index = episode_start_index
            secondary_pool_start_index = multimodal_episode_start_index

        dataset = data_backend().load_pi0_dataset(
            data_config=data_config,
            processor=processor,
            normalizer_action=normalizer_action,
            normalizer_propri=normalizer_propri,
            primary_pool_start_index=primary_pool_start_index,
            secondary_pool_start_index=secondary_pool_start_index,
            rank=rank,
            world_size=world_size,
        )
        train_dataloader = dataset.get_train_dataloader()
        train_num = dataset.global_train_iters.value
        return dataset, train_dataloader, train_num

    # ---- forward / loss ----
    def forward(self, model, batch, **kwargs):
        from wall_x.model.pi0.data_converter import convert_wallx_to_observation

        device = next(model.parameters()).device
        pi0_config = self._pi0_config

        with zone(Z.ADAPTER_CONVERT_OBSERVATION):
            observation = convert_wallx_to_observation(
                batch,
                self._processor,
                pi0_config,
                device=device,
                mode="train",
            )

        with zone(Z.ADAPTER_ACTION_PREPARE):
            actions = batch.get("action_chunk")
            if actions is None:
                raise KeyError(
                    f"Could not find 'action_chunk' in batch. "
                    f"Available keys: {list(batch.keys())}"
                )
            actions = actions.to(device)

            if actions.shape[-1] < pi0_config.max_action_dim:
                pad_size = pi0_config.max_action_dim - actions.shape[-1]
                actions = torch.cat(
                    [
                        actions,
                        torch.zeros(
                            *actions.shape[:-1], pad_size, device=actions.device
                        ),
                    ],
                    dim=-1,
                )
            elif actions.shape[-1] > pi0_config.max_action_dim:
                actions = actions[:, :, : pi0_config.max_action_dim]

        # action_valid_mask: dataset v2 ActionProcessor emits this [B, ah]
        # bool mask flagging real (non-padded) timesteps. Only consumed when
        # pi0_config.mask_padded_action_loss is True; otherwise model treats
        # all timesteps as valid.
        raw_avm = batch.get("action_valid_mask")
        action_valid_mask = raw_avm if pi0_config.mask_padded_action_loss else None
        if action_valid_mask is not None:
            action_valid_mask = action_valid_mask.to(device=actions.device)

        # One-shot wiring check: confirm dataset emits mask, switch is on, and
        # shape lines up with action_chunk. Fires only on first forward call.
        if not self._avm_debug_printed:
            self._avm_debug_printed = True
            rank = int(os.environ.get("RANK", "0"))
            if rank == 0 and self.logger:
                switch = bool(pi0_config.mask_padded_action_loss)
                if raw_avm is None:
                    self.logger.info(
                        "[avm-debug] action_valid_mask NOT in batch "
                        "(mask_padded_action_loss=%s). Batch keys: %s",
                        switch,
                        sorted(batch.keys()),
                    )
                else:
                    avm_cpu = raw_avm.detach().cpu()
                    valid_per_sample = avm_cpu.sum(dim=-1).tolist()
                    n_full = sum(v == avm_cpu.shape[-1] for v in valid_per_sample)
                    n_partial = sum(0 < v < avm_cpu.shape[-1] for v in valid_per_sample)
                    n_empty = sum(v == 0 for v in valid_per_sample)
                    self.logger.info(
                        "[avm-debug] action_valid_mask shape=%s dtype=%s "
                        "action_chunk shape=%s mask_padded_action_loss=%s "
                        "consumed=%s valid_per_sample=%s "
                        "(full=%s, partial=%s, empty=%s)",
                        tuple(avm_cpu.shape),
                        avm_cpu.dtype,
                        tuple(actions.shape),
                        switch,
                        action_valid_mask is not None,
                        valid_per_sample,
                        n_full,
                        n_partial,
                        n_empty,
                    )

        losses = model(
            observation,
            actions,
            max_delay=pi0_config.max_delay,
            action_valid_mask=action_valid_mask,
        )
        scalar_loss = losses.mean()

        return {"loss": scalar_loss, "flow_loss": scalar_loss}

    def extract_loss(self, outputs):
        return outputs["loss"]

    def extract_image_embeddings(self, model, batch: dict) -> torch.Tensor:
        """Frozen Pi 0.5 forward: vision tower + Gemma trunk, return z_images (B, 768, 2048).

        Caller convention:
          batch 必须经 self.load_processor() 提供的 processor 走数据 pipeline;
          禁止 caller 自己拼 raw batch 绕过 processor.
        """
        from wall_x.model.pi0.data_converter import convert_wallx_to_observation

        device = next(model.parameters()).device
        observation = convert_wallx_to_observation(
            batch,
            self._processor,
            self._pi0_config,
            device=device,
            mode="train",
        )
        # Same device-push as extract_image_embeddings_and_sample_ref —
        # convert_wallx_to_observation's mode='train' raw path doesn't push
        # images/image_masks to device.
        for k, v in list(observation.images.items()):
            if torch.is_tensor(v) and v.device != device:
                observation.images[k] = v.to(device)
        for k, v in list(observation.image_masks.items()):
            if torch.is_tensor(v) and v.device != device:
                observation.image_masks[k] = v.to(device)
        return model.extract_image_token_trunk_output(observation)

    def extract_image_embeddings_and_sample_ref(
        self,
        model,
        batch: dict,
        *,
        sample_seed: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """Frozen Pi 0.5 forward + flow matching sampling; 共享 trunk forward.

        Sampling:
          sample_seed=None (DEFAULT): STOCHASTIC
          sample_seed=<int>: deterministic

        Note: convert_wallx_to_observation with mode='train' (which we use to
        match the SL pipeline / batched-obs schema) skips its per-image normalize
        + device-push branch. We push images / image_masks to ``device`` here so
        Pi 0.5's embed_prefix doesn't fail on cpu/cuda mask cat. (state +
        tokenized_prompt are pushed by convert_wallx_to_observation itself.)
        """
        from wall_x.model.pi0.data_converter import convert_wallx_to_observation

        device = next(model.parameters()).device
        observation = convert_wallx_to_observation(
            batch,
            self._processor,
            self._pi0_config,
            device=device,
            mode="train",
        )
        # Push images and masks to device only — do NOT change dtype.
        # Pi 0.5 uses mixed precision: vision_tower (SigLIP) weights are kept
        # in float32 (patch_embedding + all LayerNorm params; see
        # gemma_pytorch.py:106-117 params_to_keep_float32).  The vision_tower
        # forward expects float32 pixel_values — casting images to bf16 causes
        # "expected scalar type Float but found BFloat16" inside vision_tower.
        # _build_wallx_batch in RLTTD3Adapter already produces float32 tensors,
        # which is the correct dtype for the SigLIP path.
        for k, v in list(observation.images.items()):
            if torch.is_tensor(v) and v.device != device:
                observation.images[k] = v.to(device=device)
        for k, v in list(observation.image_masks.items()):
            if torch.is_tensor(v) and v.device != device:
                observation.image_masks[k] = v.to(device)
        return model.extract_and_sample(observation, sample_seed=sample_seed)

    # ---- MFU (Megatron-style analytical) ----
    def compute_mfu(self, model, step_time_seconds):
        """Per-rank analytical Model FLOPs Utilization for PI0/PI05.

        Pipeline contract (fsdp_trainer.training_log): return None to skip,
        else dict with keys ``mfu`` / ``flops_per_step_T`` / ``flops_forward_T``.

        Conventions:
        - Per-GPU samples / step = batch_size_per_gpu × grad_accum
          (step_time spans all micro-batches inside one optim step).
        - MFU = 3× forward FLOPs (1 fwd + 2 bwd: weight grad + data grad).
          Extra recompute from gradient checkpoint is *not* counted — caller
          can derive HFU offline if desired.
        - Hardcoded NUM_CAMERAS=3 matches pi05 sf datasets (face / 2 wrists).
        """
        if step_time_seconds <= 0:
            return None
        try:
            m = self.cfg.model
            t = self.cfg.task
            h = self.cfg.hyperparams

            if (
                m.paligemma_variant != "gemma_2b"
                or m.action_expert_variant != "gemma_300m"
            ):
                return None

            SIGLIP = dict(
                num_layers=27,
                hidden=1152,
                ffn=4304,
                num_heads=16,
                num_kv_heads=16,
                head_dim=72,
                mlp_matmuls=2,
                image_size=224,
                patch_size=14,
            )
            GEMMA_2B = dict(
                num_layers=18,
                hidden=2048,
                ffn=16384,
                num_heads=8,
                num_kv_heads=1,
                head_dim=256,
                mlp_matmuls=3,
            )
            GEMMA_300M = dict(
                num_layers=18,
                hidden=1024,
                ffn=4096,
                num_heads=8,
                num_kv_heads=1,
                head_dim=256,
                mlp_matmuls=3,
            )

            def per_token_layer(cfg):
                qkv = (
                    2
                    * cfg["hidden"]
                    * (cfg["num_heads"] + 2 * cfg["num_kv_heads"])
                    * cfg["head_dim"]
                )
                o = 2 * cfg["hidden"] * cfg["num_heads"] * cfg["head_dim"]
                mlp = cfg["mlp_matmuls"] * 2 * cfg["hidden"] * cfg["ffn"]
                return qkv + o + mlp

            def attn_seq2(q_tok, kv_tok, num_heads, head_dim):
                return 4 * q_tok * kv_tok * num_heads * head_dim

            num_cameras = len(m.image_keys)
            patches = (SIGLIP["image_size"] // SIGLIP["patch_size"]) ** 2
            image_tokens = num_cameras * patches
            text_tokens = int(m.max_token_len)
            action_tokens = int(t.action_horizon)
            vlm_seq = image_tokens + text_tokens
            joint_seq = vlm_seq + action_tokens

            siglip_per_cam = SIGLIP["num_layers"] * (
                patches * per_token_layer(SIGLIP)
                + attn_seq2(patches, patches, SIGLIP["num_heads"], SIGLIP["head_dim"])
            )
            siglip_total = num_cameras * siglip_per_cam

            mm_proj = 2 * image_tokens * SIGLIP["hidden"] * GEMMA_2B["hidden"]

            g2b_matmul = GEMMA_2B["num_layers"] * vlm_seq * per_token_layer(GEMMA_2B)
            g2b_attn = GEMMA_2B["num_layers"] * attn_seq2(
                vlm_seq, joint_seq, GEMMA_2B["num_heads"], GEMMA_2B["head_dim"]
            )

            act_matmul = (
                GEMMA_300M["num_layers"] * action_tokens * per_token_layer(GEMMA_300M)
            )
            act_attn = GEMMA_300M["num_layers"] * attn_seq2(
                action_tokens,
                joint_seq,
                GEMMA_300M["num_heads"],
                GEMMA_300M["head_dim"],
            )

            fwd_per_sample = (
                siglip_total + mm_proj + g2b_matmul + g2b_attn + act_matmul + act_attn
            )

            bs_per_step = int(h.batch_size_per_gpu) * int(
                getattr(h, "gradient_accumulation_steps", 1)
            )
            fwd_per_step = bs_per_step * fwd_per_sample
            flops_per_step = 3.0 * fwd_per_step

            peak_flops = resolve_gpu_specs().peak_flops
            if peak_flops <= 0:
                return None
            mfu = flops_per_step / (step_time_seconds * peak_flops)

            return {
                "mfu": mfu,
                "flops_per_step_T": flops_per_step / 1e12,
                "flops_forward_T": fwd_per_step / 1e12,
            }
        except Exception as e:
            if self.logger:
                self.logger.debug("compute_mfu failed: %s", e, exc_info=True)
            return None

    # ---- optional hooks ----
    @staticmethod
    def log_attention_implementation(logger, model):
        pass

    def _load_episode_indices(self, checkpoint_path, rank):
        is_incomplete_epoch = False
        episode_start_index = 0
        multimodal_episode_start_index = 0

        episode_path = os.path.join(
            checkpoint_path, f"episode_start_index_rank_{rank}.pth"
        )
        if os.path.exists(episode_path):
            episode_start_index = torch.load(episode_path)["episode_start_index"]
            is_incomplete_epoch = True

        multimodal_episode_path = os.path.join(
            checkpoint_path, f"multimodal_episode_start_index_rank_{rank}.pth"
        )
        if os.path.exists(multimodal_episode_path):
            multimodal_episode_start_index = torch.load(multimodal_episode_path)[
                "multimodal_episode_start_index"
            ]
            is_incomplete_epoch = True

        if self.logger:
            self.logger.info(
                f"Resume from checkpoint: episode_start_index: {episode_start_index}, "
                f"multimodal_episode_start_index: {multimodal_episode_start_index}, "
                f"from {checkpoint_path}"
            )
        return {
            "episode_start_index": episode_start_index,
            "multimodal_episode_start_index": multimodal_episode_start_index,
            "is_incomplete_epoch": is_incomplete_epoch,
        }
