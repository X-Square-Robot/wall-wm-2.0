# Extracted/adapted for standalone uni; see docs/THIRD_PARTY_NOTICES.md.
"""Fixed H32 video/action flow model, independent of the chunk-AR runtime."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as torch_checkpoint
from torch.autograd.profiler import record_function
import hashlib
import time
from collections import OrderedDict

from wall_x.model.uni.runtime.core.models.action_dit import ActionDiT
from wall_x.model.uni.runtime.core.models.helpers.loader import load_wan22_ti2v_5b_components
from wall_x.model.uni.runtime.core.models.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
from wall_x.model.uni.runtime.core.models.wan_video_dit import flash_attention, modulate, rope_apply
from wall_x.model.uni.runtime.core.tva_tasks import normalize_tva_sample_tasks


TASK_ROLES = {
    # predicts_video, predicts_action, video_reads_action, action_reads_full_video
    'ti2a': (False, True, False, False),
    'ti2va': (True, True, True, True),
    'ti2v': (True, False, False, False),
    'tia2v': (True, False, True, True),
    'tiv2a': (False, True, False, True),
}


def task_payload(tasks, batch_size, device):
    tasks = normalize_tva_sample_tasks(tasks, batch_size)
    roles = torch.tensor([TASK_ROLES[name] for name in tasks], device=device, dtype=torch.bool)
    return dict(zip(('predicts_video', 'predicts_action', 'video_reads_action',
                     'action_reads_full_video'), roles.unbind(1)), tasks=tasks)


class UniCore(nn.Module):
    def __init__(self, video, action, checkpoint_attention=True):
        super().__init__()
        assert len(video.blocks) == len(action.blocks)
        assert video.num_heads == action.num_heads
        assert video.attn_head_dim == action.attn_head_dim
        self.mixtures = nn.ModuleDict({'video': video, 'action': action})
        self.action_branch_embedding = nn.Parameter(torch.zeros(2, action.hidden_dim))
        self.checkpoint_attention = checkpoint_attention
        self.fuse_qkv = False
        self.history_trainable = False
        self.history_attention_mode = 'causal'

    def _attention_io(self, block, x, freqs, t_mod):
        axis = 2 if t_mod.ndim == 4 else 1
        values = (block.modulation.to(t_mod) + t_mod).chunk(6, dim=axis)
        if axis == 2:
            values = tuple(value.squeeze(2) for value in values)
        shift, scale, gate, shift_mlp, scale_mlp, gate_mlp = values
        normed = modulate(block.norm1(x), shift, scale)
        if self.fuse_qkv:
            attention = block.self_attn
            weight = torch.cat((attention.q.weight, attention.k.weight, attention.v.weight), dim=0)
            bias = (torch.cat((attention.q.bias, attention.k.bias, attention.v.bias), dim=0)
                    if attention.q.bias is not None else None)
            q, k, v = F.linear(normed, weight, bias).split(attention.attn_hidden_dim, dim=-1)
        else:
            q = block.self_attn.q(normed)
            k = block.self_attn.k(normed)
            v = block.self_attn.v(normed)
        q = rope_apply(block.self_attn.norm_q(q), freqs, block.num_heads)
        k = rope_apply(block.self_attn.norm_k(k), freqs, block.num_heads)
        return q, k, v, (x, gate, shift_mlp, scale_mlp, gate_mlp)

    def _post_attention(self, block, mixed, residual, context, context_mask, checkpoint):
        def post(mixed, x, gate, shift, scale, gate_mlp):
            x = block.gate(x, gate, block.self_attn.o(mixed))
            mask = context_mask.unsqueeze(1) if context_mask.ndim == 3 else context_mask
            normed = block.norm3(x)
            if self.fuse_qkv:
                attention = block.cross_attn
                q = attention.norm_q(attention.q(normed))
                weight = torch.cat((attention.k.weight, attention.v.weight), dim=0)
                bias = (torch.cat((attention.k.bias, attention.v.bias), dim=0)
                        if attention.k.bias is not None else None)
                k, v = F.linear(context, weight, bias).split(attention.attn_hidden_dim, dim=-1)
                k = attention.norm_k(k)
                mixed_context = flash_attention(
                    q=q, k=k, v=v, num_heads=attention.num_heads, ctx_mask=mask)
                x = x + attention.o(mixed_context)
            else:
                x = x + block.cross_attn(normed, context, ctx_mask=mask)
            return block.gate(x, gate_mlp, block.ffn(modulate(block.norm2(x), shift, scale)))

        if checkpoint and self.training:
            return torch_checkpoint.checkpoint(post, mixed, *residual, use_reentrant=False)
        return post(mixed, *residual)

    def prefill_history(self, video, frame_valid):
        """Prefill H5 memory once; PT detaches K/V and SFT retains its graph."""
        video_expert = self.mixtures['video']
        x_video = video['tokens']
        b, seq_len = x_video.shape[:2]
        tokens_per_frame = int(video['meta']['tokens_per_frame'])
        num_frames = int(video['meta']['grid_size'][0])
        assert tuple(frame_valid.shape) == (b, num_frames)
        frame_ids = torch.arange(num_frames, device=x_video.device)
        frame_mask = frame_ids[:, None] >= frame_ids[None, :]
        if self.history_attention_mode == 'bidirectional':
            frame_mask = torch.ones_like(frame_mask)
        frame_mask = (
            frame_mask[None]
            & frame_valid[:, :, None]
            & frame_valid[:, None, :]
        )
        keep = frame_mask.repeat_interleave(tokens_per_frame, dim=1)
        keep = keep.repeat_interleave(tokens_per_frame, dim=2)
        assert tuple(keep.shape) == (b, seq_len, seq_len)

        def attend(q, k, v):
            return flash_attention(
                q=q, k=k, v=v, num_heads=video_expert.num_heads, ctx_mask=keep)

        cache = []
        for video_block in video_expert.blocks:
            q, k, v, residual = self._attention_io(
                video_block, x_video, video['freqs'], video['t_mod'])
            if self.history_trainable and self.checkpoint_attention and self.training:
                mixed = torch_checkpoint.checkpoint(attend, q, k, v, use_reentrant=False)
            else:
                mixed = attend(q, k, v)
            x_video = self._post_attention(
                video_block, mixed, residual, video['context'], video['context_mask'],
                self.history_trainable and video_expert.use_gradient_checkpointing)
            if self.history_trainable:
                cache.append({'k': k, 'v': v})
            else:
                cache.append({'k': k.detach(), 'v': v.detach()})
        return cache

    def forward(self, video, action, roles, action_valid, video_valid,
                history_cache=None, history_key_valid=None,
                action_reads_history=False):
        """
        video/action: pre_dit dictionaries with tokens, freqs, t_mod and text context.
        action_valid: [B,32]; video_valid: [B,Sv], used by action queries only.
        """
        video_expert, action_expert = self.mixtures['video'], self.mixtures['action']
        x_video = video['tokens']
        x_action = action['tokens'] + self.action_branch_embedding[1].to(action['tokens']).view(1, 1, -1)
        b, sv = x_video.shape[:2]
        sa = x_action.shape[1]
        first = int(video['meta']['tokens_per_frame'])
        assert sv == 3 * first and sa == 32

        # observed-frame queries never read generated video or action!
        mask = torch.zeros(b, sv + sa, sv + sa, device=x_video.device, dtype=torch.bool)
        mask[:, :sv, :sv] = video_expert.build_video_to_video_mask(
            video_seq_len=sv, video_tokens_per_frame=first, device=x_video.device)
        mask[:, first:sv, sv:] = (
            roles['video_reads_action'][:, None, None] & action_valid[:, None, :])
        visible_video = video_valid & (
            roles['action_reads_full_video'][:, None]
            | (torch.arange(sv, device=x_video.device)[None] < first))
        mask[:, sv:, :sv] = visible_video[:, None, :]
        mask[:, sv:, sv:] = action_valid[:, None, :]

        # One visibility contract; append history keys without adding queries.
        video_mask, action_mask = mask[:, :sv].contiguous(), mask[:, sv:].contiguous()
        history_seq_len = 0
        if history_cache is not None:
            if len(history_cache) != len(video_expert.blocks):
                raise ValueError('History cache layer count does not match uni core')
            history_seq_len = int(history_cache[0]['k'].shape[1])
            if history_key_valid is None or tuple(history_key_valid.shape) != (b, history_seq_len):
                shape = None if history_key_valid is None else tuple(history_key_valid.shape)
                raise ValueError(f'History key mask must be [B,S], got {shape}')
            history_video_mask = history_key_valid[:, None, :].expand(-1, sv, -1)
            video_mask = torch.cat((history_video_mask, video_mask), dim=2).contiguous()
            if action_reads_history:
                history_action_mask = history_key_valid[:, None, :].expand(-1, sa, -1)
                action_mask = torch.cat((history_action_mask, action_mask), dim=2).contiguous()

        def attend(q, k, v, keep):
            return flash_attention(q=q, k=k, v=v, num_heads=video_expert.num_heads, ctx_mask=keep)

        def mixed_attention(q, keys, values, keep):
            k, v = torch.cat(keys, dim=1), torch.cat(values, dim=1)
            if self.checkpoint_attention and self.training:
                return torch_checkpoint.checkpoint(attend, q, k, v, keep, use_reentrant=False)
            return attend(q, k, v, keep)

        for layer_index, (video_block, action_block) in enumerate(
                zip(video_expert.blocks, action_expert.blocks)):
            qv, kv, vv, rv = self._attention_io(video_block, x_video, video['freqs'], video['t_mod'])
            qa, ka, va, ra = self._attention_io(action_block, x_action, action['freqs'], action['t_mod'])
            video_keys, video_values = (kv, ka), (vv, va)
            action_keys, action_values = (kv, ka), (vv, va)
            if history_seq_len:
                hist_k = history_cache[layer_index]['k'].to(kv)
                hist_v = history_cache[layer_index]['v'].to(vv)
                video_keys, video_values = (hist_k, kv, ka), (hist_v, vv, va)
                if action_reads_history:
                    action_keys, action_values = (hist_k, kv, ka), (hist_v, vv, va)
            mixed_video = mixed_attention(qv, video_keys, video_values, video_mask)
            x_video = self._post_attention(
                video_block, mixed_video, rv, video['context'], video['context_mask'],
                video_expert.use_gradient_checkpointing)
            mixed_action = mixed_attention(qa, action_keys, action_values, action_mask)
            x_action = self._post_attention(
                action_block, mixed_action, ra, action['context'], action['context_mask'],
                action_expert.use_gradient_checkpointing)
        return x_video, x_action


class UniModel(nn.Module):
    implementation = 'uni'

    def __init__(self, video_expert, action_expert, vae, text_encoder, tokenizer,
                 text_dim=4096, device='cpu', torch_dtype=torch.bfloat16):
        super().__init__()
        self.mot = UniCore(video_expert, action_expert).to(device=device)
        # Frozen codecs are external assets, never training/checkpoint parameters.
        object.__setattr__(self, 'vae', vae)
        object.__setattr__(self, 'text_encoder', text_encoder)
        self.tokenizer = tokenizer
        self.vae.eval().requires_grad_(False)
        self.text_encoder.eval().requires_grad_(False)
        self.text_dim = text_dim
        self.device, self.torch_dtype = torch.device(device), torch_dtype
        self.action_chunk_size = self.action_horizon = 32
        self.vae_encode_batched, self.vae_encode_batch_size = True, None
        self.prompt_cache_size = 0
        self.vae_latent_cache_size = 0
        self._prompt_cache = OrderedDict()
        self._vae_latent_cache = OrderedDict()
        self.train_video_scheduler = WanContinuousFlowMatchScheduler(1000, 5.0)
        self.train_action_scheduler = WanContinuousFlowMatchScheduler(1000, 5.0)
        self.infer_video_scheduler = WanContinuousFlowMatchScheduler(1000, 5.0)
        self.infer_action_scheduler = WanContinuousFlowMatchScheduler(1000, 5.0)
        self.num_history_frames = 0
        self.history_interval = 32
        self.action_video_read_mode = 'current_only'
        self.history_trainable = False
        self.history_sampling = 'sparse'

        # NOTE: the historical frozen proprio/visual projections never enter this graph!

    @property
    def video_expert(self):
        return self.mot.mixtures['video']

    @property
    def action_expert(self):
        return self.mot.mixtures['action']

    @property
    def dit(self):
        return self.mot

    def configure_history(self, num_history_frames=0, history_interval=32,
                          action_video_read_mode='current_only', history_trainable=False,
                          history_attention_mode='causal', history_sampling='sparse'):
        num_history_frames = int(num_history_frames)
        history_interval = int(history_interval)
        action_video_read_mode = str(action_video_read_mode)
        if num_history_frames not in (0, 5):
            raise ValueError('uni history supports H0 or H5')
        if num_history_frames == 5 and history_interval != 32:
            raise ValueError('uni H5 requires history_interval=32')
        if action_video_read_mode not in ('current_only', 'history_current'):
            raise ValueError('action_video_read_mode must be current_only or history_current')
        if num_history_frames == 0 and action_video_read_mode != 'current_only':
            raise ValueError('H0 uni requires action_video_read_mode=current_only')
        if history_attention_mode not in ('causal', 'bidirectional'):
            raise ValueError('history_attention_mode must be causal or bidirectional')
        if history_sampling not in ('sparse', 'anchor_recent'):
            raise ValueError('history_sampling must be sparse or anchor_recent')
        if not num_history_frames and (history_trainable or history_sampling != 'sparse'
                                       or history_attention_mode != 'causal'):
            raise ValueError('Memory options require H5')
        if history_sampling == 'anchor_recent' and not history_trainable:
            raise ValueError('anchor_recent memory requires history_trainable=true')
        self.num_history_frames = num_history_frames
        self.history_interval = history_interval
        self.action_video_read_mode = action_video_read_mode
        self.history_trainable = bool(history_trainable)
        self.history_sampling = history_sampling
        self.mot.history_trainable = self.history_trainable
        self.mot.history_attention_mode = history_attention_mode

    @classmethod
    def from_pretrained(cls, cfg, video_config, action_config, device='cpu',
                        torch_dtype=torch.bfloat16, skip_dit_load_from_pretrain=False):
        components = load_wan22_ti2v_5b_components(
            device=device, torch_dtype=torch_dtype, model_id=cfg['model_id'],
            tokenizer_model_id=cfg['tokenizer_model_id'], tokenizer_max_len=cfg['tokenizer_max_len'],
            redirect_common_files=False, dit_config=video_config,
            dit_path=cfg.get('video_dit_path'),
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain, load_text_encoder=True,
            vae_path=cfg['vae_path'], text_encoder_path=cfg['text_encoder_path'], tokenizer_path=cfg['tokenizer_path'])
        action = ActionDiT.from_pretrained(
            action_dit_config=action_config, action_dit_pretrained_path=cfg.get('action_dit_pretrained_path'),
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain, device=device, torch_dtype=torch_dtype)
        model = cls(components.dit, action, components.vae, components.text_encoder,
                    components.tokenizer, text_dim=video_config['text_dim'], device=device, torch_dtype=torch_dtype)
        model.model_paths = {
            'video_dit': components.dit_path, 'vae': components.vae_path,
            'text_encoder': components.text_encoder_path, 'tokenizer': components.tokenizer_path,
            'action_dit_backbone': 'SKIPPED_PRETRAIN' if skip_dit_load_from_pretrain else (
                cfg.get('action_dit_pretrained_path') or 'RANDOM_INITIALIZATION'),
        }
        assert model.vae.temporal_downsample_factor == 4
        assert model.action_expert.action_dim == action_config['action_dim']
        return model

    @torch.no_grad()
    def _encode_prompt_uncached(self, prompt):
        with record_function('stage/tokenizer'):
            ids, mask = self.tokenizer(prompt, return_mask=True, add_special_tokens=True)
            ids, mask = ids.to(self.device), mask.to(device=self.device, dtype=torch.bool)
        with record_function('stage/t5_encode'):
            context = self.text_encoder(ids, mask)
        for index, length in enumerate(mask.gt(0).sum(dim=1).long()):
            context[index, length:] = 0
        # NOTE: retain the pretrained all-visible zero-padding convention!
        return context.to(self.device), torch.ones_like(mask)

    @torch.no_grad()
    def encode_prompt(self, prompt):
        prompts = [prompt] if isinstance(prompt, str) else list(prompt)
        if not self.prompt_cache_size:
            return self._encode_prompt_uncached(prompts)
        values = [None] * len(prompts)
        missing = {}
        for index, text in enumerate(prompts):
            value = self._prompt_cache.get(text)
            if value is not None:
                self._prompt_cache.move_to_end(text)
                values[index] = value
            else:
                missing[text] = None
        if missing:
            contexts, masks = self._encode_prompt_uncached(list(missing))
            for index, text in enumerate(missing):
                value = (contexts[index:index + 1], masks[index:index + 1])
                self._prompt_cache[text] = value
                missing[text] = value
        for index, text in enumerate(prompts):
            if values[index] is None:
                values[index] = missing[text]
        contexts = [value[0] for value in values]
        masks = [value[1] for value in values]
        while len(self._prompt_cache) > self.prompt_cache_size:
            self._prompt_cache.popitem(last=False)
        if len(prompts) == 1:
            return contexts[0], masks[0]
        return torch.cat(contexts), torch.cat(masks)

    @torch.no_grad()
    def _encode_history_cached(self, history, keys):
        values = [None] * len(keys)
        missing = []
        for index, key in enumerate(keys):
            cache_key = 'history:' + key
            latent = self._vae_latent_cache.get(cache_key)
            if latent is not None:
                self._vae_latent_cache.move_to_end(cache_key)
                values[index] = latent
            else:
                missing.append(index)
        if missing:
            flat = history[missing].permute(0, 2, 1, 3, 4).reshape(
                len(missing) * history.shape[2], 3, 1,
                history.shape[3], history.shape[4])
            latents = self._encode_video(flat)
            latents = latents.reshape(
                len(missing), history.shape[2], *latents.shape[1:])
            for offset, index in enumerate(missing):
                cache_key = 'history:' + keys[index]
                latent = latents[offset]
                self._vae_latent_cache[cache_key] = latent
                values[index] = latent
        while len(self._vae_latent_cache) > self.vae_latent_cache_size:
            self._vae_latent_cache.popitem(last=False)
        return values

    @torch.no_grad()
    def _encode_current_cached(self, video, keys):
        values = [None] * len(keys)
        missing = []
        for index, key in enumerate(keys):
            cache_key = 'current:' + key
            latent = self._vae_latent_cache.get(cache_key)
            if latent is not None:
                self._vae_latent_cache.move_to_end(cache_key)
                values[index] = latent
            else:
                missing.append(index)
        if missing:
            latents = self._encode_video(video[missing])
            for offset, index in enumerate(missing):
                cache_key = 'current:' + keys[index]
                latent = latents[offset]
                self._vae_latent_cache[cache_key] = latent
                values[index] = latent
        while len(self._vae_latent_cache) > self.vae_latent_cache_size:
            self._vae_latent_cache.popitem(last=False)
        return torch.stack(values)

    @torch.no_grad()
    def _encode_video(self, video, tiled=False):
        with record_function('stage/vae_encode'):
            latents = self.vae.encode(
                video.to(device=self.device, dtype=self.torch_dtype), device=self.device,
                tiled=tiled, tile_size=(30, 52), tile_stride=(15, 26),
                batched=self.vae_encode_batched, batch_size=self.vae_encode_batch_size)
        return torch.stack(latents) if isinstance(latents, list) else latents

    def _prepare_history_cache(self, sample, tiled=False):
        if self.num_history_frames == 0:
            if any(sample.get(key) is not None for key in (
                    'video_history', 'video_history_valid_mask',
                    'video_history_frame_indices')):
                raise ValueError('H0 uni does not accept history inputs')
            return None, None
        history = sample.get('video_history')
        valid = sample.get('video_history_valid_mask')
        positions = sample.get('video_history_frame_indices')
        if history is None or valid is None or positions is None:
            raise ValueError('H5 uni requires history video, mask and positions')
        b = int(history.shape[0])
        if tuple(history.shape[:3]) != (b, 3, 5):
            raise ValueError(f'uni H5 video_history must be [B,3,5,H,W], got {history.shape}')
        valid = valid.to(device=self.device, dtype=torch.bool)
        positions = positions.to(device=self.device)
        if tuple(valid.shape) != (b, 5) or tuple(positions.shape) != (b, 5):
            raise ValueError('uni H5 mask and positions must be [B,5]')
        if self.history_sampling == 'sparse':
            expected = torch.arange(5, device=self.device)[None] >= (5 - valid.sum(dim=1))[:, None]
            if not torch.equal(valid, expected):
                raise ValueError('uni sparse H5 mask must be left padded')
            effective = int(valid.sum(dim=1).max().item())
        else:
            if not bool(valid.all().item()):
                raise ValueError('uni anchor_recent H5 requires five valid slots')
            effective = 5
        if effective == 0:
            return None, None

        # Sparse H5 trims only invalid left slots and retains fixed right-slot RoPE IDs.
        history = history[:, :, -effective:]
        valid = valid[:, -effective:]
        positions = positions[:, -effective:]
        if self.vae_latent_cache_size and sample.get('cache_keys') is not None:
            with record_function('stage/history_vae'):
                cached = self._encode_history_cached(sample['video_history'], sample['cache_keys'])
                flat_latents = torch.stack([value[-effective:] for value in cached])
            latents = flat_latents.permute(0, 2, 1, 3, 4, 5).reshape(
                b, flat_latents.shape[2], effective,
                flat_latents.shape[4], flat_latents.shape[5])
        else:
            flat = history.permute(0, 2, 1, 3, 4).reshape(
                b * effective, 3, 1, history.shape[3], history.shape[4])
            with record_function('stage/history_vae'):
                flat_latents = self._encode_video(flat, tiled=tiled)
            latents = flat_latents.reshape(
                b, effective, flat_latents.shape[1], 1,
                flat_latents.shape[3], flat_latents.shape[4],
            ).permute(0, 2, 1, 3, 4, 5).reshape(
                b, flat_latents.shape[1], effective,
                flat_latents.shape[3], flat_latents.shape[4])
        with record_function('stage/history_prefill'):
            with torch.set_grad_enabled(torch.is_grad_enabled() and self.history_trainable):
                history_pre = self.video_expert.pre_dit(
                    x=latents,
                    timestep=torch.zeros(b, device=self.device, dtype=latents.dtype),
                    context=sample['context'].to(device=self.device, dtype=self.torch_dtype),
                    context_mask=sample['context_mask'].to(device=self.device, dtype=torch.bool),
                    action=None,
                    fuse_vae_embedding_in_latents=True,
                    clean_prefix_frames=effective,
                    temporal_position_ids=positions,
                )
                cache = self.mot.prefill_history(history_pre, valid)
        tokens_per_frame = int(history_pre['meta']['tokens_per_frame'])
        key_valid = valid.repeat_interleave(tokens_per_frame, dim=1)
        return cache, key_valid

    @torch.no_grad()
    def decode_video_latents(self, latents, tiled=False):
        video = self.vae.decode(
            latents.to(device=self.device, dtype=self.torch_dtype), device=self.device,
            tiled=tiled, tile_size=(30, 52), tile_stride=(15, 26))
        video = video.squeeze(0).detach().float().clamp(-1, 1)
        video = ((video + 1.0) * 127.5).to(torch.uint8).cpu()
        return [frame.permute(1, 2, 0).numpy() for frame in video.unbind(1)]

    def forward_velocity(self, payload):
        """
        payload: video [B,C,3,H,W], action [B,32,D], times, text, positions and roles.
        """
        with record_function('stage/video_pre_dit'):
            video = self.video_expert.pre_dit(
                x=payload['video'], timestep=payload['video_time'],
                context=payload['context'], context_mask=payload['context_mask'], action=None,
                fuse_vae_embedding_in_latents=True, clean_prefix_frames=1,
                temporal_position_ids=payload['video_positions'])
        with record_function('stage/action_pre_dit'):
            action = self.action_expert.pre_dit(
                action_tokens=payload['action'], timestep=payload['action_time'],
                context=payload['context'], context_mask=payload['context_mask'],
                obs_context=None, obs_context_mask=None, clean_action_tokens=None, clean_timestep=None,
                chunk_size=32, noisy_position_offset=0, single_branch_chunk_causal=True,
                obs_chunk_offset=0, obs_context_causal=True, obs_proprio_tokens_per_chunk=1,
                rope_position_ids=payload['action_positions'])
        video_valid = payload['video_valid'].repeat_interleave(int(video['meta']['tokens_per_frame']), dim=1)
        with record_function('stage/joint_mot'):
            video_tokens, action_tokens = self.mot(
                video, action, payload['roles'], payload['action_valid'], video_valid,
                history_cache=payload.get('history_cache'),
                history_key_valid=payload.get('history_key_valid'),
                action_reads_history=self.action_video_read_mode == 'history_current')
        with record_function('stage/post_dit'):
            return {
                'video': self.video_expert.post_dit(video_tokens, video),
                'action': self.action_expert.post_dit(action_tokens, action),
            }

    def training_loss_tva(self, sample, task, tiled=False):
        if self.vae_latent_cache_size and sample.get('cache_keys') is not None:
            clean_video = self._encode_current_cached(sample['video'], sample['cache_keys'])
        else:
            clean_video = self._encode_video(sample['video'], tiled=tiled)
        clean_action = sample['action'].to(device=self.device, dtype=self.torch_dtype)
        b = clean_action.shape[0]
        assert tuple(clean_action.shape[1:]) == (32, self.action_expert.action_dim) and clean_video.shape[2] == 3
        roles = task_payload(task, b, self.device)
        predicts_video, predicts_action = roles['predicts_video'], roles['predicts_action']
        history_cache, history_key_valid = self._prepare_history_cache(sample, tiled=tiled)

        # preserve the baseline RNG order, including the all-ti2va shortcut
        noise_video = torch.randn_like(clean_video)
        video_u = torch.rand((b,), device=self.device, dtype=torch.float32)
        video_t = self.train_video_scheduler.timestep_from_u(video_u, dtype=clean_video.dtype)
        noisy_video = self.train_video_scheduler.add_noise(clean_video, noise_video, video_t)
        target_video = self.train_video_scheduler.training_target(clean_video, noise_video, video_t)
        video = torch.where(predicts_video[:, None, None, None, None], noisy_video, clean_video)
        video[:, :, :1] = clean_video[:, :, :1]
        joint = torch.tensor([name == 'ti2va' for name in roles['tasks']], device=self.device)
        if all(name == 'ti2va' for name in roles['tasks']):
            action_u = video_u[:, None].expand(-1, 32)
        else:
            action_u = torch.rand((b,), device=self.device, dtype=torch.float32).view(b, 1).repeat_interleave(32, dim=1)
            action_u = torch.where(joint[:, None], video_u[:, None].expand(-1, 32), action_u)
        noise_action = torch.randn_like(clean_action)
        action_t = self.train_action_scheduler.timestep_from_u(action_u, dtype=clean_action.dtype)
        noisy_action = self.train_action_scheduler.add_noise(clean_action, noise_action, action_t)
        target_action = self.train_action_scheduler.training_target(clean_action, noise_action, action_t)

        action_valid = torch.ones(b, 32, device=self.device, dtype=torch.bool)
        if sample.get('action_is_pad') is not None:
            action_valid &= ~sample['action_is_pad'].to(device=self.device, dtype=torch.bool)
        video_valid = torch.ones(b, 3, device=self.device, dtype=torch.bool)
        if sample.get('image_is_pad') is not None:
            image_pad = sample['image_is_pad'].to(device=self.device, dtype=torch.bool)
            video_valid = ~torch.cat([image_pad[:, :1], image_pad[:, 1:].reshape(b, 2, 4).all(dim=2)], dim=1)
        payload = {
            'video': video,
            'action': torch.where(predicts_action[:, None, None], noisy_action, clean_action),
            'video_time': torch.where(predicts_video, video_t, torch.zeros_like(video_t)),
            'action_time': torch.where(predicts_action[:, None], action_t, torch.zeros_like(action_t)),
            'context': sample['context'].to(device=self.device, dtype=self.torch_dtype),
            'context_mask': sample['context_mask'].to(device=self.device, dtype=torch.bool),
            'video_positions': sample['video_temporal_position_ids'],
            'action_positions': sample['action_rope_position_ids'],
            'roles': roles, 'action_valid': action_valid, 'video_valid': video_valid,
            'history_cache': history_cache, 'history_key_valid': history_key_valid,
        }
        pred = self.forward_velocity(payload)

        # both heads remain in the graph, even when a task has zero loss weight!
        video_error = F.mse_loss(pred['video'][:, :, 1:].float(), target_video[:, :, 1:].float(),
                                reduction='none').mean(dim=(1, 3, 4))
        video_keep = video_valid[:, 1:].to(video_error.dtype)
        video_per_sample = (video_error * video_keep).sum(dim=1) / video_keep.sum(dim=1).clamp(min=1.0)
        video_per_sample = video_per_sample * self.train_video_scheduler.training_weight(video_t).to(video_per_sample)
        action_error = F.mse_loss(pred['action'].float(), target_action.float(), reduction='none')
        action_weight = self.train_action_scheduler.training_weight(action_t).to(action_error)
        if sample.get('action_dof_mask') is not None:
            valid = sample['action_dof_mask'].to(device=self.device, dtype=action_error.dtype)
            valid = valid * action_valid.unsqueeze(2).to(valid.dtype)
            action_per_sample = (action_error * action_weight.unsqueeze(2) * valid).sum(dim=(1, 2)) / valid.sum(dim=(1, 2)).clamp(min=1.0)
        else:
            action_keep = action_valid.to(action_error.dtype)
            action_per_sample = (action_error.mean(dim=2) * action_weight * action_keep).sum(dim=1) / action_keep.sum(dim=1).clamp(min=1.0)
        video_scale = predicts_video.to(video_per_sample.dtype)
        loss_video = (video_per_sample * video_scale).mean()
        loss_action = (action_per_sample * predicts_action.to(action_per_sample.dtype)).mean()
        loss = loss_video + loss_action
        video_count = predicts_video.sum().clamp(min=1).to(video_per_sample.dtype)
        metrics = {
            'loss_video': loss_video.detach(),
            'loss_video_raw': (video_per_sample * video_scale).sum().detach() / video_count,
            'loss_action': loss_action.detach(),
            'history_len': sample.get(
                'video_history_valid_len', torch.zeros(b)).float().mean().detach(),
            'tva_joint/shared_u': roles['tasks'].count('ti2va') / b,
            'tva_joint/video_loss_scale': 1.0, 'tva_state/forward_conditioning': 0.0,
            'tva_state/cross_attention': 0.0, 'tva_state_event/enabled': 0.0,
            'tva_state_event/action_visible': 0.0, 'tva_state_event/video_visible': 0.0,
        }
        for name, flags in TASK_ROLES.items():
            selected = torch.tensor([task == name for task in roles['tasks']], device=self.device, dtype=video_per_sample.dtype)
            metrics[f'tva_task/{name}'] = roles['tasks'].count(name) / b
            if flags[0]:
                value = (video_per_sample.detach() * selected).mean()
                metrics[f'tva_loss_contrib/{name}/video_raw'] = value
                metrics[f'tva_loss_contrib/{name}/video'] = value
            if flags[1]:
                metrics[f'tva_loss_contrib/{name}/action'] = (action_per_sample.detach() * selected).mean()
        return loss, metrics

    @torch.no_grad()
    def sample(self, input_image, context, context_mask, video_temporal_position_ids,
               action_rope_position_ids, mode='ti2va', num_inference_steps=10, seed=42,
               tiled=False, return_video=False, prompt=None, num_frames=9,
               action_horizon=32, chunk_obs_images=None, return_trace=False,
               condition_action=None, condition_video=None,
               video_history=None, video_history_valid_mask=None,
               video_history_frame_indices=None):
        del prompt, chunk_obs_images
        assert num_frames == 9 and action_horizon == 32 and input_image.shape[0] == 1
        routes = {'ti2va': ('ti2va',), 'ti2a': ('ti2a',), 'ti2v': ('ti2v',),
                  'tia2v': ('tia2v',), 'tiv2a': ('tiv2a',),
                  'tiav': ('ti2a', 'tia2v'), 'tiva': ('ti2v', 'tiv2a')}
        if mode not in routes:
            raise ValueError(f'Unexpected inference mode: {mode}')
        if not isinstance(num_inference_steps, int) or num_inference_steps <= 0:
            raise ValueError('num_inference_steps must be a positive integer')
        if condition_action is not None and mode != 'tia2v':
            raise ValueError('condition_action is only used by tia2v')
        if condition_video is not None and mode != 'tiv2a':
            raise ValueError('condition_video is only used by tiv2a')
        if mode == 'tia2v' and condition_action is None:
            raise ValueError('tia2v requires condition_action [1,32,D]')
        if mode == 'tiv2a' and condition_video is None:
            raise ValueError('tiv2a requires condition_video [1,3,9,H,W]')
        if mode in ('ti2a', 'tiv2a') and return_video:
            raise ValueError(f'{mode} has no video prediction')
        if context.ndim == 2:
            context, context_mask = context.unsqueeze(0), context_mask.unsqueeze(0)
        context = context.to(device=self.device, dtype=self.torch_dtype)
        context_mask = context_mask.to(device=self.device, dtype=torch.bool)
        if condition_action is not None:
            if tuple(condition_action.shape) != (1, 32, self.action_expert.action_dim):
                raise ValueError('condition_action must be [1,32,D]')
            if not torch.isfinite(condition_action).all():
                raise ValueError('condition_action contains NaN or infinity')
            condition_action = condition_action.to(device=self.device, dtype=self.torch_dtype)
        if condition_video is not None:
            if tuple(condition_video.shape) != (1, 3, 9, *input_image.shape[-2:]):
                raise ValueError('condition_video must be [1,3,9,H,W] matching the image')
            if not torch.isfinite(condition_video).all():
                raise ValueError('condition_video contains NaN or infinity')
            condition_first = condition_video[:, :, 0].to(input_image)
            if not torch.allclose(condition_first, input_image, atol=1.0 / 127.5):
                raise ValueError('condition_video frame 0 must match input_image')
        history_cache, history_key_valid = self._prepare_history_cache({
            'video_history': video_history,
            'video_history_valid_mask': video_history_valid_mask,
            'video_history_frame_indices': video_history_frame_indices,
            'context': context,
            'context_mask': context_mask,
        }, tiled=tiled)
        first_frame = self._encode_video(input_image.unsqueeze(2), tiled=tiled)
        if condition_video is not None:
            condition_video = self._encode_video(condition_video, tiled=tiled)
            condition_video[:, :, :1] = first_frame

        # the same two independent CPU-fp32 noise domains as legacy inference
        noises = {}
        for name, shape, domain in (
            ('action', (1, 32, self.action_expert.action_dim), 'action_chunk'),
            ('video', (1, first_frame.shape[1], 3, *first_frame.shape[3:]), 'video_window'),
        ):
            digest = hashlib.blake2b(f'{int(seed)}:{domain}'.encode('utf-8'), digest_size=8).digest()
            domain_seed = int.from_bytes(digest, 'big') % (2**63 - 1)
            generator = torch.Generator(device='cpu').manual_seed(domain_seed)
            noises[name] = torch.randn(shape, generator=generator, dtype=torch.float32).to(device=self.device, dtype=self.torch_dtype)
        noises['video'][:, :, :1] = first_frame
        u = torch.linspace(1.0, 0.0, num_inference_steps + 1, device=self.device, dtype=torch.float32)
        video_times, video_deltas = self.infer_video_scheduler.build_inference_schedule_from_u(u, dtype=noises['video'].dtype)
        action_times, action_deltas = self.infer_action_scheduler.build_inference_schedule_from_u(u, dtype=noises['action'].dtype)
        video, action = torch.zeros_like(noises['video']), torch.zeros_like(noises['action'])
        video[:, :, :1] = first_frame
        if condition_action is not None:
            action = condition_action
        if condition_video is not None:
            video = condition_video
        trace, timings = [], {}
        for route in routes[mode]:
            roles = task_payload(route, 1, self.device)
            predicts_video, predicts_action = TASK_ROLES[route][:2]
            if predicts_video:
                video = noises['video'].clone()
            if predicts_action:
                action = noises['action'].clone()
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
            started = time.perf_counter()
            for index in range(num_inference_steps):
                payload = {
                    'video': video, 'action': action,
                    'video_time': (video_times[index] if predicts_video else video_times.new_zeros(())).expand(1),
                    'action_time': (action_times[index] if predicts_action else action_times.new_zeros(())).expand(1),
                    'context': context, 'context_mask': context_mask,
                    'video_positions': video_temporal_position_ids,
                    'action_positions': action_rope_position_ids,
                    'roles': roles,
                    'action_valid': torch.ones(1, 32, device=self.device, dtype=torch.bool),
                    'video_valid': torch.ones(1, 3, device=self.device, dtype=torch.bool),
                    'history_cache': history_cache, 'history_key_valid': history_key_valid,
                }
                pred = self.forward_velocity(payload)
                if predicts_video:
                    video = self.infer_video_scheduler.step(pred['video'], video_deltas[index], video)
                    video[:, :, :1] = first_frame
                if predicts_action:
                    action = self.infer_action_scheduler.step(pred['action'], action_deltas[index], action)
                if return_trace:
                    trace.append({'task': route, 'step': index,
                                  'video': video.detach().cpu().clone(), 'action': action.detach().cpu().clone()})
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
            timings[route + '_ms'] = (time.perf_counter() - started) * 1000
        result = {'stage_timings': timings}
        if any(TASK_ROLES[stage][1] for stage in routes[mode]):
            result['action'] = action.detach().cpu().float()
        if mode in ('ti2va', 'ti2v', 'tia2v', 'tiav', 'tiva'):
            result['video_latents'] = video
            if return_video:
                result['video'] = self.decode_video_latents(video, tiled=tiled)
        if return_trace:
            result['trace'] = trace
        return result


__all__ = ['UniModel', 'UniCore', 'task_payload']
