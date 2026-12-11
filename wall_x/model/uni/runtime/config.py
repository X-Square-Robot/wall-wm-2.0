import glob
import os

import torch
import yaml

from .uni import UniModel


WAN_REVISION = '921dbaf3f1674a56f47e83fb80a34bac8a8f203e'


class _BenchmarkTokenizer:
    """Offline tokenizer with production sequence shapes for performance tests."""

    def __init__(self, seq_len):
        self.seq_len = int(seq_len)

    def __call__(self, prompts, return_mask=True, add_special_tokens=True):
        del return_mask, add_special_tokens
        if isinstance(prompts, str):
            prompts = [prompts]
        ids = torch.zeros((len(prompts), self.seq_len), dtype=torch.long)
        mask = torch.zeros_like(ids, dtype=torch.bool)
        for row, prompt in enumerate(prompts):
            encoded = [1 + (ord(char) + 17 * index) % 256000
                       for index, char in enumerate(str(prompt)[:self.seq_len])]
            if not encoded:
                encoded = [1]
            ids[row, :len(encoded)] = torch.tensor(encoded)
            mask[row, :len(encoded)] = True
        return ids, mask


def read_config(path):
    with open(path, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError('config must be a YAML mapping')
    model = cfg['model']
    if type(model['action_dim']) is not int or model['action_dim'] <= 0:
        raise ValueError('action_dim must be a positive integer')
    if model.get('dtype', 'bf16') not in ('fp32', 'bf16'):
        raise ValueError('model.dtype must be fp32 or bf16')
    if int(model.get('video_frames', 9)) != 9 or int(model.get('action_horizon', 32)) != 32:
        raise ValueError('uni requires 9 video frames and H32')
    if int(model.get('video_stride', 4)) != 4:
        raise ValueError('uni requires video_stride=4')
    num_history = int(model.get('num_history_frames', 0))
    if num_history not in (0, 5):
        raise ValueError('model.num_history_frames must be 0 or 5')
    if num_history and int(model.get('history_interval', 32)) != 32:
        raise ValueError('H5 requires model.history_interval=32')
    data = cfg['data']
    source_fps = float(data.get('source_fps', 24))
    if not torch.isfinite(torch.tensor(source_fps)) or source_fps <= 0:
        raise ValueError('data.source_fps must be finite and positive')
    if (data.get('instruction_table') is None) != (data.get('instruction_sha256') is None):
        raise ValueError('data.instruction_table and data.instruction_sha256 must be set together')
    train = cfg.get('train', {})
    train.setdefault('lr_schedule', 'legacy_cosine')
    train.setdefault('lr_schedule_steps', int(train.get('max_steps', 0)))
    train.setdefault('min_lr_ratio', 0.1 if train['lr_schedule'] == 'production_cosine' else 0.0)
    train.setdefault('betas', [0.9, 0.999])
    train.setdefault('optimizer_eps', 1.0e-8)
    train.setdefault('optimizer_fused', None)
    if train['lr_schedule'] not in ('legacy_cosine', 'production_cosine'):
        raise ValueError('train.lr_schedule must be legacy_cosine or production_cosine')
    betas = train.get('betas', [0.9, 0.999])
    if not isinstance(betas, list) or len(betas) != 2 or not all(0 <= float(v) < 1 for v in betas):
        raise ValueError('train.betas must contain two values in [0,1)')
    if train['optimizer_fused'] not in (None, True, False):
        raise ValueError('train.optimizer_fused must be true, false or null')
    if (train['lr_schedule'] == 'production_cosine'
            and int(train['lr_schedule_steps']) <= int(train.get('warmup_steps', 0))):
        raise ValueError('lr_schedule_steps must be greater than warmup_steps')
    if not 0 <= float(train.get('min_lr_ratio', 0.0)) <= 1:
        raise ValueError('min_lr_ratio must be in [0,1]')
    return cfg


def configure_history(model, cfg):
    value = cfg['model']
    model.prompt_cache_size = int(value.get('prompt_cache_size', 0))
    model.vae_latent_cache_size = int(value.get('vae_latent_cache_size', 0))
    model.mot.checkpoint_attention = bool(value.get('checkpoint_attention', True))
    model.mot.fuse_qkv = bool(value.get('fuse_qkv', False))
    model.action_expert.cache_static_rope = bool(value.get('cache_static_action_rope', False))
    model.action_expert.rope_cache_namespace = int(value.get('num_history_frames', 0))
    if model.prompt_cache_size < 0 or model.vae_latent_cache_size < 0:
        raise ValueError('Encoder cache sizes must be non-negative')
    model.configure_history(
        num_history_frames=value.get('num_history_frames', 0),
        history_interval=value.get('history_interval', 32),
        action_video_read_mode=value.get('action_video_read_mode', 'current_only'),
        history_trainable=value.get('history_trainable', False),
        history_attention_mode=value.get('history_attention_mode', 'causal'),
        history_sampling=value.get('history_sampling', 'sparse'))
    return model


def model_configs(cfg):
    model = cfg['model']
    action_dim = int(model['action_dim'])
    video = dict(
        has_image_input=False, patch_size=[1, 2, 2], in_dim=48,
        hidden_dim=3072, ffn_dim=14336, freq_dim=256, text_dim=4096,
        out_dim=48, num_heads=24, attn_head_dim=128, num_layers=30,
        eps=1.0e-6, seperated_timestep=True, require_clip_embedding=False,
        require_vae_embedding=False, fuse_vae_embedding_in_latents=True,
        use_gradient_checkpointing=bool(model.get('use_gradient_checkpointing', True)),
        video_attention_mask_mode='first_frame_causal',
        action_conditioned=False, action_dim=action_dim,
        action_group_causal_mask_mode='group_diagonal')
    action = dict(
        action_dim=action_dim, hidden_dim=1024, ffn_dim=4096,
        num_heads=24, attn_head_dim=128, num_layers=30, text_dim=4096,
        freq_dim=256, eps=1.0e-6, autoregressive_teacher_forcing=True,
        action_chunk_size=32, action_teacher_forcing_mask_mode='stage1_chunkwise',
        use_gradient_checkpointing=bool(model.get('use_gradient_checkpointing', True)))
    if model.get('architecture') == 'tiny_test_only':
        video.update(in_dim=4, out_dim=4, hidden_dim=32, ffn_dim=64,
                     freq_dim=16, text_dim=16, num_heads=2, attn_head_dim=8,
                     num_layers=2, use_gradient_checkpointing=False)
        action.update(hidden_dim=16, ffn_dim=32, num_heads=2, attn_head_dim=8,
                      text_dim=16, freq_dim=16, num_layers=2,
                      use_gradient_checkpointing=False)
    elif model.get('architecture', 'wan22_5b') != 'wan22_5b':
        raise ValueError(f"Unexpected architecture: {model['architecture']}")
    return video, action


def build_model(cfg, device='cpu', checkpoint=None):
    model_cfg = cfg['model']
    video_cfg, action_cfg = model_configs(cfg)
    dtype = torch.float32 if model_cfg.get('dtype') == 'fp32' else torch.bfloat16
    if model_cfg.get('architecture') == 'tiny_test_only':
        from .tiny_test_only import TinyTextEncoder, TinyTokenizer, TinyVAE
        from .core.models.action_dit import ActionDiT
        from .core.models.wan_video_dit import WanVideoDiT
        video = WanVideoDiT(**video_cfg).to(device=device, dtype=dtype)
        action = ActionDiT(**action_cfg).to(device=device, dtype=dtype)
        vae = TinyVAE().to(device=device, dtype=dtype)
        text = TinyTextEncoder().to(device=device, dtype=dtype)
        tokenizer = TinyTokenizer()
        result = UniModel(video, action, vae, text, tokenizer,
                                 text_dim=16, device=device, torch_dtype=dtype)
        result.model_paths = {'video_dit': 'RANDOM_TINY_TEST_ONLY',
                              'action_dit_backbone': 'RANDOM_TINY_TEST_ONLY',
                              'vae': 'TINY_TEST_ONLY', 'text_encoder': 'TINY_TEST_ONLY',
                              'tokenizer': 'TINY_TEST_ONLY'}
        return configure_history(result, cfg)
    if model_cfg.get('benchmark_random_codecs', False):
        # Performance-only path: preserve the full Wan/VAE/T5 compute and tensor
        # shapes without requiring network access to public codec assets.
        from .core.models.action_dit import ActionDiT
        from .core.models.wan_video_dit import WanVideoDiT
        from .core.models.wan_video_text_encoder import WanTextEncoder
        from .core.models.wan_video_vae import WanVideoVAE38
        video = WanVideoDiT(**video_cfg).to(device=device, dtype=dtype)
        action = ActionDiT(**action_cfg).to(device=device, dtype=dtype)
        vae = WanVideoVAE38().to(device=device, dtype=dtype)
        text = WanTextEncoder().to(device=device, dtype=dtype)
        tokenizer = _BenchmarkTokenizer(model_cfg.get('tokenizer_max_len', 128))
        result = UniModel(video, action, vae, text, tokenizer,
                                 text_dim=4096, device=device, torch_dtype=dtype)
        result.model_paths = {
            'video_dit': 'RANDOM_OR_CHECKPOINT_BENCHMARK',
            'action_dit_backbone': 'RANDOM_OR_CHECKPOINT_BENCHMARK',
            'vae': 'RANDOM_BENCHMARK_CODEC',
            'text_encoder': 'RANDOM_BENCHMARK_CODEC',
            'tokenizer': 'OFFLINE_BENCHMARK_TOKENIZER',
        }
        return configure_history(result, cfg)
    asset_dir = os.path.abspath(model_cfg.get('asset_dir', 'assets/wan22'))
    assets = dict(
        model_id='Wan-AI/Wan2.2-TI2V-5B',
        tokenizer_model_id='Wan-AI/Wan2.2-TI2V-5B',
        tokenizer_max_len=int(model_cfg.get('tokenizer_max_len', 128)),
        vae_path=os.path.join(asset_dir, 'Wan2.2_VAE.pth'),
        text_encoder_path=os.path.join(asset_dir, 'models_t5_umt5-xxl-enc-bf16.pth'),
        tokenizer_path=os.path.join(asset_dir, 'google/umt5-xxl'),
        action_dit_pretrained_path=model_cfg.get('action_dit_pretrained_path'))
    if checkpoint is None:
        assets['video_dit_path'] = sorted(glob.glob(
            os.path.join(asset_dir, 'diffusion_pytorch_model-*-of-*.safetensors')))
        if len(assets['video_dit_path']) != 3:
            raise FileNotFoundError(f'Expected three Wan video shards in {asset_dir}')
    # NOTE: full checkpoints supply both experts, so no 5B video init asset is needed!
    skip_init = checkpoint is not None
    result = UniModel.from_pretrained(
        assets, video_cfg, action_cfg, device=device, torch_dtype=dtype,
        skip_dit_load_from_pretrain=skip_init)
    return configure_history(result, cfg)


__all__ = ['WAN_REVISION', 'read_config', 'model_configs', 'build_model']
