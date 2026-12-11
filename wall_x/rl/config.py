"""Typed config for the RLT (RL Token, Physical Intelligence) model family.

插件式 config 风格: RLT 的 config dataclass 住在 RL 包里, 通过
``@register_model_config("rlt")`` 自注册. 注册由 ``wall_x.config.internal_plugins``
import 本模块触发 (与 ``wall_x.model.pi0.config`` / ``wall_x.model.vga.config`` 一致).

一个 model_type='rlt' 串两条路径 (按 hyperparams.algorithm 区分):
  algorithm=sl  → RLTEncDecAdapter (encoder warmup; reads encoder/pi0/bc_aux_weight)
  algorithm=td3 → RLTTD3Adapter   (actor+critic TD3; reads encoder/actor/critic/pi0/path-fields)
两路径共用 yaml schema, 各自只读自己关心的子字段, 不冲突.
"""

from dataclasses import dataclass, field
from typing import Any, Optional

from wall_x.config.model_config import ModelConfig
from wall_x.config.registry import register_model_config
from wall_x.model.pi0.config import PI0ModelConfig


@dataclass
class RLConfig:
    """RL 数据接入、offline warmup 与 replay runtime 配置。"""

    default_instruction: str = ""
    task_id: str = ""
    camera_decode_workers: int = 3
    offline_episode_sources: list[dict[str, Any]] = field(default_factory=list)
    buffer_cache_load_path: Optional[str] = None


@dataclass
class RLTEncoderConfig:
    """RLT encoder-decoder transformer 架构 (consumed by RLTEncoderDecoder ctor)."""

    dim: int = 2048
    n_image_tokens: int = 768
    encoder_layers: int = 3
    decoder_layers: int = 6
    num_heads: int = 16
    ffn_inner_dim: int = 5461
    bc_head_hidden_dim: int = 0
    bc_action_horizon: int = 20
    bc_action_dim: int = 7


@dataclass
class RLTFeatureProjectionConfig:
    """Actor/critic 共享的多模态特征投影配置。"""

    use_feature_projections: bool = True
    z_proj_dim: int = 1024
    proprio_proj_dim: int = 128
    action_proj_dim: int = 512


@dataclass
class RLTActorConfig:
    """RLT TD3 actor MLP (consumed by RLTActor ctor — off_policy path only).

    ``forward_mode="direct"`` 保持历史行为：
    ``action = mlp([z_rl, proprio, ref_action])``。残差 actor 显式启用后改为：
    ``action = ref_action + residual_scale * mlp(...)``。
    """

    proprio_dim: int = 14
    action_dim: int = 7
    action_horizon: int = 20
    rl_chunk_size: int = 20
    hidden_dim: int = 512
    num_layers: int = 3
    squash_output: bool = False
    # Shared normalized-action bound for replay, actor, critic targets, and
    # checkpoint metadata. 0 preserves the historical unbounded ABI.
    action_output_limit: float = 0.0
    forward_mode: str = "direct"
    residual_scale: float = 0.1


@dataclass
class RLTCriticConfig:
    """RLT TD3 critic (twin Q) MLP (consumed by RLTCritic ctor — off_policy path only)."""

    hidden_dim: int = 512
    num_layers: int = 3


@dataclass
class JaxPi0ModelConfig:
    """JAX pi05 base policy configuration consumed by JaxPi0Extractor."""

    checkpoint_dir: Optional[str] = None
    train_config_path: Optional[str] = None
    # Runtime override for the immutable train config's v2_dataset_config_path.
    dataset_config_path: Optional[str] = None
    action_statistic_dof: Optional[str] = None
    pi05: bool = True
    paligemma_variant: str = "gemma_2b"
    action_expert_variant: str = "gemma_300m"
    action_dim: int = 32
    action_horizon: int = 30
    max_token_len: int = 200
    processor_path: str = ""


@register_model_config("rlt")
@dataclass
class RLTModelConfig(ModelConfig):
    """RLT (RL Token, PI) model config — covers both SL encoder-warmup
    (``hyperparams.algorithm=sl``) and off-policy TD3
    (``hyperparams.algorithm=td3``).

    Field consumer guide:

    - ``encoder``: read by both paths (encoder ctor params).
    - ``feature_projection`` / ``actor`` / ``critic``: off_policy only
      (TD3 head ctors); SL yaml may omit, defaults are harmless.
    - ``pi0``: frozen Pi 0.5 base sub-config — delegated to
      ``PI0Adapter.create_model(model_config=cfg.model.pi0)``.
    - ``pi0_checkpoint_path``: off_policy path uses as frozen Pi 0.5
      ``ModuleSpec.load_ckpt_path``; SL path may leave None and load Pi 0.5
      from ``pi0.pretrained_path`` via ``PI0Adapter.load_weights`` directly.
    - ``encoder_checkpoint_path`` / ``encoder_version_tag``: off_policy only
      (frozen encoder ckpt from SL warmup output; tag goes into
      ``build_push_payload`` for serving-side compat check).
    - ``bc_aux_weight``: SL path only (BC aux loss on top of recon; 0.0
      disables — must stay 0 when off_policy).
    - ``base_policy_backend``: feature extractor backend (``torch`` or ``jax``).
    - ``jax_pi0``: JAX orbax checkpoint configuration, used only by the JAX backend.
    """

    encoder: RLTEncoderConfig = field(default_factory=RLTEncoderConfig)
    feature_projection: RLTFeatureProjectionConfig = field(
        default_factory=RLTFeatureProjectionConfig
    )
    actor: RLTActorConfig = field(default_factory=RLTActorConfig)
    critic: RLTCriticConfig = field(default_factory=RLTCriticConfig)
    pi0: PI0ModelConfig = field(default_factory=PI0ModelConfig)
    pi0_checkpoint_path: Optional[str] = None
    encoder_checkpoint_path: Optional[str] = None
    encoder_version_tag: Optional[str] = None
    bc_aux_weight: float = 0.0
    base_policy_backend: str = "torch"
    jax_pi0: JaxPi0ModelConfig = field(default_factory=JaxPi0ModelConfig)


__all__ = [
    "RLConfig",
    "RLTEncoderConfig",
    "RLTFeatureProjectionConfig",
    "RLTActorConfig",
    "RLTCriticConfig",
    "JaxPi0ModelConfig",
    "RLTModelConfig",
]
