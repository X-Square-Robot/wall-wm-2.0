"""OffPolicy 算法 hyperparams subclass 层级.

镜像 OffPolicyAdapter 继承层级:
  TrainHyperParams (既有 SL)
    └── OffPolicyTrainHyperParams (RL 公共)
          └── RLTTD3TrainHyperParams (RLT 算法专属)

默认值为已验证配置; 调优值在 yaml 内 override.
"""

from dataclasses import dataclass, field
from typing import Optional, Type

from wall_x.config.hyperparams_config import TrainHyperParams


@dataclass
class OffPolicyTrainHyperParams(TrainHyperParams):
    """RL off-policy 公共 hyperparams (algorithm-agnostic).

    继承 SL 端: num_epoch / batch_size_per_gpu / gradient_accumulation_steps /
    seed / optimizer / scheduler. learning_rate 在 inherited optimizer 内,
    num_training_steps 在 inherited scheduler 内; RL 路径用 actor_lr / critic_lr
    主导 optimizer 创建."""

    gamma: float = 0.999
    tau: float = 0.005
    actor_lr: float = 3.0e-4
    critic_lr: float = 3.0e-4
    update_to_data_ratio: int = 10
    per_alpha: float = 0.6
    per_beta_start: float = 0.4
    per_beta_end: float = 1.0
    per_beta_anneal_steps: int = 50000
    # Exponential recency bias over each rank-local replay shard, measured in
    # inserted transitions. 0 preserves historical PER-only sampling.
    replay_recency_half_life: int = 0
    weight_push_interval: int = 6
    rescan_interval: int = 100
    # Delay before polling DS again when no trainable episode is available.
    # This is deliberately independent from rescan_interval (training steps).
    empty_buffer_poll_seconds: float = 60.0
    # Number of retries after the first failed DS mark-consumed attempt. Replay
    # WAL stays durable throughout; exhaustion fails loudly instead of hanging a
    # distributed job forever.
    consumed_commit_max_retries: int = 15
    buffer_size: int = 10000
    # Warmstart from a pre-loaded buffer (offline seed): whether to ALSO seed the
    # data-paced update budget (= buffer_size * update_to_data_ratio). True = train
    # immediately on the seed (legacy). False = start data-paced (budget 0): the
    # seed is a sampling anchor only, updates happen only as fresh online
    # transitions arrive (avoids over-training the static warmup buffer).
    seed_update_budget_from_warmstart: bool = True
    grad_clip_max_norm: float = 1.0
    total_training_steps: int = (
        100000  # 训练终止步数; 与 scheduler.num_training_steps 独立 (后者控 LR 衰减)
    )
    # adapter.ingest_step sub-batches Pi 0 + encoder forward
    # over an episode's N transitions to avoid OOM (single forward over N=50-300
    # transitions × Pi 0.5 5.2B × 3 cameras 必 OOM). Default 16 = conservative
    # for the original memory budget; tune per GPU memory at e2e.
    ingest_mini_batch_size: int = 16
    # EpisodeTransitionBuilder subsample START-SPACING only
    # (spacing between transition start indices). The next-state gap (execute
    # horizon) is rl_chunk_size, handled by the builder's chunk_size param — NOT
    # this field. algorithm-agnostic, lives here rather than algorithm-specific.
    transition_stride: int = 1
    # Optional metric-space transition gate evaluated before any base-policy or
    # encoder forward. ``state_raw`` uses ActionProcessor obs_action_keys order.
    critical_section_filter_enabled: bool = False
    critical_section_raw_state_index: int = 0
    critical_section_raw_state_min: float = 0.0


@dataclass
class RLTTD3TrainHyperParams(OffPolicyTrainHyperParams):
    actor_update_interval: int = 2
    # Expensive Q-vs-BC component-gradient diagnostics. 0 disables them; a
    # positive value measures only on matching global training steps.
    actor_gradient_diagnostics_interval: int = 0
    bc_reg_weight: float = 0.1
    bc_reg_type: str = "l2_sum_weighted"
    bc_normalize_joints: bool = True
    # Per-joint BC inverse-variance weights (length = action_dim). Unit default = no-op
    # (== plain l2_sum). Paste real inverse-variance weights computed from the
    # warmup episodes once they are collected.
    bc_joint_weights: list = field(default_factory=lambda: [1.0] * 7)
    fixed_sigma: float = 0.01
    sigma_target: float = 0.02
    noise_clip: float = 0.05
    ref_dropout_min: float = 0.5
    ref_dropout_max: float = 0.5
    # Stabilized direct-action TD3+BC. Defaults preserve historical behavior;
    # safe offline warmups opt in explicitly in YAML.
    target_action_clip: float = 0.0
    actor_q_start_step: int = 0
    normalize_actor_q_loss: bool = False
    actor_q_normalization_alpha: float = 2.5
    max_abs_q_value: float = 0.0
    max_abs_actor_action: float = 0.0
    abort_on_nonfinite: bool = True
    # Human-intervention / critical-section sampling and BC anchoring.
    use_bc_target_action: bool = True
    bc_teleop_weight: float = 1.0
    release_priority_scale: float = 8.0
    negative_release_priority_scale: float = 12.0
    critical_priority_scale: float = 4.0
    release_priority_window: int = 3
    critical_priority_window: int = 10


# (hyperparams.algorithm, model_type) → TrainHyperParams 子类。
# RL 把自己的 hyperparams 路由表放在自己包里，loader._build_hyperparams 惰性查询，
# 让 base config loader 不硬依赖 RL（path A：不引入 bus 的 loader 重构）。
# 这张表也是「合法 RL algorithm」的唯一来源：查不到 → loader raise（治拼错静默回落）。
HYPERPARAMS_ROUTING: dict = {
    ("td3", "rlt"): RLTTD3TrainHyperParams,
}


def resolve_hyperparams_cls(
    algorithm: str, model_type: str
) -> Optional[Type[TrainHyperParams]]:
    """按 (algorithm, model_type) 查 RL hyperparams 子类；查不到返回 None
    （loader 据此对非 sl 的未知 algorithm 报错）。"""
    return HYPERPARAMS_ROUTING.get((algorithm, model_type)) or HYPERPARAMS_ROUTING.get(
        (algorithm, "*")
    )
