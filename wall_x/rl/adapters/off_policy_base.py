"""OffPolicyAdapter framework 层基类 (algorithm-agnostic)."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Callable, List, Optional, Any, Tuple
import numpy as np
import torch
import torch.nn as nn

# Schema types live in wall_x.rl.buffers and are re-exported here for existing callers.
from wall_x.rl.buffers import FieldSpec, TransitionSchema  # noqa: F401


@dataclass
class ModuleSpec:
    """trainer 据此创建 + wire module.

    约束 (trainer _setup() 必须 assert，违反 fail-fast):
    - trainable_module_specs 内: optimizer_cfg 必须非 None; load_ckpt_path 可 None (从头训) 或继续训 ckpt 路径
    - target_module_specs 内 (trainer 自动生成，源 = src spec deep copy): optimizer_cfg / load_ckpt_path 均 None
    - frozen_module_specs 内: optimizer_cfg None; load_ckpt_path 非 None; eval() + requires_grad_(False)
    """

    factory: Callable[[], nn.Module]
    fsdp_wrap_policy: Optional[Any] = None
    optimizer_cfg: Optional[Any] = None
    load_ckpt_path: Optional[str] = None


@dataclass
class CriticStepResult:
    """Critic-side per-step result (off-policy critic 每步必产)."""

    loss: torch.Tensor  # scalar critic loss
    td_errors: Optional[torch.Tensor]  # PER 关时 None
    metrics: Dict[str, float]


@dataclass
class ActorStepResult:
    """Actor-side per-step result; trainer 从 compute_actor_loss 收到 None 表示本步不更新."""

    loss: torch.Tensor  # scalar actor loss
    metrics: Dict[str, float]


class OffPolicyAdapter(ABC):
    """算法无关 off-policy adapter 基类。具体实例 (RLTTD3Adapter 等) 继承之。"""

    @abstractmethod
    def trainable_module_specs(self) -> Dict[str, ModuleSpec]: ...

    def target_module_specs(self) -> Dict[str, str]:
        """default {} — DPPO/QAM/QSM 等不用 target net 的算法零依赖."""
        return {}

    def frozen_module_specs(self) -> Dict[str, ModuleSpec]:
        """default {} — 像 QAM/QSM 直接更新 VLA 的算法没有 frozen 模块."""
        return {}

    @abstractmethod
    def transition_schema(self) -> TransitionSchema: ...

    def filter_ingest_transitions(
        self, transitions: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Cheap pre-forward filter hook; default keeps every transition."""
        return transitions

    @abstractmethod
    def ingest_step(
        self,
        transitions: List[Dict[str, Any]],
        models: Dict[str, nn.Module],
    ) -> Dict[str, np.ndarray]:
        """Convert N transitions (one episode) into buffer-ready batched dict.

        Input ``transitions``: list of N transition dicts from
        ``EpisodeTransitionBuilder.build(raw_episode)`` (each dict is algorithm-
        agnostic SL-style; see x2robot_dataset_v2/rl_sources/episode_transition_builder.py
        for the exact schema). N varies per episode and may be 0 (too-short
        episode → empty list; adapter returns ``{}`` and trainer skips push).

        Output: dict of ``(N, *)`` numpy arrays whose keys match
        ``transition_schema().fields`` exactly. Trainer calls
        ``buffer.push_batch(**ret)`` directly on the return value.

        **Batched-per-call contract**: caller passes 1 episode's worth of
        transitions (1 ingest_step call = 1 episode). The adapter MUST NOT
        run a per-transition Python loop calling its heavy modules N times;
        it should sub-batch internally when needed (e.g. RLT TD3 chunks by
        ``cfg.hyperparams.ingest_mini_batch_size`` to keep Pi 0.5 / encoder
        forwards within GPU memory) and concat results back to N rows. The
        outer (N rows in → N rows out) contract is independent of how the
        adapter slices its forwards internally.

        Non-VLA algos that don't need encoder/Pi 0 can be a thin passthrough
        (no sub-batching needed) and just stack transitions fields.
        """

    @abstractmethod
    def compute_critic_loss(
        self,
        sample: dict,
        models: Dict[str, nn.Module],
        global_step: int,
    ) -> CriticStepResult:
        """trainer 每步必调; off-policy critic 永不 delayed (critic 不返 None)."""

    @abstractmethod
    def compute_actor_loss(
        self,
        sample: dict,
        models: Dict[str, nn.Module],
        global_step: int,
    ) -> Optional[ActorStepResult]:
        """返 None 表示本步 actor 不更新 (gate-flag 语义 inlined; 如 TD3 delayed actor update).

        ⚠ 必须 fresh forward; 不可复用 compute_critic_loss 阶段中间值 (critic.step() 已 mutate
        critic 参数, 旧 graph invalid).
        """

    @abstractmethod
    def build_push_payload(
        self,
        models: Dict[str, nn.Module],
    ) -> Tuple[bytes, Dict[str, str]]: ...

    @abstractmethod
    def algo_extras(self) -> Dict[str, Any]: ...
