"""Completed interaction state, independent of a planner's denoising cache."""

import torch

from .joint_history import ActionHistoryRead, HistoryLayout, prefill_joint_history


class InteractionState:
    def __init__(
        self, history_chunks, chunk_size, rope_anchor=None, action_reads="memory"
    ):
        self.history_chunks = history_chunks
        self.chunk_size = chunk_size
        # what the noisy chunk reads from the memory (model.mot_action_reads)
        self.action_reads = action_reads
        # the current frame's video RoPE position (window latent 0); read only
        # when the action tower rotates on the video lattice
        self.rope_anchor = rope_anchor
        self.completed = []
        self.pending = None
        self.origin = None

    def complete(self, action=None):
        if self.pending is None:
            if action is not None:
                raise ValueError("completed action supplied without a pending chunk")
            return
        value = self.pending if action is None else action
        if value.shape != self.pending.shape:
            raise ValueError(
                "completed action must contain exactly one model-space chunk"
            )
        self.completed.append(value.detach().to(self.pending))
        self.pending = None

    def begin_plan(
        self, *, step, observations, observation_steps, observation_ids, valid
    ):
        self.origin = step
        self.completed = self.completed[-self.history_chunks :]
        self.observations = observations
        self.observation_steps = observation_steps
        self.observation_ids = observation_ids
        self.observation_valid = valid
        self.prefix_chunks = len(self.completed)

    def observe(self, latent, step, position):
        batch = latent.shape[0]
        steps = torch.full(
            (batch, 1), step - self.origin, device=latent.device, dtype=torch.long
        )
        valid = ~((self.observation_steps == steps) & self.observation_valid).any(
            1, keepdim=True
        )
        self.observations = torch.cat((self.observations, latent), 2)
        self.observation_steps = torch.cat((self.observation_steps, steps), 1)
        self.observation_valid = torch.cat((self.observation_valid, valid), 1)
        self.observation_ids = torch.cat(
            (self.observation_ids, position.reshape(1, 1).expand(batch, 1)), 1
        )

    def prefill(
        self, dit, action_tower, *, context, branch_embedding, step, plan_tokens
    ):
        batch = self.observations.shape[0]
        device = self.observations.device
        size = self.history_chunks * self.chunk_size
        padding = (self.history_chunks - self.prefix_chunks) * self.chunk_size
        empty = self.observations.new_zeros(batch, padding, action_tower.action_dim)
        actions = torch.cat([empty] + self.completed, 1)
        indices = torch.arange(actions.shape[1], device=device)[None].expand(batch, -1)
        valid = indices >= padding
        layout = HistoryLayout(
            self.observation_steps,
            self.observation_valid,
            indices - size,
            valid,
            self.chunk_size,
        )
        memory = prefill_joint_history(
            dit,
            action_tower,
            observation_latents=self.observations,
            actions=actions,
            layout=layout,
            observation_position_ids=self.observation_ids,
            action_position_ids=indices,
            context=context,
            action_branch_embedding=branch_embedding,
            action_position_origin=size,
            action_rope_anchor=self.rope_anchor,
            action_reads=self.action_reads,
        )
        query = torch.full(
            (batch, self.chunk_size),
            step - self.origin,
            device=device,
            dtype=torch.long,
        )
        return ActionHistoryRead(memory, query, plan_tokens)

    def stage(self, action):
        if self.pending is not None:
            raise RuntimeError("previous action chunk has not been completed")
        self.pending = action.detach()
