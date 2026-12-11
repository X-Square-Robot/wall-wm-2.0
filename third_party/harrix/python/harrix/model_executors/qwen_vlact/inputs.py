"""Request-time input assembly shared by the Qwen-VLAct lineage."""

from __future__ import annotations

import torch
from transformers import BatchFeature


def collect_state_inputs(observations, proprio_normalizer, dataset_names):
    """Batch proprioception/masks from canonical robot state; {} when absent."""

    agent_positions = []
    agent_position_masks = []
    dof_masks = []
    for observation in observations:
        robot_data = observation.state
        agent_position = torch.from_numpy(robot_data.agent_pos)
        if agent_position.dim() == 2:
            agent_position = agent_position.unsqueeze(0)
        agent_positions.append(agent_position)

        agent_position_mask = torch.from_numpy(robot_data.agent_pos_mask)
        if agent_position_mask.dim() == 2:
            agent_position_mask = agent_position_mask.unsqueeze(0)
        agent_position_masks.append(agent_position_mask)

        dof_mask = torch.from_numpy(robot_data.dof_mask)
        if dof_mask.dim() == 1:
            dof_mask = dof_mask.unsqueeze(0)
        dof_masks.append(dof_mask)

    if not agent_positions:
        return {}
    agent_position = torch.cat(agent_positions, dim=0)
    agent_position = proprio_normalizer.normalize_data(
        agent_position,
        dataset_names,
    )
    return {
        "proprioception": agent_position.detach(),
        "agent_pos_mask": torch.cat(agent_position_masks, dim=0),
        "dof_mask": torch.cat(dof_masks, dim=0),
    }


def move_to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, (dict, BatchFeature)):
        return {key: move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_to_device(item, device) for item in value)
    return value


__all__ = ["collect_state_inputs", "move_to_device"]
