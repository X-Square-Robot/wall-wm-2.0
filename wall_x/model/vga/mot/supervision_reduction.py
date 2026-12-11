"""Correct a batch mean for explicitly mixed action/video-only training."""
import torch


def action_supervision_scale(action_is_pad, dof_mask, reference):
    valid = torch.ones(reference.shape[:2], dtype=torch.bool, device=reference.device)
    if action_is_pad is not None:
        valid &= ~action_is_pad.bool()
    if dof_mask is not None:
        valid &= dof_mask.bool().any(-1)
    counts = torch.stack((valid.any(-1).float().sum(), valid.new_tensor(valid.shape[0], dtype=torch.float32)))
    world_size = 1
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        world_size = torch.distributed.get_world_size()
        torch.distributed.all_reduce(counts)
    # Undo this rank's local batch mean, then compensate DDP/FSDP's gradient
    # average. Also correct if bad-sample handling made local sizes unequal.
    return (world_size * valid.shape[0]) / counts[0].clamp_min(1), counts[0] / counts[1].clamp_min(1)
