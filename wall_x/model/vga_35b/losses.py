"""VGA-35B training losses: per-event video and action MSE, region weights."""

import torch
import torch.nn.functional as F

LATENT_STRIDE = 16


def _box_mask(boxes, grid):
    mask = torch.zeros(grid, dtype=torch.float32)
    for y0, x0, y1, x1 in boxes:
        mask[y0 // LATENT_STRIDE:y1 // LATENT_STRIDE, x0 // LATENT_STRIDE:x1 // LATENT_STRIDE] = 1.0
    return mask


def _match(entry, event):
    if entry["episode_type"] != event["episode_type"]:
        return False
    prefix = entry.get("topic_prefix")
    if prefix is not None:
        prefix, topic = prefix.rstrip("/"), str(event["topic"]).rstrip("/")
        if not (topic == prefix or topic.startswith(prefix + "/")):
            return False
    names = entry.get("camera_raw_names")
    return names is None or sorted(names) == sorted(event["camera_raw_names"])


def region_weight_map(spec, event, grid):
    """[h, w] latent weight ``prod_l (1 + (f_l - 1) M_l)`` of the event's layout, or None for the plain loss.

    The factors come from the first matching ``match_levels`` entry (an entry of all ones means the plain
    loss), else ``episode_type_levels``, else ``levels``.
    """
    boxes = spec["boxes"].get(event["layout"])
    if boxes is None:
        return None
    match = next((entry for entry in spec.get("match_levels") or () if _match(entry, event)), None)
    if match is not None:
        levels = match["levels"]
        if all(float(f) == 1.0 for f in levels.values()):
            return None
    else:
        levels = (spec.get("episode_type_levels") or {}).get(event["episode_type"], spec["levels"])
    weight = None
    for level in sorted(boxes):
        f = torch.where(_box_mask(boxes[level], grid) > 0, torch.tensor(float(levels[level]), dtype=torch.float32),
                        torch.tensor(1.0, dtype=torch.float32))
        weight = f if weight is None else weight * f
    return weight


def video_mse(pred, target, weight=None):
    """``pred`` is the native DiT output (x0 - eps); ``target`` is eps - x0."""
    if weight is None:
        return F.mse_loss((-pred).float(), target.float())
    se = ((-pred).float() - target.float()) ** 2
    weight = weight.to(device=se.device, dtype=torch.float32)
    return (se * weight).mean() / weight.mean()


def action_mse(pred, target, dof_mask, keep):
    """Mean over the supervised DOFs; ``keep`` [S, 20] marks the valid elements when some are masked."""
    dofs = torch.nonzero(dof_mask > 0).view(-1)
    p = pred.float().index_select(1, dofs)
    t = target.index_select(1, dofs)
    if keep is None:
        return F.mse_loss(p, t)
    w = keep.index_select(1, dofs).to(p.dtype)
    return (w * (p - t) ** 2).sum() / w.sum()
