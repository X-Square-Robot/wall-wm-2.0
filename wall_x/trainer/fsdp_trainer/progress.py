"""Checkpoint counters: completed optimizer updates == next zero-based step."""
import os
import warnings

import torch


def load_progress(checkpoint_path, is_incomplete_epoch):
    def read(name):
        path = os.path.join(checkpoint_path, name)
        return torch.load(path, map_location="cpu", weights_only=True) if os.path.isfile(path) else {}

    saved = read("global_step.pth")
    raw = int(saved.get("global_step", 0))
    epoch = int(read("current_epoch.pth").get("current_epoch", 0))
    if "progress_version" in saved:
        if saved["progress_version"] != 2:
            raise ValueError("Unsupported checkpoint progress_version")
        next_step = int(saved["next_global_step"])
        if next_step < 0 or next_step != raw or saved["completed_optimizer_steps"] != raw:
            raise ValueError("Inconsistent checkpoint progress counters")
        epoch_complete = saved["epoch_complete"]
        if not isinstance(epoch_complete, bool):
            raise ValueError("epoch_complete must be boolean")
        count = read("scheduler.pt").get("last_epoch")
        if isinstance(count, int) and count != next_step:
            raise ValueError("Checkpoint scheduler counter disagrees with completed updates")
    else:
        # Old periodic saves stored the just-executed zero-based index;
        # final/epoch saves stored the completed count. Scheduler state provides
        # the independent update count for our per-update PyTorch schedulers.
        scheduler = read("scheduler.pt")
        count = scheduler.get("last_epoch")
        if isinstance(count, int) and count >= 0:
            if count not in (raw - 1, raw, raw + 1):
                raise ValueError("Ambiguous legacy checkpoint counters: inspect scheduler/global_step before resuming")
            next_step = count
            if count == raw - 1:
                warnings.warn("Repairing legacy resume off-by-one using scheduler.last_epoch", RuntimeWarning)
        else:
            # Missing/custom scheduler has no trustworthy discriminator. Keep
            # the old periodic convention, and explicitly surface uncertainty.
            next_step = raw + 1
            warnings.warn("Legacy checkpoint lacks scheduler counter; assuming periodic step index", RuntimeWarning)
        # Old epoch-only saves use '<epoch>'; '<epoch>_<step>' may be a
        # mid-epoch debug stop even without an in-checkpoint dataset cursor.
        epoch_complete = not is_incomplete_epoch and os.path.basename(os.path.normpath(checkpoint_path)).isdigit()
    return {"global_step": raw, "next_global_step": next_step,
            "start_epoch": epoch + int(epoch_complete)}
