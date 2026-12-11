import torch

from wall_x.trainer.adapters.vap_base_adapter import VAPBaseAdapter
from wall_x.trainer.fsdp_trainer.progress import load_progress


def test_vap_resume_epoch_matches_legacy_sampler_contract(tmp_path):
    torch.save(
        {
            "global_step": 50,
            "progress_version": 2,
            "completed_optimizer_steps": 50,
            "next_global_step": 50,
            "epoch_complete": False,
        },
        tmp_path / "global_step.pth",
    )
    torch.save({"current_epoch": 0}, tmp_path / "current_epoch.pth")
    torch.save({"last_epoch": 50}, tmp_path / "scheduler.pt")

    assert load_progress(str(tmp_path), False)["start_epoch"] == 0
    adapter = VAPBaseAdapter()
    state = adapter.load_step_and_epoch(str(tmp_path), False)
    assert state["next_global_step"] == 50
    assert state["start_epoch"] == 1
    assert adapter.load_step_and_epoch(str(tmp_path), True)["start_epoch"] == 0


def test_vap_legacy_resume_epoch_and_scheduler_step(tmp_path):
    torch.save({"global_step": 50}, tmp_path / "global_step.pth")
    torch.save({"current_epoch": 0}, tmp_path / "current_epoch.pth")
    torch.save({"last_epoch": 51}, tmp_path / "scheduler.pt")

    state = VAPBaseAdapter().load_step_and_epoch(str(tmp_path), False)
    assert state["global_step"] == 50
    assert state["next_global_step"] == 51
    assert state["start_epoch"] == 1
    assert VAPBaseAdapter().load_step_and_epoch(str(tmp_path), True)["start_epoch"] == 0


def test_vap_complete_epoch_is_not_advanced_twice(tmp_path):
    torch.save(
        {
            "global_step": 50,
            "progress_version": 2,
            "completed_optimizer_steps": 50,
            "next_global_step": 50,
            "epoch_complete": True,
        },
        tmp_path / "global_step.pth",
    )
    torch.save({"current_epoch": 0}, tmp_path / "current_epoch.pth")
    torch.save({"last_epoch": 50}, tmp_path / "scheduler.pt")

    assert load_progress(str(tmp_path), False)["start_epoch"] == 1
    assert VAPBaseAdapter().load_step_and_epoch(str(tmp_path), False)["start_epoch"] == 1
