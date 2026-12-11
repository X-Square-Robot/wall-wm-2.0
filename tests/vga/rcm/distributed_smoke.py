"""Two-GPU test of the real Trainer, staged updates, bad packs and exact resume.

Run with torchrun --standalone --nproc-per-node=2 and --output <new directory>.
Uses tiny MoT networks and synthetic inputs; it is not a quality benchmark.
"""
import argparse
import copy
import gc
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from wall_x.config.loader import _build_train_config
from wall_x.model.vga.mot.distillation.config import RCMConfig
from wall_x.model.vga.mot.distillation.rcm import FakeObjective, StudentObjective
from wall_x.trainer.adapters.vga_rcm_adapter import VGARCMAdapter
from wall_x.trainer.fsdp_trainer.batch_guard import ALL_BAD_BATCH_KEY
from wall_x.trainer.fsdp_trainer.train_step import TrainingComponents, unwrapped
from tests.vga.rcm.test_objectives import tiny_video, tiny_inputs


class InputStream:
    def __init__(self, rank):
        self.rank, self.index = rank, 0
        self.value = tiny_inputs()

    def next(self):
        if self.index == 0 and self.rank == 0:
            return {ALL_BAD_BATCH_KEY: True}
        value = dict(self.value)
        value["input_latents"] = self.value["input_latents"] + self.index * .01
        return value

    def advance(self):
        self.index += 1

    def state_dict(self):
        return {"index": self.index}

    def load_state_dict(self, state):
        self.index = state["index"]


class TinyAdapter(VGARCMAdapter):
    def build_training_components(self, device):
        teacher = tiny_video(device).eval().requires_grad_(False)
        teacher.cache_inference_history = True
        cfg = self.cfg.hyperparams.rcm
        models = dict(student=StudentObjective(copy.deepcopy(teacher).train().requires_grad_(True), cfg),
                      fake=FakeObjective(copy.deepcopy(teacher).train().requires_grad_(True), cfg),
                      teacher=teacher)
        return TrainingComponents(models, {n: self.cfg.hyperparams.optimizer for n in ("student", "fake")},
                                  "student", InputStream(dist.get_rank()), {"scope": "tiny_staged_ddp"},
                                  {"steps": 4})


def config(output, resume=None):
    return _build_train_config(dict(
        model_type="wan", task=dict(dof_config={"action": 20}, agent_pos_config={}, action_horizon=128),
        data=dict(dataset_type="x2robot_v2"),
        hyperparams=dict(algorithm="rcm", teacher_checkpoint="fixture", seed=42,
                         rcm=dict(tangent_warmup=1), scheduler=dict(num_training_steps=3)),
        distributed=dict(backend="ddp", ddp=dict(broadcast_buffers=False, gradient_as_bucket_view=True)),
        logging=dict(use_wandb=False, enable_validation=False, save_interval=2),
        checkpoint=dict(save_path=str(output), resume_from=str(resume) if resume else None),
    ), source="tiny_distributed_smoke")


def main(output):
    from wall_x.trainer.fsdp_trainer import fsdp_trainer
    fsdp_trainer.resolve_adapter_class = lambda cfg: TinyAdapter
    torch.set_num_threads(2)
    initial = fsdp_trainer.FSDPTrainer(config(output / "continuous"))
    initial.fit()
    assert initial.update_counters == {"student": 3, "fake": 10}
    assert initial.training_components.data.index == 14
    expected = {n: {k: v.cpu().clone() for k, v in unwrapped(m).state_dict().items()}
                for n, m in initial.training_components.models.items()}
    expected_rng = (torch.get_rng_state(), torch.cuda.get_rng_state())
    del initial
    gc.collect()
    torch.cuda.empty_cache()
    resumed = fsdp_trainer.FSDPTrainer(config(output / "resumed", output / "continuous/0_2"))
    assert resumed.global_step == 2
    resumed.fit()
    for name, model in resumed.training_components.models.items():
        for key, actual in unwrapped(model).state_dict().items():
            assert torch.equal(expected[name][key], actual.cpu()), (name, key)
    assert resumed.update_counters == {"student": 3, "fake": 10}
    assert resumed.training_components.data.index == 14
    assert torch.equal(expected_rng[0], torch.get_rng_state())
    assert torch.equal(expected_rng[1], torch.cuda.get_rng_state())
    if dist.get_rank() == 0:
        (output / "result.json").write_text(json.dumps(dict(
            exact_resume=True, world_size=dist.get_world_size(), synchronized_bad_batch_skip=True,
            counters=resumed.update_counters, consumed_batches_per_rank=14), indent=2) + "\n")
        print("DISTRIBUTED_STAGED_SMOKE_PASS", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
