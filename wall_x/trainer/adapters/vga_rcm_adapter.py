"""VGA's video-only rCM recipe; the common Trainer executes every update."""
import copy
from dataclasses import asdict, replace
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from wall_x.model.vga.mot.distillation.config import teacher_config
from wall_x.model.vga.mot.distillation.module import FrozenInputs, load_video, prepare_batch
from wall_x.model.vga.mot.distillation.rcm import FakeObjective, StudentObjective
from wall_x.trainer.adapters.vga_model_adapter import VGAAdapter
from wall_x.trainer.fsdp_trainer.train_step import TrainingComponents, UpdateStage, unwrapped
from wall_x.trainer.utils.batch_stream import DatasetStream, PreparedBatches, file_sha256


class VGARCMAdapter(VGAAdapter):
    def extract_loss(self, outputs):
        return outputs["loss"]

    def build_training_components(self, device):
        hp = self.cfg.hyperparams
        checkpoint = Path(hp.teacher_checkpoint)
        raw = teacher_config(checkpoint)
        rank = dist.get_rank() if dist.is_initialized() else 0
        world = dist.get_world_size() if dist.is_initialized() else 1
        encoder = None
        if hp.prepared_batches:
            data = PreparedBatches(hp.prepared_batches, rank=rank, world_size=world)
        else:
            data = self._stream_data(raw, rank, world)
            encoder = FrozenInputs(checkpoint, hp.pretrained, device)
        recipe = hp.rcm
        teacher = load_video(checkpoint, device).eval().requires_grad_(False)
        teacher.cache_inference_history = os.environ.get("WALLX_RCM_CACHE_INFERENCE_HISTORY", "0") == "1"
        student = StudentObjective(copy.deepcopy(teacher).train().requires_grad_(True), recipe)
        fake = FakeObjective(copy.deepcopy(teacher).train().requires_grad_(True), recipe)
        identity = dict(teacher=str(checkpoint.resolve()),
                        teacher_sha256=file_sha256(checkpoint / "model.safetensors"),
                        rcm=asdict(recipe), data=data.identity, seed=hp.seed)
        return TrainingComponents(
            models=dict(student=student, fake=fake, teacher=teacher),
            optimizer_configs={
                "student": replace(hp.optimizer, learning_rate=recipe.student_lr,
                                   weight_decay=recipe.weight_decay),
                "fake": replace(hp.optimizer, learning_rate=recipe.fake_lr,
                                weight_decay=recipe.weight_decay),
            },
            primary="student", data=data, identity=identity, batch_encoder=encoder,
            sampling=dict(method="trigflow", steps=4, sigma_max=recipe.sigma_max,
                          time_scale=recipe.time_scale,
                          intermediate_angles=list(recipe.intermediate_angles)),
        )

    def _stream_data(self, raw, rank, world):
        from wall_x.config.loader import _build_train_config
        from wall_x.data import BuildContext, build_data

        path = Path(self.cfg.data.dataset_config_path)
        provenance = path.parent / "provenance.json"
        identity = dict(config_sha256=file_sha256(path), scope="dataset_config", cursor_replay_exact=False)
        if provenance.is_file():
            record = json.loads(provenance.read_text())
            expected = {**record["sources"], **{
                "resources/" + name: item["output_sha256"] for name, item in record["assets"].items()}}
            for name, digest in expected.items():
                if file_sha256(path.parent / name) != digest:
                    raise ValueError(f"Prepared dataset asset changed: {name}")
            identity.update(provenance_sha256=file_sha256(provenance), scope=record["scope"])
        raw["data"].update(dataset_config_path=str(path), build_val_dataset=False)
        raw["hyperparams"]["batch_size_per_gpu"] = 1
        raw["distributed"]["backend"] = "ddp"
        cfg = _build_train_config(raw, source=str(path))
        resume = getattr(self.cfg, "checkpoint", None)
        exact = None
        if resume is not None and resume.restore_dataset_state \
                and resume.resume_from and os.path.isdir(resume.resume_from):
            candidate = os.path.join(resume.resume_from, "streaming")
            if os.path.isdir(candidate):
                exact = candidate
        resume_state = {"training_checkpoint": exact} if exact is not None else None
        bundle = build_data(cfg, BuildContext(
            rank=rank, world_size=world, model_config=cfg.model,
            resume_state=resume_state))
        stream = DatasetStream(bundle, identity, exact_checkpoint=exact)
        if exact is None and resume is not None \
                and resume.restore_dataset_state and resume.resume_from:
            candidate = os.path.join(resume.resume_from, "streaming")
            if os.path.isdir(candidate):
                stream.exact_checkpoint = candidate
        return stream

    def training_stages(self, counters):
        recipe = self.cfg.hyperparams.rcm
        fake = ((UpdateStage("fake"),) * recipe.fake_updates
                if counters["student"] >= recipe.tangent_warmup else ())
        return (*fake, UpdateStage("student"))

    def prepare_training_batch(self, batch, components):
        if components.batch_encoder is not None:
            batch = components.batch_encoder(batch)
        return prepare_batch(batch)

    def forward_training_stage(self, stage, batch, components, counters):
        models = components.models
        if stage.name == "student":
            loss, terms = models["student"](
                batch, models["teacher"], unwrapped(models["fake"]).net, counters["student"])
            return dict(loss=loss, **terms)
        loss = models["fake"](batch, unwrapped(models["student"]).net, counters["fake"])
        return dict(loss=loss)

    def load_legacy_training_checkpoint(self, path, components, optimizers):
        from wall_x.trainer.fsdp_trainer.checkpoint_io import (
            _pack_live_model_state,
            _prepare_model_state,
            restore_rng_state,
        )

        state = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        canonical = lambda value: json.loads(json.dumps(value))
        if state.get("format_version") != 1 or canonical(state["identity"]) != canonical(components.identity):
            raise ValueError("rCM resume requires the same teacher, loss/sampling config and data identity")
        world = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        if len(state["ranks"]) != world or len(state["optimizers"]) != 2:
            raise ValueError("Strict resume requires the original world size and both optimizers")
        prepared = []
        for index, name in enumerate(("student", "fake")):
            model = unwrapped(components.models[name])
            weights = _prepare_model_state(
                model, state[name], require_all=True, log_fn=lambda _: None,
            )
            saved = self._legacy_optimizer_state(
                state["optimizers"][index], state[name], model, optimizers[name],
            )
            prepared.append((model, _pack_live_model_state(model, weights), optimizers[name], saved))
        for model, weights, optimizer, saved in prepared:
            model.load_state_dict(weights, strict=True)
            optimizer.load_state_dict(saved)
        components.data.load_state_dict(state["ranks"][rank]["data"])
        restore_rng_state(state["ranks"][rank]["rng"])
        return state["counters"]

    @staticmethod
    def _legacy_optimizer_state(saved, weights, model, optimizer):
        """Pack legacy Q/K/V AdamW moments exactly as the shared video weights.

        v1 saved one group in model.parameters() order, identical to its
        unbuffered state_dict order. Current checkpoints already use packed
        parameters and need no conversion.
        """
        current = optimizer.state_dict()
        if [len(g["params"]) for g in saved["param_groups"]] == [
                len(g["params"]) for g in current["param_groups"]]:
            return saved
        if len(saved["param_groups"]) != 1 or len(current["param_groups"]) != 1:
            raise ValueError("Legacy rCM optimizer conversion requires one AdamW group")
        old_ids = saved["param_groups"][0]["params"]
        if len(old_ids) != len(weights):
            raise ValueError("Legacy optimizer parameters do not match the video state")
        by_name = dict(zip(weights, old_ids))
        parameters = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        mapped, consumed = {}, set()
        for target, (name, parameter) in zip(current["param_groups"][0]["params"], parameters):
            source = [name]
            if name not in by_name:
                parent, projection, kind = name.rsplit(".", 2)
                parts = {"qkv": ("q", "k", "v"), "kv": ("k", "v"),
                         "kv_img": ("k_img", "v_img")}.get(projection, ())
                source = [f"{parent}.{part}.{kind}" for part in parts]
            if not source or any(key not in by_name for key in source):
                raise ValueError(f"Cannot map legacy optimizer parameter: {name}")
            consumed.update(source)
            states = [saved["state"].get(by_name[key], {}) for key in source]
            if not any(states):
                continue
            if any(state.keys() != states[0].keys() for state in states):
                raise ValueError(f"Inconsistent legacy AdamW state for {name}")
            result = {}
            for field, value in states[0].items():
                values = [state[field] for state in states]
                if field in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    value = torch.cat(values, dim=0) if len(values) > 1 else value
                    if value.shape != parameter.shape:
                        raise ValueError(f"Legacy AdamW moment shape mismatch: {name}")
                elif any(not torch.equal(value, v) if torch.is_tensor(value) else value != v
                         for v in values[1:]):
                    raise ValueError(f"Legacy AdamW step differs across packed projections: {name}")
                result[field] = value
            mapped[target] = result
        if consumed != weights.keys():
            raise ValueError("Legacy optimizer conversion omitted video parameters")
        return dict(state=mapped, param_groups=[{**saved["param_groups"][0],
                                                  "params": current["param_groups"][0]["params"]}])
