"""VGA action and video denoising streams."""

import torch

from harrix.model_executors.vga.engines.native.core.ops import sinusoidal_embedding_1d
from harrix.model_executors.vga.engines.native.models.video import model_fn


class ActionStream:
    def __init__(
        self,
        pipe,
        scheduler,
        noisy_actions,
        agent_pos,
        action_history,
        action_model,
        action_mapping=None,
        cache=None,
        time_model=None,
        time_cache=None,
    ):
        self.pipe = pipe
        self.noisy_actions = noisy_actions
        self.agent_pos = agent_pos
        self.action_history = action_history
        self.action_model = action_model
        self.scheduler = scheduler
        self.mapping = action_mapping
        self.cache = cache
        self.time_model = pipe.dit if time_model is None else time_model
        self.time_cache = time_cache
        self.schedule_key = tuple(float(value) for value in scheduler.timesteps)
        self.feature_source = None
        self.prepared_features = None
        self.prepared_steps = None

    def _prepare_features(self, block_feats):
        if block_feats is not self.feature_source:
            if self.cache is not None:
                self.cache.bind_action_features(block_feats)
            self.feature_source = block_feats
            self.prepared_features = [
                feature.to(self.pipe.device) for feature in block_feats
            ]
        return self.prepared_features

    def _predict(
        self,
        timestep,
        block_feats,
        *,
        exact_timestep=False,
        time_cache_key=None,
        model_timestep=None,
    ):
        p = self.pipe
        block_feats = self._prepare_features(block_feats)

        if model_timestep is not None:
            a_t = model_timestep
        elif exact_timestep:
            a_t = torch.as_tensor(
                timestep,
                dtype=p.torch_dtype,
                device=p.device,
            ).reshape(-1)
            if a_t.numel() != 1:
                raise ValueError("Action timestep must contain one value")
        else:
            a_t = self.scheduler.resolve_timestep(
                timestep,
                dtype=p.torch_dtype,
                device=p.device,
            )

        def compute_time_modulation():
            time_dtype = self.time_model.time_embedding[0].weight.dtype
            t_embed = self.time_model.time_embedding(
                sinusoidal_embedding_1d(
                    self.time_model.freq_dim, a_t, output_dtype=time_dtype
                )
            )
            return (
                self.time_model.time_projection(t_embed)
                .unflatten(1, (6, self.time_model.dim))
                .to(dtype=self.noisy_actions.dtype)
            )

        if self.time_cache is None:
            t_mod = compute_time_modulation()
        else:
            key = (
                time_cache_key,
                a_t.dtype,
                a_t.device,
                self.noisy_actions.dtype,
                self.noisy_actions.device,
            )
            t_mod = self.time_cache.get_or_create(
                "action", self.time_model, key, compute_time_modulation
            )

        return self.action_model(
            self.noisy_actions,
            self.agent_pos,
            block_feats,
            t_mod,
            self.action_history,
            active_head=p._action_infer_pred_type,
            cache=self.cache,
        )

    def step(self, a_id, block_feats):
        prepared = None if self.prepared_steps is None else self.prepared_steps[a_id]
        timestep = (
            self.scheduler.timesteps[a_id] if prepared is None else prepared.timestep
        )
        pred = self._predict(
            timestep,
            block_feats,
            time_cache_key=("schedule", self.schedule_key, a_id),
            model_timestep=None if prepared is None else prepared.model_timestep,
        )
        if prepared is None:
            self.noisy_actions = self.scheduler.step(
                pred,
                timestep,
                self.noisy_actions,
                pred_type=self.pipe._action_infer_pred_type,
            )
        else:
            self.noisy_actions = self.scheduler.step_prepared(
                pred,
                prepared,
                self.noisy_actions,
                pred_type=self.pipe._action_infer_pred_type,
            )
        return self.noisy_actions

    def run_all(self, feats_per_step):
        if not feats_per_step:
            raise ValueError("Action denoising requires Video features")
        for a_id in range(len(self.scheduler.timesteps)):
            if self.mapping is not None and a_id not in self.mapping:
                raise ValueError(f"action mapping is missing action step {a_id}")
            v_id = self.mapping[a_id] if self.mapping is not None else a_id
            if isinstance(v_id, bool) or not isinstance(v_id, int):
                raise TypeError(
                    f"action step {a_id} maps to non-integer video step {v_id!r}"
                )
            if not 0 <= v_id < len(feats_per_step):
                raise ValueError(
                    f"action step {a_id} maps to invalid video step {v_id}; "
                    f"available steps: 0..{len(feats_per_step) - 1}"
                )
            block_feats = feats_per_step[v_id]
            if block_feats is None:
                raise RuntimeError(f"video features for step {v_id} were not retained")
            self.noisy_actions = self.step(a_id, block_feats)
        return self.noisy_actions

    def run_restart(
        self,
        block_feats,
        *,
        timesteps,
        steps,
        generator,
        noises=None,
        prepared_steps=None,
        validate_output=True,
    ):
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError("Action restart steps must be a positive integer")
        if steps > len(timesteps):
            raise ValueError(
                f"Action restart requests {steps} steps, but the path has "
                f"{len(timesteps)}"
            )
        selected = timesteps[:steps]
        if noises is not None and len(noises) != max(0, len(selected) - 1):
            raise ValueError("Action restart noise count must equal steps - 1")
        if prepared_steps is not None and len(prepared_steps) != len(selected):
            raise ValueError(
                "prepared Action restart steps do not match selected steps"
            )
        for index, raw_timestep in enumerate(selected):
            prepared = None if prepared_steps is None else prepared_steps[index]
            timestep = (
                self.scheduler.resolve_timestep(
                    raw_timestep,
                    dtype=torch.float32,
                    device=self.pipe.device,
                )
                if prepared is None
                else prepared.timestep
            )
            prediction = self._predict(
                timestep,
                block_feats,
                time_cache_key=("restart", self.schedule_key, float(raw_timestep)),
                model_timestep=None if prepared is None else prepared.model_timestep,
            )
            clean = (
                self.scheduler.invert_to_data_domain(
                    prediction,
                    self.noisy_actions,
                    timestep,
                    pred_type=self.pipe._action_infer_pred_type,
                )
                if prepared is None
                else self.scheduler.invert_to_data_domain_prepared(
                    prediction,
                    self.noisy_actions,
                    prepared.sigma,
                    pred_type=self.pipe._action_infer_pred_type,
                )
            )
            if index + 1 == len(selected):
                self.noisy_actions = clean
                break
            noise = (
                torch.randn(
                    clean.shape,
                    device=clean.device,
                    dtype=clean.dtype,
                    generator=generator,
                )
                if noises is None
                else noises[index]
            )
            next_prepared = (
                None if prepared_steps is None else prepared_steps[index + 1]
            )
            self.noisy_actions = (
                self.scheduler.add_noise(
                    clean,
                    noise,
                    self.scheduler.resolve_timestep(
                        selected[index + 1],
                        dtype=torch.float32,
                        device=self.pipe.device,
                    ),
                )
                if next_prepared is None
                else self.scheduler.add_noise_prepared(
                    clean,
                    noise,
                    next_prepared.sigma,
                )
            )
        if validate_output and not torch.isfinite(self.noisy_actions).all():
            raise FloatingPointError("Action output contains NaN or Inf")
        return self.noisy_actions

    def run_consistency(self, block_feats, *, path, generator):
        timesteps = path["timesteps"]
        sigmas = path["sigmas"]
        if not timesteps:
            raise ValueError("Action consistency path must not be empty")
        if len(timesteps) != len(sigmas):
            raise ValueError(
                "Action consistency timesteps and sigmas must have equal length"
            )
        for index, (timestep, sigma) in enumerate(zip(timesteps, sigmas)):
            prediction = self._predict(
                timestep,
                block_feats,
                exact_timestep=True,
                time_cache_key=("consistency", float(timestep)),
            )
            if self.pipe._action_infer_pred_type == "x_pred":
                clean = prediction
            else:
                clean = self.noisy_actions - sigma * prediction
            if index + 1 == len(timesteps):
                self.noisy_actions = clean
                break
            noise = torch.randn(
                clean.shape,
                device=clean.device,
                dtype=clean.dtype,
                generator=generator,
            )
            next_sigma = sigmas[index + 1]
            self.noisy_actions = (1.0 - next_sigma) * clean + next_sigma * noise
        if not torch.isfinite(self.noisy_actions).all():
            raise FloatingPointError("Action output contains NaN or Inf")
        return self.noisy_actions


class VideoStream:
    def __init__(
        self,
        model,
        scheduler,
        inputs,
        device,
        action_mapping=None,
        early_stop_for_action=True,
        cache=None,
    ):
        self.model = model
        self.scheduler = scheduler
        self.inputs = inputs
        self.device = device
        self.action_mapping = action_mapping
        self.early_stop_for_action = early_stop_for_action
        self.keep_steps = None
        self.cache = cache

    def num_steps(self):
        if self.action_mapping is not None:
            if not self.action_mapping:
                raise ValueError("action_mapping must not be empty")
            for action_step, video_step in self.action_mapping.items():
                if (
                    isinstance(action_step, bool)
                    or not isinstance(action_step, int)
                    or action_step < 0
                ):
                    raise ValueError(
                        f"action_mapping contains invalid action step {action_step!r}"
                    )
                if isinstance(video_step, bool) or not isinstance(video_step, int):
                    raise TypeError(
                        f"action step {action_step!r} maps to non-integer "
                        f"video step {video_step!r}"
                    )
                if not 0 <= video_step < len(self.scheduler.timesteps):
                    raise ValueError(
                        f"action step {action_step!r} maps to invalid video step "
                        f"{video_step}; available steps: "
                        f"0..{len(self.scheduler.timesteps) - 1}"
                    )
            if self.early_stop_for_action:
                return max(self.action_mapping.values()) + 1
        return len(self.scheduler.timesteps)

    def step(self, step_id, keep_on_device=False):
        timestep = (
            self.scheduler.timesteps[step_id]
            .unsqueeze(0)
            .to(dtype=self.inputs.latents.dtype, device=self.device)
        )
        noise_pred, _, block_feats = model_fn(
            dit=self.model,
            latents=self.inputs.latents,
            timestep=timestep,
            context=self.inputs.context,
            num_views=self.inputs.num_views,
            view_ids=self.inputs.view_ids,
            fuse_vae_embedding_in_latents=self.inputs.has_first_frame,
            return_video_features=True,
            cache=self.cache,
        )
        if keep_on_device:
            feats = list(block_feats)
        elif self.keep_steps is None:
            feats = [f.to("cpu") for f in block_feats]
        elif step_id in self.keep_steps:
            feats = list(block_feats)
        else:
            feats = None
        self.inputs.latents = self.scheduler.step(
            noise_pred,
            self.scheduler.timesteps[step_id],
            self.inputs.latents,
        )
        if self.inputs.has_first_frame:
            self.inputs.latents[:, :, :1] = self.inputs.first_frame_latents
        return feats

    def run_all(self):
        return [self.step(i) for i in range(self.num_steps())]
