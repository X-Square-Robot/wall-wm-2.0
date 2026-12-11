"""VGA open-loop Video and Action denoising."""

from collections import defaultdict
from dataclasses import dataclass

import torch
from PIL import Image

from harrix.model_executors.vga.engines.native.core.cache import ExactCache, TimeConditionCache
from harrix.model_executors.vga.engines.native.core.scheduler import FlowMatchScheduler
from harrix.model_executors.vga.engines.native.sampling.cuda_graph import Fixed33CudaGraphRunner
from harrix.model_executors.vga.engines.native.sampling.streams import ActionStream, VideoStream
from harrix.model_executors.vga.engines.native.sampling.video_inputs import (
    generate_noise,
    prepare_video_inputs,
)


@dataclass(frozen=True)
class _RcmNoises:
    video_initial: torch.Tensor
    anchor: torch.Tensor
    action_initial: torch.Tensor
    video_restart: tuple[torch.Tensor, ...] | None
    action_restart: tuple[torch.Tensor, ...] | None


def _decoded_video_to_frames(video):
    video = (
        ((video.float() + 1) * 127.5)
        .clamp(0, 255)
        .to(dtype=torch.uint8, device="cpu")
        .permute(0, 2, 3, 4, 1)
        .numpy()
    )
    return [[Image.fromarray(frame) for frame in sample] for sample in video]


class DenoiseLoop:
    def __init__(
        self,
        pipe,
        *,
        cache_enabled=True,
        deployment=None,
        enable_cuda_graph=False,
        log_fn=None,
    ):
        self.pipe = pipe
        self.cache_enabled = cache_enabled
        self.deployment = deployment
        self.enable_cuda_graph = enable_cuda_graph
        self.log_fn = log_fn
        self._cuda_graph_runner = Fixed33CudaGraphRunner(self)
        self.video_scheduler = FlowMatchScheduler.from_scheduler(pipe.scheduler)
        self.action_scheduler = (
            FlowMatchScheduler.from_scheduler(pipe.action_scheduler)
            if pipe.separate_flow_matching
            else self.video_scheduler
        )
        self.time_cache_enabled = bool(
            deployment is not None
            and deployment.profile_type.startswith("video_rcm_trigflow_action_")
        )
        self.time_cache = TimeConditionCache()
        device = torch.device(pipe.device)
        self.conditioning_streams = (
            (
                torch.cuda.Stream(device=device),
                torch.cuda.Stream(device=device),
            )
            if device.type == "cuda"
            else None
        )

    def _time_cache(self):
        return self.time_cache if self.time_cache_enabled else None

    @property
    def cuda_graph_metadata(self):
        runner = getattr(self, "_cuda_graph_runner", None)
        return {
            "enabled": getattr(self, "enable_cuda_graph", False),
            "fixed_num_frames": 33,
            "t5": self.pipe.prompter.cuda_graph_metadata,
            "vae_encode": self.pipe.vae.cuda_graph_metadata,
            "denoise_core": (
                {"captures": 0, "replays": 0, "entries": 0, "failures": ()}
                if runner is None
                else runner.metadata
            ),
        }

    def clear_cuda_graphs(self):
        self.pipe.prompter.clear_cuda_graph()
        self.pipe.vae.clear_cuda_graph()
        self._cuda_graph_runner.clear()

    def _cuda_graph_eligible(
        self,
        *,
        num_frames,
        height,
        width,
        num_views,
        batch_size,
        action_sequence_length,
        video_mode,
        video_sampling_steps,
        action_mode,
        action_sampling_steps,
        skip_video_decode,
        action_history,
        has_input_image,
    ):
        return bool(
            getattr(self, "enable_cuda_graph", False)
            and self.cache_enabled
            and torch.device(self.pipe.device).type == "cuda"
            and num_frames == 33
            and height == 192
            and width == 224
            and num_views == 3
            and batch_size == 1
            and action_sequence_length == 64
            and video_mode == "rcm_trigflow"
            and video_sampling_steps == 4
            and action_mode == "ode"
            and action_sampling_steps == 4
            and self.deployment is not None
            and self.deployment.action_feature["policy"]
            == "renoise_x0_to_fixed_ode_anchor"
            and skip_video_decode
            and action_history is None
            and has_input_image
        )

    @torch.inference_mode()
    def run(
        self,
        *,
        prompt,
        input_image=None,
        num_frames=81,
        height=480,
        width=832,
        num_views=3,
        seed=None,
        tiled=True,
        cfg_scale=1.0,
        video_mode="ode",
        video_sampling_steps=50,
        action_mode="ode",
        action_sampling_steps=50,
        actions=None,
        agent_pos=None,
        view_ids=None,
        inference_batch_size=1,
        skip_video_decode=True,
        action_history=None,
        rand_device="cpu",
        denoising_strength=1.0,
    ):
        p = self.pipe
        if cfg_scale != 1.0:
            raise NotImplementedError("cfg_scale must be 1.0")
        if action_mode not in {"ode", "restart", "consistency"} or video_mode not in {
            "ode",
            "rcm_trigflow",
        }:
            raise ValueError(
                f"unsupported VGA sampling: video={video_mode}, action={action_mode}"
            )
        if action_mode in {"restart", "consistency"} and video_mode != "rcm_trigflow":
            raise ValueError("few-step Action sampling requires an RCM deployment")
        if video_mode == "rcm_trigflow" and (
            self.deployment is None
            or not self.deployment.profile_type.startswith("video_rcm_trigflow_action_")
        ):
            raise RuntimeError("RCM sampling requires an RCM deployment manifest")
        if (
            video_mode == "ode"
            and not p.separate_flow_matching
            and video_sampling_steps != action_sampling_steps
        ):
            raise ValueError(
                "Video and Action steps must match when flow matching is shared"
            )
        if video_mode == "ode":
            self.video_scheduler.set_timesteps(
                video_sampling_steps,
                denoising_strength=denoising_strength,
                shift=p.scheduler_shift,
            )
        if action_mode == "ode" and (
            p.separate_flow_matching or video_mode == "rcm_trigflow"
        ):
            self.action_scheduler.set_timesteps(
                action_sampling_steps,
                denoising_strength=denoising_strength,
                shift=p.scheduler_shift,
            )
        elif action_mode == "restart":
            points = self.deployment.action_sampling.operation_points
            self.action_scheduler.set_timesteps(
                points["num_train_timesteps"],
                denoising_strength=denoising_strength,
                shift=points["shift"],
            )

        if not isinstance(actions, torch.Tensor):
            actions = torch.as_tensor(actions)
        if actions.ndim == 2:
            actions = actions.unsqueeze(0)
        if actions.ndim != 3:
            raise ValueError(
                f"actions must have shape [B,T,D], got {tuple(actions.shape)}"
            )
        actions = actions.to(device=p.device, dtype=torch.float32)
        agent_pos = agent_pos.to(device=p.device, dtype=p.torch_dtype)
        if action_history is not None:
            action_history = action_history.to(device=p.device, dtype=p.torch_dtype)
        batch_size, action_sequence_length, _ = actions.shape
        if batch_size != inference_batch_size:
            raise ValueError(
                f"action batch {batch_size} != inference batch {inference_batch_size}"
            )
        if actions.shape[-1] != p.action_dim:
            raise ValueError(
                f"action width {actions.shape[-1]} != model width {p.action_dim}"
            )
        runtime_image = input_image if p.conditioning != "none" else None
        use_cuda_graph = self._cuda_graph_eligible(
            num_frames=num_frames,
            height=height,
            width=width,
            num_views=num_views,
            batch_size=inference_batch_size,
            action_sequence_length=action_sequence_length,
            video_mode=video_mode,
            video_sampling_steps=video_sampling_steps,
            action_mode=action_mode,
            action_sampling_steps=action_sampling_steps,
            skip_video_decode=skip_video_decode,
            action_history=action_history,
            has_input_image=runtime_image is not None,
        )
        video_inputs = prepare_video_inputs(
            p,
            prompt=prompt,
            input_image=runtime_image,
            num_frames=num_frames,
            height=height,
            width=width,
            num_views=num_views,
            batch_size=inference_batch_size,
            seed=seed,
            rand_device=rand_device,
            tiled=tiled,
            view_ids=view_ids,
            conditioning_streams=self.conditioning_streams,
            randomize_latents=video_mode != "rcm_trigflow",
            use_cuda_graph=use_cuda_graph,
        )
        if video_mode == "rcm_trigflow":
            return self._run_rcm(
                video_inputs=video_inputs,
                actions=actions,
                agent_pos=agent_pos,
                action_history=action_history,
                seed=seed,
                num_views=num_views,
                batch_size=inference_batch_size,
                tiled=tiled,
                video_sampling_steps=video_sampling_steps,
                action_mode=action_mode,
                action_sampling_steps=action_sampling_steps,
                skip_video_decode=skip_video_decode,
                use_cuda_graph=use_cuda_graph,
            )

        noisy_actions = generate_noise(
            (batch_size, action_sequence_length, p.action_dim),
            seed=seed,
            rand_device=rand_device,
            device=p.device,
            dtype=p.torch_dtype,
        )

        cache = ExactCache() if self.cache_enabled else None
        try:
            mapping = p.action_timestep_mapping
            anchor_timestep = p.action_video_condition_timestep
            if mapping is not None and anchor_timestep is not None:
                raise ValueError(
                    "set action_timestep_mapping or "
                    "action_video_condition_timestep, not both"
                )
            if anchor_timestep is not None:
                anchor_step = int(
                    torch.argmin(
                        (self.video_scheduler.timesteps - anchor_timestep).abs()
                    )
                )
                mapping = {
                    step: anchor_step
                    for step in range(len(self.action_scheduler.timesteps))
                }
            video = VideoStream(
                p.dit,
                self.video_scheduler,
                video_inputs,
                p.device,
                action_mapping=mapping,
                early_stop_for_action=skip_video_decode,
                cache=cache,
            )
            if mapping is not None:
                last = video.num_steps() - 1
                if not p.sync_action_denoising:
                    video.keep_steps = set()
                    for action_step in range(len(self.action_scheduler.timesteps)):
                        if action_step not in mapping:
                            raise ValueError(
                                f"action mapping is missing action step {action_step}"
                            )
                        video_step = mapping[action_step]
                        if not 0 <= video_step <= last:
                            raise ValueError(
                                f"action step {action_step} maps to invalid "
                                f"video step {video_step}"
                            )
                        video.keep_steps.add(video_step)
            action = ActionStream(
                p,
                self.action_scheduler,
                noisy_actions,
                agent_pos,
                action_history,
                p.action_transformer,
                mapping,
                cache,
            )
            if p.sync_action_denoising:
                generated_actions = self._run_sync(video, action)
            else:
                generated_actions = action.run_all(video.run_all())
            if cache is not None:
                cache.clear()
            generated_video = (
                []
                if skip_video_decode
                else self._decode(
                    video_inputs.latents, num_views, inference_batch_size, tiled
                )
            )
            return generated_video, generated_actions
        finally:
            if cache is not None:
                cache.clear()

    def _run_rcm(
        self,
        *,
        video_inputs,
        actions,
        agent_pos,
        action_history,
        seed,
        num_views,
        batch_size,
        tiled,
        video_sampling_steps,
        action_mode,
        action_sampling_steps,
        skip_video_decode,
        use_cuda_graph,
    ):
        if video_sampling_steps != self.deployment.video_sampling.steps:
            raise ValueError("Video steps do not match the RCM deployment manifest")
        expected_action_mode = {
            "flow_match_ode": "ode",
            "flow_match_restart": "restart",
            "flow_match_consistency": "consistency",
        }[self.deployment.action_sampling.method]
        if action_mode != expected_action_mode:
            raise ValueError("Action mode does not match the deployment manifest")
        self.deployment.validate_action_sampling_steps(action_sampling_steps)

        from harrix.model_executors.vga.engines.native.sampling.rcm import RcmTrigFlowSampler

        sampler = RcmTrigFlowSampler(self.deployment.video_sampling.operation_points)
        noises = self._generate_rcm_noises(
            video_shape=video_inputs.latents.shape,
            action_shape=actions.shape,
            seed=seed,
            video_restart_steps=sampler.steps,
            action_mode=action_mode,
            action_sampling_steps=action_sampling_steps,
            prepare_restarts=use_cuda_graph,
        )
        if use_cuda_graph:
            video_x0, generated_actions = self._cuda_graph_runner.run(
                video_inputs=video_inputs,
                agent_pos=agent_pos,
                sampler=sampler,
                noises=noises,
                action_mode=action_mode,
                action_sampling_steps=action_sampling_steps,
                seed=seed,
            )
        else:
            video_x0, generated_actions = self._execute_rcm(
                video_inputs=video_inputs,
                agent_pos=agent_pos,
                action_history=action_history,
                sampler=sampler,
                noises=noises,
                action_mode=action_mode,
                action_sampling_steps=action_sampling_steps,
                seed=seed,
            )
        if not torch.isfinite(video_x0).all():
            raise FloatingPointError("RCM Video output contains NaN or Inf")
        if not torch.isfinite(generated_actions).all():
            raise FloatingPointError("Action output contains NaN or Inf")

        p = self.pipe
        video_inputs.latents = video_x0.to(dtype=p.torch_dtype)
        generated_video = (
            []
            if skip_video_decode
            else self._decode(video_inputs.latents, num_views, batch_size, tiled)
        )
        return generated_video, generated_actions

    def _generate_rcm_noises(
        self,
        *,
        video_shape,
        action_shape,
        seed,
        video_restart_steps,
        action_mode,
        action_sampling_steps,
        prepare_restarts,
    ):
        p = self.pipe
        generator = torch.Generator(device=p.device)
        if seed is not None:
            generator.manual_seed(int(seed))
        video_initial = torch.randn(
            video_shape,
            device=p.device,
            dtype=p.torch_dtype,
            generator=generator,
        )
        anchor = torch.randn(
            video_shape,
            device=p.device,
            dtype=p.torch_dtype,
            generator=generator,
        )
        action_initial = torch.randn(
            action_shape,
            device=p.device,
            dtype=p.torch_dtype,
            generator=generator,
        )

        video_restart = None
        if prepare_restarts:
            video_generator = torch.Generator(device=p.device)
            video_offset = self.deployment.video_sampling.operation_points[
                "restart_seed_offset"
            ]
            if seed is not None:
                video_generator.manual_seed(int(seed) + video_offset)
            video_restart = tuple(
                torch.randn(
                    video_shape,
                    device=p.device,
                    dtype=torch.float32,
                    generator=video_generator,
                )
                for _ in range(max(0, video_restart_steps - 1))
            )

        action_restart = None
        if prepare_restarts and action_mode == "restart":
            action_generator = torch.Generator(device=p.device)
            action_offset = self.deployment.action_sampling.operation_points[
                "restart_seed_offset"
            ]
            if seed is not None:
                action_generator.manual_seed(int(seed) + action_offset)
            action_restart = tuple(
                torch.randn(
                    action_shape,
                    device=p.device,
                    dtype=p.torch_dtype,
                    generator=action_generator,
                )
                for _ in range(max(0, action_sampling_steps - 1))
            )
        return _RcmNoises(
            video_initial=video_initial,
            anchor=anchor,
            action_initial=action_initial,
            video_restart=video_restart,
            action_restart=action_restart,
        )

    def _execute_rcm(
        self,
        *,
        video_inputs,
        agent_pos,
        action_history,
        sampler,
        noises,
        action_mode,
        action_sampling_steps,
        seed,
        prepared_rcm=None,
        prepared_teacher=None,
        prepared_action=None,
        video_rope=None,
        view_rope=None,
        validate_output=True,
    ):
        p = self.pipe
        cache_options = {"video_rope": video_rope, "view_rope": view_rope}
        student_cache = ExactCache(**cache_options) if self.cache_enabled else None
        action_cache = ExactCache(**cache_options) if self.cache_enabled else None
        try:
            student = p.activate_video_student()
            video_generator = None
            if noises.video_restart is None:
                video_generator = torch.Generator(device=p.device)
                video_offset = self.deployment.video_sampling.operation_points[
                    "restart_seed_offset"
                ]
                if seed is not None:
                    video_generator.manual_seed(int(seed) + video_offset)
            video_x0 = sampler.sample(
                student,
                video_inputs,
                noises.video_initial,
                generator=video_generator,
                cache=student_cache,
                time_cache=self._time_cache(),
                noises=noises.video_restart,
                prepared_steps=prepared_rcm,
                validate_output=validate_output,
            )
            if student_cache is not None:
                student_cache.clear()

            teacher = p.activate_video_teacher()
            block_features = self._action_video_features(
                teacher=teacher,
                video_inputs=video_inputs,
                video_initial=noises.video_initial,
                video_x0=video_x0,
                anchor_noise=noises.anchor,
                cache=action_cache,
                time_cache=self._time_cache(),
                prepared_steps=prepared_teacher,
            )
            action_mapping = (
                dict.fromkeys(range(len(self.action_scheduler.timesteps)), 0)
                if action_mode == "ode"
                else None
            )
            action = ActionStream(
                p,
                self.action_scheduler,
                noises.action_initial,
                agent_pos,
                action_history,
                p.action_transformer,
                action_mapping=action_mapping,
                cache=action_cache,
                time_model=teacher,
                time_cache=self._time_cache(),
            )
            if prepared_action is not None and action_mode == "ode":
                action.prepared_steps = prepared_action
            if action_mode == "ode":
                generated_actions = action.run_all([block_features])
            else:
                action_points = self.deployment.action_sampling.operation_points
                if action_mode == "restart":
                    action_generator = None
                    if noises.action_restart is None:
                        action_generator = torch.Generator(device=p.device)
                        if seed is not None:
                            action_generator.manual_seed(
                                int(seed) + action_points["restart_seed_offset"]
                            )
                    generated_actions = action.run_restart(
                        block_features,
                        timesteps=action_points["timesteps"],
                        steps=action_sampling_steps,
                        generator=action_generator,
                        noises=noises.action_restart,
                        prepared_steps=prepared_action,
                        validate_output=validate_output,
                    )
                else:
                    action_generator = torch.Generator(device=p.device)
                    if seed is not None:
                        action_generator.manual_seed(
                            int(seed) + action_points["renoise_seed_offset"]
                        )
                    path = self.deployment.action_sampling.path_for_steps(
                        action_sampling_steps
                    )
                    generated_actions = action.run_consistency(
                        block_features,
                        path=path,
                        generator=action_generator,
                    )
            return video_x0, generated_actions
        finally:
            if student_cache is not None:
                student_cache.clear()
            if action_cache is not None:
                action_cache.clear()

    def _action_video_features(
        self,
        *,
        teacher,
        video_inputs,
        video_initial,
        video_x0,
        anchor_noise,
        cache,
        time_cache,
        prepared_steps=None,
    ):
        from harrix.model_executors.vga.engines.native.models.video import model_fn
        from harrix.model_executors.vga.engines.native.sampling.rcm import _pin_first_frame

        feature = self.deployment.action_feature
        policy = feature["policy"]
        if policy == "renoise_x0_to_fixed_ode_anchor":
            scheduler = FlowMatchScheduler.from_scheduler(self.pipe.scheduler)
            scheduler.set_timesteps(
                feature.get(
                    "video_ode_steps",
                    len(self.action_scheduler.timesteps),
                ),
                shift=self.pipe.scheduler_shift,
            )
            anchor_index = feature["video_step_index"]
            if anchor_index >= len(scheduler.timesteps):
                raise ValueError("Action Video anchor is outside the ODE grid")
            prepared = None if prepared_steps is None else prepared_steps[anchor_index]
            anchor_t = (
                scheduler.timesteps[anchor_index]
                if prepared is None
                else prepared.timestep
            ).reshape(1)
            sigma = (
                scheduler._sigma(anchor_t)[1] if prepared is None else prepared.sigma
            )
            noise = _pin_first_frame(
                anchor_noise, video_inputs.first_frame_latents
            ).float()
            state = (1.0 - float(sigma)) * video_x0 + float(sigma) * noise
            state = _pin_first_frame(state, video_inputs.first_frame_latents)
        elif policy == "teacher_ode_to_fixed_anchor":
            scheduler = FlowMatchScheduler.from_scheduler(self.pipe.scheduler)
            scheduler.set_timesteps(
                feature["video_ode_steps"],
                shift=self.pipe.scheduler_shift,
            )
            anchor_index = feature["video_step_index"]
            if not 0 <= anchor_index < len(scheduler.timesteps):
                raise ValueError("Action Video anchor is outside the ODE grid")
            state = _pin_first_frame(video_initial, video_inputs.first_frame_latents)
            for index in range(anchor_index):
                prepared = None if prepared_steps is None else prepared_steps[index]
                timestep = (
                    scheduler.timesteps[index]
                    if prepared is None
                    else prepared.timestep
                ).reshape(1)
                velocity = model_fn(
                    dit=teacher,
                    latents=state,
                    timestep=(
                        timestep.to(
                            device=self.pipe.device,
                            dtype=torch.float32,
                        )
                        if prepared is None
                        else prepared.model_timestep
                    ),
                    context=video_inputs.context,
                    num_views=video_inputs.num_views,
                    view_ids=video_inputs.view_ids,
                    fuse_vae_embedding_in_latents=video_inputs.has_first_frame,
                    cache=cache,
                    time_cache=None if prepared is None else time_cache,
                    time_cache_key=(
                        None
                        if prepared is None
                        else ("action_video_teacher", index, float(timestep))
                    ),
                )
                state = (
                    scheduler.step(velocity, timestep, state)
                    if prepared is None
                    else scheduler.step_prepared(velocity, prepared, state)
                )
                state = _pin_first_frame(state, video_inputs.first_frame_latents)
            anchor_prepared = (
                None if prepared_steps is None else prepared_steps[anchor_index]
            )
            anchor_t = (
                scheduler.timesteps[anchor_index]
                if anchor_prepared is None
                else anchor_prepared.timestep
            ).reshape(1)
        else:
            raise ValueError(f"unsupported Action Video feature policy: {policy}")

        expected_t = feature["video_timestep"]
        if abs(float(anchor_t) - expected_t) > 1e-4:
            raise ValueError(
                f"Action Video anchor mismatch: {float(anchor_t)} != {expected_t}"
            )
        _, _, block_features = model_fn(
            dit=teacher,
            latents=state,
            timestep=(
                anchor_t.to(
                    device=self.pipe.device,
                    dtype=torch.float32,
                )
                if prepared_steps is None
                else prepared_steps[anchor_index].model_timestep
            ),
            context=video_inputs.context,
            num_views=video_inputs.num_views,
            view_ids=video_inputs.view_ids,
            fuse_vae_embedding_in_latents=video_inputs.has_first_frame,
            return_video_features=True,
            cache=cache,
            time_cache=time_cache,
            time_cache_key=("action_video_anchor", float(anchor_t)),
        )
        return block_features

    def _run_sync(self, video, action):
        groups = defaultdict(list)
        last_video_step = len(video.scheduler.timesteps) - 1
        for action_step in range(len(action.scheduler.timesteps)):
            if action.mapping is not None and action_step not in action.mapping:
                raise ValueError(f"action mapping is missing action step {action_step}")
            video_step = (
                action.mapping[action_step]
                if action.mapping is not None
                else action_step
            )
            if not 0 <= video_step <= last_video_step:
                raise ValueError(
                    f"action step {action_step} maps to invalid video step {video_step}"
                )
            groups[video_step].append(action_step)

        completed = 0
        for video_step in range(video.num_steps()):
            features = video.step(video_step, keep_on_device=True)
            for action_step in groups.get(video_step, ()):
                action.step(action_step, features)
                completed += 1
        if completed != len(action.scheduler.timesteps):
            raise RuntimeError(
                f"synchronous action denoising completed {completed}/"
                f"{len(action.scheduler.timesteps)} steps"
            )
        return action.noisy_actions

    def _decode(self, latents, num_views, batch_size, tiled):
        p = self.pipe
        videos = []
        for view in range(num_views):
            indices = range(view, batch_size * num_views, num_views)
            decoded = p.vae.decode(
                latents[list(indices)],
                device=p.device,
                tiled=tiled,
                tile_size=(30, 52),
                tile_stride=(15, 26),
            )
            batches = _decoded_video_to_frames(decoded)
            videos.append(batches[0] if batch_size == 1 else batches)
        return videos
