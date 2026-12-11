"""Fixed-shape CUDA Graph orchestration for VGA denoising."""

from __future__ import annotations

import torch

from harrix.model_executors.vga.engines.native.core.cuda_graph import ExactCudaGraph
from harrix.model_executors.vga.engines.native.core.scheduler import FlowMatchScheduler
from harrix.model_executors.vga.engines.native.models.video import (
    _prepare_view_rope,
    _rope_frequencies,
)
from harrix.model_executors.vga.engines.native.sampling.video_inputs import VideoInputs


class Fixed33CudaGraphRunner:
    """Capture the fixed 33-frame RCM and Action path with eager parity guards."""

    def __init__(self, loop):
        self.loop = loop
        self.graph = None
        self.disabled_reason = None
        self._video_rope = None
        self._grid = None

    @property
    def metadata(self):
        metadata = (
            {"captures": 0, "replays": 0, "entries": 0, "failures": ()}
            if self.graph is None
            else self.graph.metadata
        )
        if self.disabled_reason is not None:
            metadata = {**metadata, "disabled_reason": self.disabled_reason}
        return metadata

    def clear(self):
        if self.graph is not None:
            self.graph.clear()
        self.graph = None
        self.disabled_reason = None
        self._video_rope = None
        self._grid = None

    def _eager(self, **kwargs):
        return self.loop._execute_rcm(action_history=None, **kwargs)

    def _disable(self, reason):
        self.disabled_reason = reason
        if self.graph is not None:
            self.graph.clear()
        if self.loop.log_fn is not None:
            self.loop.log_fn("VGA 33-frame CUDA Graph disabled: %s", reason)

    def _build(
        self,
        *,
        video_inputs,
        sampler,
        noises,
        action_mode,
        action_sampling_steps,
        seed,
    ):
        loop = self.loop
        pipe = loop.pipe
        student = pipe.activate_video_student()
        prepared_rcm = sampler.prepare_steps(
            device=pipe.device,
            model_dtype=next(student.parameters()).dtype,
        )

        latent_shape = noises.video_initial.shape
        self._grid = tuple(
            latent_shape[index + 2] // student.patch_size[index] for index in range(3)
        )
        self._video_rope = _rope_frequencies(
            student,
            *self._grid,
            pipe.device,
        )

        feature = loop.deployment.action_feature
        teacher_scheduler = FlowMatchScheduler.from_scheduler(pipe.scheduler)
        teacher_scheduler.set_timesteps(
            feature.get("video_ode_steps", len(loop.action_scheduler.timesteps)),
            shift=pipe.scheduler_shift,
        )
        prepared_teacher = teacher_scheduler.prepare_steps(
            dtype=torch.float32,
            device=pipe.device,
        )
        if action_mode == "restart":
            action_points = loop.deployment.action_sampling.operation_points
            prepared_action = tuple(
                loop.action_scheduler.prepare_timestep(
                    timestep,
                    dtype=pipe.torch_dtype,
                    device=pipe.device,
                )
                for timestep in action_points["timesteps"][:action_sampling_steps]
            )
        else:
            prepared_action = loop.action_scheduler.prepare_steps(
                dtype=pipe.torch_dtype,
                device=pipe.device,
            )

        num_views = video_inputs.num_views
        noises_type = type(noises)
        video_rope = self._video_rope

        def graph_core(
            context,
            first_frame,
            view_ids,
            state,
            video_initial,
            anchor,
            action_initial,
            video_restart,
            action_restart,
            view_rope,
        ):
            static_inputs = VideoInputs(
                latents=torch.empty_like(video_initial),
                context=context,
                num_views=num_views,
                view_ids=view_ids,
                first_frame_latents=first_frame,
            )
            static_noises = noises_type(
                video_initial=video_initial,
                anchor=anchor,
                action_initial=action_initial,
                video_restart=video_restart,
                action_restart=action_restart,
            )
            return loop._execute_rcm(
                video_inputs=static_inputs,
                agent_pos=state,
                action_history=None,
                sampler=sampler,
                noises=static_noises,
                action_mode=action_mode,
                action_sampling_steps=action_sampling_steps,
                seed=seed,
                prepared_rcm=prepared_rcm,
                prepared_teacher=prepared_teacher,
                prepared_action=prepared_action,
                video_rope=video_rope,
                view_rope=view_rope,
                validate_output=False,
            )

        self.graph = ExactCudaGraph(
            graph_core,
            name="VGA 33-frame denoise core",
            max_entries=1,
            log_fn=loop.log_fn,
        )

    def _inputs(self, video_inputs, agent_pos, noises):
        pipe = self.loop.pipe
        view_ids, view_rope = _prepare_view_rope(
            pipe.activate_video_student(),
            video_inputs.view_ids,
            video_inputs.num_views,
            noises.video_initial.shape[0],
            *self._grid,
            pipe.device,
        )
        return (
            video_inputs.context,
            video_inputs.first_frame_latents,
            view_ids,
            agent_pos,
            noises.video_initial,
            noises.anchor,
            noises.action_initial,
            noises.video_restart,
            () if noises.action_restart is None else noises.action_restart,
            view_rope,
        )

    def run(
        self,
        *,
        video_inputs,
        agent_pos,
        sampler,
        noises,
        action_mode,
        action_sampling_steps,
        seed,
    ):
        eager_kwargs = {
            "video_inputs": video_inputs,
            "agent_pos": agent_pos,
            "sampler": sampler,
            "noises": noises,
            "action_mode": action_mode,
            "action_sampling_steps": action_sampling_steps,
            "seed": seed,
        }
        if self.disabled_reason is not None:
            return self._eager(**eager_kwargs)
        if video_inputs.first_frame_latents is None:
            self._disable("first-frame conditioning is required")
            return self._eager(**eager_kwargs)
        if noises.video_restart is None:
            self._disable("Video restart noise tensors are required")
            return self._eager(**eager_kwargs)

        first_capture = self.graph is None
        if first_capture:
            try:
                self._build(
                    video_inputs=video_inputs,
                    sampler=sampler,
                    noises=noises,
                    action_mode=action_mode,
                    action_sampling_steps=action_sampling_steps,
                    seed=seed,
                )
            except (RuntimeError, ValueError) as error:
                self._disable(f"setup failed: {error}")
                return self._eager(**eager_kwargs)

        graph_inputs = self._inputs(video_inputs, agent_pos, noises)
        if not first_capture:
            return self.graph(*graph_inputs)

        eager_result = self._eager(**eager_kwargs)
        graph_result = self.graph(*graph_inputs)
        metadata = self.graph.metadata
        if metadata["entries"] == 0:
            failures = metadata["failures"]
            self._disable(
                failures[0] if failures else "capture produced no graph entry"
            )
            return eager_result

        differences = [
            float((eager.float() - graphed.float()).abs().max())
            for eager, graphed in zip(eager_result, graph_result, strict=True)
            if not torch.equal(eager, graphed)
        ]
        if differences:
            self._disable(
                "eager compatibility guard failed "
                f"(max_abs_diff={max(differences):.9g})"
            )
            return eager_result
        return graph_result


__all__ = ["Fixed33CudaGraphRunner"]
