"""Qwen3.5 checkpoint preprocessing assets (Dataset V2 semantics).

Uses the Dataset V2 text processor
(``wallx_task_instruction``), right-padding without truncation plus a
fail-loud ``max_seq_length`` guard, and a single-stage PIL BICUBIC image
resize that stays pixel-consistent with Dataset V2 validation. Images remain
PIL for the qwen3/qwen3_5 vision processor path.
"""

from __future__ import annotations

from typing import Any

import dataclasses
from collections.abc import Mapping

import numpy as np
from PIL import Image
from qwen_vl_utils.vision_process import smart_resize

from harrix.common.robot import RobotExecutorRequest
from harrix.model_executors.qwen_vlact.inputs import (
    collect_state_inputs,
    move_to_device,
)
from harrix.model_executors.qwen_vlact.normalizers import NormalizerBundle
from x2robot_utils.constants import CAM_NAME_MAPPING
from x2robot_utils.constants.registry import registry_list
from x2robot_utils.text_templates import (
    get_prologue_with_embodied_information,
    preprocesser_call,
)
from wall_x.utils.timers import ScopeTimer
from harrix.model_executors.base import InputPreprocessor
from harrix.model_executors.rtc import validate_rtc_batch

_ROLE_START = "<|im_start|>"
_ROLE_END = "<|im_end|>"
_VISION_START = "<|vision_start|>"
_VISION_END = "<|vision_end|>"
_IMAGE_PAD = "<|image_pad|>"
_PROPRI = "<|propri|>"
_ACTION = "<|action|>"


def ensure_qwen3_processor(processor):
    """qwen3_5 checkpoints must resolve to the Qwen3 VL processor."""

    processor_name = type(processor).__name__
    if processor_name != "Qwen3VLProcessor":
        raise TypeError(
            "qwen3_5 checkpoint requires Qwen3VLProcessor, got "
            f"{type(processor).__module__}.{processor_name}"
        )


@dataclasses.dataclass(frozen=True)
class Qwen3_5NormalizerBundle(NormalizerBundle):
    """Family nominal type over the shared lineage bundle."""


@dataclasses.dataclass(frozen=True)
class Qwen3_5PreparedInput:
    """Family-prepared Qwen3.5 input before engine-specific packing."""

    requests: list[RobotExecutorRequest]
    model_input: dict

    #: The validated RTC batch, or None when no request carried an RTC context.
    #: Both tracks used to compute this themselves from ``requests`` -- the same
    #: two lines twice per family -- and then diverge on what to do with it:
    #: the wallx track rejects it, the harrix track prepares a prefix from it.
    #: Validating is family work and belongs here; deciding is track work and
    #: stays in the engine.
    rtc_batch: Any = None

    @property
    def batch_size(self) -> int:
        """How many requests this batch holds.

        The engines needed a count and were reading len(prepared.requests) for
        it, which meant carrying the neutral form into the track just to size
        an output -- and leaving every other field on the request reachable
        from there.
        """

        return len(self.requests)

    @property
    def action_contexts(self):
        """The per-request state the postprocessor writes decoded actions into.

        Naming it here is what lets every family's postprocessor take the same
        second argument. Reaching through ``requests`` for it, as the decoder
        used to, meant the (3) -> (2) role held a reference to the neutral
        form it is supposed to be producing.
        """

        return [request.observation.state for request in self.requests]


class Qwen3_5InputPreprocessor(InputPreprocessor):
    """Qwen3.5 typed requests -> one family-prepared model input batch."""

    def __init__(
        self,
        config,
        *,
        processor,
        normalizers,
        logger,
    ):
        ensure_qwen3_processor(processor)
        self.config = config
        self.processor = processor
        self.normalizers = normalizers
        self.logger = logger
        self.cam_names = tuple(config.cam_names)
        self._dataset_v2_text_processor = None

    def prepare_batch(self, requests):
        if not requests:
            raise ValueError("Qwen3.5 prepare_batch requires at least one request")
        if not all(isinstance(request, RobotExecutorRequest) for request in requests):
            raise TypeError("Qwen3.5 preprocessor requires RobotExecutorRequest")
        prompts = [self._action_prompt(request.instruction) for request in requests]
        model_input = self.construct_model_input(
            [request.observation for request in requests],
            [prompt[0] for prompt in prompts],
            [prompt[1] for prompt in prompts],
        )
        return Qwen3_5PreparedInput(
            requests=list(requests),
            model_input=model_input,
            # Validated once here rather than once per track. What to do with
            # the result still differs by track and stays in the engine.
            rtc_batch=validate_rtc_batch(
                [request.rtc for request in requests],
                require_uniform_delay=True,
            ),
        )

    # ---- prompt (Dataset V2 text-processor semantics) ----

    def _action_prompt(self, instruction):
        text_type = getattr(self.config.data_config, "text_processor_type", "")
        text_params = (
            getattr(self.config.data_config, "text_processor_params", {}) or {}
        )
        dataset_text_processor = self._get_dataset_v2_text_processor(text_type)
        use_embodied_ratio = text_params.get(
            "use_embodied_prompt_ratio",
            self.config.train_config["data"].get(
                "use_embodied_system_prompt_ratio", 0
            ),
        )
        if use_embodied_ratio > 0:
            robot_id = getattr(self.config, "robot_id", 0)
            if self.normalizers.prompt_key not in registry_list(
                "text_template_robot_type_lookup_datasets"
            ):
                robot_id = 0
            cam_name_mapping = {name: name for name in self.cam_names}
            if dataset_text_processor is not None:
                prologue = dataset_text_processor._build_embodied_prologue(
                    self.normalizers.prompt_key,
                    cam_name_mapping,
                    str(robot_id),
                    "",
                )
            else:
                prologue = get_prologue_with_embodied_information(
                    dataset_name=self.normalizers.prompt_key,
                    cam_mapping=cam_name_mapping,
                    robot_id=robot_id,
                    uid="",
                    config=self.config.data_config,
                )
        else:
            prologue = (
                f"{_ROLE_START}system\nYou are a helpful assistant.{_ROLE_END}\n"
            )
        user_request = f"{_ROLE_START}user\nObservation:"
        for cam_name in self.cam_names:
            if dataset_text_processor is not None:
                display_name = dataset_text_processor.cam_name_mapping.get(
                    cam_name, cam_name
                )
            else:
                display_name = CAM_NAME_MAPPING[cam_name]
            user_request += (
                f" {display_name}: {_VISION_START}{_IMAGE_PAD}{_VISION_END}"
            )
        text_prompt = (
            "\nPredict the next action in robot action.\n"
            f"Proprioception: {_PROPRI}\n"
        )

        if text_type == "wallx_task_instruction":
            if isinstance(instruction, Mapping):
                task = self._sanitize_runtime_instruction(
                    instruction.get("task", ""), text_params
                )
                detail = self._sanitize_runtime_instruction(
                    instruction.get("detail", ""), text_params
                )
            else:
                task = self._sanitize_runtime_instruction(instruction, text_params)
                detail = ""
            instruction_lines = []
            if task:
                instruction_lines.append(f"Task: {task}")
            if detail:
                instruction_lines.append(f"Instruction: {detail}")
            instruction_text = "\n".join(instruction_lines)
            user_message = (
                f"{user_request}\n{instruction_text}{text_prompt}{_ROLE_END}\n"
            )
        else:
            user_message = (
                f"{user_request}\nInstruction: {instruction}{text_prompt}"
                f"{_ROLE_END}\n"
            )
        assistant_message = f"{_ROLE_START}assistant\n"
        configured_horizon = int(
            text_params.get("action_chunk_size", self.config.action_horizon)
        )
        if configured_horizon != self.config.action_horizon:
            raise ValueError(
                "text processor action_chunk_size does not match inference "
                f"action_horizon: {configured_horizon} != {self.config.action_horizon}"
            )
        # Dataset V2 strips <|action_ar|><|im_end|> when no ground-truth AR
        # action is present. Online flow inference follows that exact branch.
        prefix = prologue + user_message + assistant_message
        postfix = _ACTION * configured_horizon
        return prefix, postfix

    @staticmethod
    def _sanitize_runtime_instruction(value, text_params):
        words = str(value or "").strip().split()
        max_words = int(text_params.get("max_instruction_words", 256))
        if len(words) > max_words:
            raise ValueError(
                "Runtime instruction exceeds the Dataset V2 text processor "
                f"limit: words={len(words)}, max_instruction_words={max_words}"
            )
        return " ".join(words)

    def _get_dataset_v2_text_processor(self, text_type):
        if text_type != "wallx_task_instruction":
            return None
        if self._dataset_v2_text_processor is not None:
            return self._dataset_v2_text_processor
        try:
            from x2robot_dataset_v2.processors.text.wallx_task_text_processor import (
                WallxTaskInstructionTextProcessor,
            )
        except ImportError as exc:
            raise RuntimeError(
                "Dataset V2 inference requires x2robot_dataset_v2 to reproduce "
                "the checkpoint text template and embodiment mappings"
            ) from exc
        self._dataset_v2_text_processor = WallxTaskInstructionTextProcessor(
            **self.config.data_config.text_processor_params
        )
        return self._dataset_v2_text_processor

    # ---- model input (Dataset V2 padding/truncation semantics) ----

    def construct_model_input(
        self,
        observations,
        prefix_text,
        postfix_text,
        *,
        pad_prefix=False,
    ):
        dataset_names = [self.normalizers.dataset_key] * len(observations)
        self.logger.debug("[NormDebug] dataset_names=%s", dataset_names)
        is_dataset_v2 = self.config.cfg.data.dataset_type == "x2robot_v2"
        padding_side = (
            getattr(self.config.data_config, "padding_side", "right")
            if is_dataset_v2
            else "left"
        )
        state_bins = getattr(
            self.config.data_config,
            "state_bins",
            self.config.train_config.get("data", {}).get("state_bins", 256),
        )
        use_state_string = getattr(
            self.config.data_config,
            "use_state_string_representation",
            self.config.train_config.get("use_state_string_representation", False),
        )

        additional_inputs = collect_state_inputs(
            observations,
            self.normalizers.proprio,
            dataset_names,
        )

        with ScopeTimer("resize_images"):
            image_inputs = []
            image_sizes = []
            for observation in observations:
                resized = self._resize_images(observation)
                image_inputs.extend(resized)
                image_sizes.extend(
                    image.size
                    if isinstance(image, Image.Image)
                    else (image.shape[1], image.shape[0])
                    for image in resized
                )
        additional_inputs["image_size"] = image_sizes

        with ScopeTimer("preprocesser_call"):
            inputs = preprocesser_call(
                processor=self.processor,
                prefix_text=prefix_text,
                postfix_text=postfix_text,
                images=image_inputs,
                videos=None,
                padding=True,
                padding_side=padding_side,
                truncation=not is_dataset_v2,
                return_tensors="pt",
                max_length=None if is_dataset_v2 else 1000,
                pad_to_128_multiple=False,
                pad_prefix_to_same_length=pad_prefix,
                norm_state=(
                    additional_inputs.get("proprioception")
                    if use_state_string
                    else None
                ),
                agent_pos_mask=additional_inputs.get("agent_pos_mask"),
                state_augmentation_prob=0.0,
                state_drop_prob=0.0,
                state_augmentation_ratio=0.0,
                state_bins=state_bins,
                inference_mode=True,
            )

        max_seq_length = getattr(self.config.data_config, "max_seq_length", None)
        if is_dataset_v2 and max_seq_length is None:
            raise ValueError(
                "Dataset V2 inference requires max_seq_length from the "
                "checkpoint's dataset config (processors.epilogue.params); "
                "without it an over-long prompt would be silently accepted "
                "even though training never saw one"
            )
        if is_dataset_v2:
            sequence_lengths = inputs["attention_mask"].sum(dim=1)
            overlong = sequence_lengths > max_seq_length
            if bool(overlong.any().item()):
                rows = overlong.nonzero(as_tuple=True)[0].tolist()
                details = {row: int(sequence_lengths[row].item()) for row in rows}
                raise ValueError(
                    "Inference input exceeds the training max_seq_length without "
                    f"truncation: limit={max_seq_length}, rows={details}, "
                    f"images={len(image_inputs)}, "
                    f"action_horizon={self.config.action_horizon}"
                )

        action_token_id = self.processor.tokenizer.convert_tokens_to_ids(_ACTION)
        additional_inputs["moe_token_types"] = inputs["input_ids"] == action_token_id
        additional_inputs["dataset_names"] = dataset_names
        inputs.update(additional_inputs)
        return move_to_device(inputs, self.config.model_device)

    def _resize_images(self, observation):
        images = []
        for key in self.cam_names:
            if key not in observation.views:
                continue
            value = observation.views[key]
            image = Image.fromarray(value) if isinstance(value, np.ndarray) else value
            if not isinstance(image, Image.Image):
                raise TypeError(f"Unsupported image type: {type(value).__name__}")
            width, height = image.size
            target = self.config.data_config.resolution.get(key, -1)
            if target != -1:
                if width > height:
                    width, height = target, int(target * height / width)
                else:
                    width, height = int(target * width / height), target
            resized_height, resized_width = smart_resize(
                height,
                width,
                factor=self.config.data_config.image_factor,
                min_pixels=self.config.data_config.min_pixels,
                max_pixels=self.config.data_config.max_pixels,
            )
            # Dataset V2 validation performs one resize from the original image
            # using torchvision BICUBIC; PIL BICUBIC is equivalent and avoids a
            # two-stage interpolation. The image stays PIL: the Qwen3 vision
            # processor consumes PIL directly and the cv2 fast path has
            # different cubic coefficients.
            images.append(
                image.resize((resized_width, resized_height), Image.Resampling.BICUBIC)
            )
        return images


__all__ = [
    "Qwen3_5InputPreprocessor",
    "Qwen3_5NormalizerBundle",
    "Qwen3_5PreparedInput",
    "ensure_qwen3_processor",
]
