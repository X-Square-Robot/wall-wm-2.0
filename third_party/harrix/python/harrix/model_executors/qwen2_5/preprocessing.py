"""Qwen2.5 checkpoint preprocessing assets.

This module owns startup-time normalizer resolution. Request preprocessing
remains in the Qwen family executor for now and can migrate here without
coupling the serving Policy to checkpoint or tensor details.
"""

from __future__ import annotations

from typing import Any

import dataclasses
import json
import os

import numpy as np
import torch
from PIL import Image
from qwen_vl_utils.vision_process import smart_resize

from harrix.common.robot import RobotExecutorRequest
from harrix.model_executors.qwen_vlact.inputs import collect_state_inputs, move_to_device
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


@dataclasses.dataclass(frozen=True)
class Qwen2_5NormalizerBundle(NormalizerBundle):
    """Family nominal type over the shared lineage bundle."""


@dataclasses.dataclass(frozen=True)
class Qwen2_5PreparedInput:
    """Family-prepared Qwen input before engine-specific RTC packing."""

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


class Qwen2_5InputPreprocessor(InputPreprocessor):
    """Qwen typed requests → one family-prepared model input batch."""

    def __init__(
        self,
        config,
        *,
        processor,
        normalizers,
        logger,
    ):
        self.config = config
        self.processor = processor
        self.normalizers = normalizers
        self.logger = logger
        self.cam_names = tuple(config.cam_names)

    def prepare_batch(self, requests):
        if not requests:
            raise ValueError("Qwen2.5 prepare_batch requires at least one request")
        if not all(isinstance(request, RobotExecutorRequest) for request in requests):
            raise TypeError("Qwen2.5 preprocessor requires RobotExecutorRequest")
        prompts = [self._action_prompt(request.instruction) for request in requests]
        model_input = self.construct_model_input(
            [request.observation for request in requests],
            [prompt[0] for prompt in prompts],
            [prompt[1] for prompt in prompts],
        )
        return Qwen2_5PreparedInput(
            requests=list(requests),
            model_input=model_input,
            # Validated once here rather than once per track. What to do with
            # the result still differs by track and stays in the engine.
            rtc_batch=validate_rtc_batch(
                [request.rtc for request in requests],
                require_uniform_delay=True,
            ),
        )

    def _action_prompt(self, instruction):
        role_start = "<|im_start|>"
        role_end = "<|im_end|>"
        if (
            self.config.train_config["data"].get(
                "use_embodied_system_prompt_ratio",
                0,
            )
            > 0
        ):
            robot_id = getattr(self.config, "robot_id", 0)
            if self.normalizers.prompt_key not in registry_list(
                "text_template_robot_type_lookup_datasets"
            ):
                robot_id = 0
            prologue = get_prologue_with_embodied_information(
                dataset_name=self.normalizers.prompt_key,
                cam_mapping={name: name for name in self.cam_names},
                robot_id=robot_id,
                uid="",
                config=self.config.data_config,
            )
        else:
            prologue = f"{role_start}system\nYou are a helpful assistant.{role_end}\n"
        user_request = f"{role_start}user\nObservation:"
        for cam_name in self.cam_names:
            user_request += (
                f" {CAM_NAME_MAPPING[cam_name]}: "
                "<|vision_start|><|image_pad|><|vision_end|>"
            )
        user_message = (
            f"{user_request}\nInstruction: {instruction}\n"
            "Predict the next action in robot action.\n"
            f"Proprioception: <|propri|>\n{role_end}\n"
        )
        prefix = prologue + user_message + f"{role_start}assistant\n"
        postfix = "<|action|>" * self.config.action_horizon
        return prefix, postfix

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
                    (image.shape[1], image.shape[0]) for image in resized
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
                truncation=True,
                return_tensors="pt",
                max_length=1000,
                pad_to_128_multiple=False,
                pad_prefix_to_same_length=pad_prefix,
                norm_state=(
                    additional_inputs.get("proprioception")
                    if self.config.train_config.get(
                        "use_state_string_representation",
                        False,
                    )
                    else None
                ),
                agent_pos_mask=additional_inputs.get("agent_pos_mask"),
                state_augmentation_prob=0.0,
                state_drop_prob=0.0,
                state_augmentation_ratio=0.0,
                state_bins=self.config.train_config["data"].get(
                    "state_bins",
                    256,
                ),
                inference_mode=True,
            )

        action_token_id = self.processor.tokenizer.convert_tokens_to_ids("<|action|>")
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
                image = image.resize((width, height))
            resized_height, resized_width = smart_resize(
                height,
                width,
                factor=self.config.data_config.image_factor,
                min_pixels=self.config.data_config.min_pixels,
                max_pixels=self.config.data_config.max_pixels,
            )
            image = image.resize((resized_width, resized_height))
            images.append(
                torch.from_numpy(np.asarray(image)).to(self.config.model_device)
            )
        return images


__all__ = [
    "Qwen2_5InputPreprocessor",
    "Qwen2_5NormalizerBundle",
    "Qwen2_5PreparedInput",
]
