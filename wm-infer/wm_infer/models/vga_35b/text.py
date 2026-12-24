# Adapted from DiffSynth-Studio for standalone inference. See THIRD_PARTY_NOTICES.md.
"""Qwen3-VL text encoder of MiniMax-H3: keyframe image and instruction -> hidden states."""
from contextlib import contextmanager

import numpy as np
import torch
from torch import nn

TEXT_LAYERS = 50


@contextmanager
def cudnn_attention():
    """Make deterministic mode warn-only inside Qwen so that its SDPA may use the cuDNN backend."""
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        yield
    finally:
        if deterministic:
            torch.use_deterministic_algorithms(True, warn_only=warn_only)


class H3TextEncoder(nn.Module):
    def __init__(self, config, processor):
        from transformers import Qwen3VLModel

        super().__init__()
        config.text_config.num_hidden_layers = TEXT_LAYERS
        self.model = Qwen3VLModel(config)
        self.model.language_model.norm = nn.Identity()
        self.processor = processor
        self.image_token_id = config.image_token_id

    def presentation(self, image: torch.Tensor, text: str):
        """-> (input ids, tags, pixel values, image grid); tag 0 marks the vision block, 1 text."""
        from PIL import Image

        vision = self.processor.image_processor(images=[Image.fromarray(np.ascontiguousarray(image.cpu().numpy()))],
                                                return_tensors="pt")
        grid = vision["image_grid_thw"]
        count = int(grid[0].prod()) // int(self.processor.image_processor.merge_size) ** 2
        tokenizer = self.processor.tokenizer
        head = tokenizer("<Picture 1>: ", add_special_tokens=False)["input_ids"]
        block = tokenizer.convert_tokens_to_ids(["<|vision_start|>"] + ["<|image_pad|>"] * count + ["<|vision_end|>"])
        tail = tokenizer(text, add_special_tokens=False)["input_ids"]
        ids = torch.tensor(head + block + tail, dtype=torch.long)
        tags = torch.tensor([1] * len(head) + [0] * len(block) + [1] * len(tail), dtype=torch.long)
        return ids, tags, vision["pixel_values"], grid

    @torch.no_grad()
    def encode(self, image: torch.Tensor, text: str) -> tuple[torch.Tensor, torch.Tensor]:
        """uint8 [H, W, 3] keyframe and instruction -> (hidden [Lt, 5120], tags [Lt])."""
        ids, tags, pixels, grid = self.presentation(image, text)
        weight = self.model.language_model.embed_tokens.weight
        ids = ids[None].to(weight.device)
        mm_types = (ids == self.image_token_id).to(torch.int32)
        with cudnn_attention():
            hidden = self.model(input_ids=ids, attention_mask=torch.ones_like(ids),
                                pixel_values=pixels.to(weight.device, weight.dtype),
                                image_grid_thw=grid.to(weight.device, torch.long), mm_token_type_ids=mm_types,
                                output_hidden_states=False, use_cache=False, return_dict=True).last_hidden_state[0]
        return hidden.to(weight.dtype), tags.to(weight.device)
