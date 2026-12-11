"""Data converter from wallx format to PI0 Observation format."""

import torch
import numpy as np


class Observation:
    """Simple Observation class for PI0 (no JAX dependency)."""

    def __init__(
        self,
        images,
        image_masks,
        state,
        tokenized_prompt=None,
        tokenized_prompt_mask=None,
        frame_index=None,
    ):
        self.images = images
        self.image_masks = image_masks
        self.state = state
        self.tokenized_prompt = tokenized_prompt
        self.tokenized_prompt_mask = tokenized_prompt_mask
        self.frame_index = frame_index

    def pretty_print(self, max_frame_index_values=64):
        """
        Print:
          - For all keys except 'frame_index': only shape (+ dtype)
          - For 'frame_index': actual values (truncated)
        """
        print("Observation:")
        for key, value in self.__dict__.items():
            print(f"  Key: '{key}'")
            if key == "frame_index":
                self._print_frame_index_values(
                    value, indent=4, max_values=max_frame_index_values
                )
            else:
                self._print_shape_only(value, indent=4)

    # -------------------------
    # shape-only printing
    # -------------------------
    def _print_shape_only(self, value, indent):
        prefix = " " * indent

        if value is None:
            print(f"{prefix}Value: None")
            return

        if isinstance(value, dict):
            for k, v in value.items():
                print(f"{prefix}Key: '{k}'")
                self._print_shape_only(v, indent + 2)
            return

        # torch tensor
        if torch is not None and torch.is_tensor(value):
            print(
                f"{prefix}Value: torch.Tensor shape={tuple(value.shape)} dtype={value.dtype}"
            )
            return

        # numpy array
        if isinstance(value, np.ndarray):
            print(
                f"{prefix}Value: numpy.ndarray shape={value.shape} dtype={value.dtype}"
            )
            return

        # jax array best-effort (no dependency)
        if value.__class__.__module__.startswith("jax"):
            shape = getattr(value, "shape", None)
            dtype = getattr(value, "dtype", None)
            print(f"{prefix}Value: jax.Array global_shape={shape} dtype={dtype}")
            return

        # list/tuple: try infer shape-like
        if isinstance(value, (list, tuple)):
            print(f"{prefix}Value: {type(value).__name__} len={len(value)}")
            return

        print(f"{prefix}Value: {type(value)}")

    # -------------------------
    # frame_index values printing
    # -------------------------
    def _print_frame_index_values(self, value, indent, max_values=64):
        prefix = " " * indent

        if value is None:
            print(f"{prefix}Value: None")
            return

        # torch tensor
        if torch is not None and torch.is_tensor(value):
            flat = value.detach().cpu().reshape(-1)
            n = int(flat.numel())
            show_n = min(n, max_values)
            vals = flat[:show_n].tolist()
            suffix = "" if n <= max_values else f" ... (+{n - max_values} more)"
            print(
                f"{prefix}Value: torch.Tensor shape={tuple(value.shape)} dtype={value.dtype}"
            )
            print(f"{prefix}  values={vals}{suffix}")
            return

        # numpy array
        if isinstance(value, np.ndarray):
            flat = value.reshape(-1)
            n = int(flat.size)
            show_n = min(n, max_values)
            vals = flat[:show_n].tolist()
            suffix = "" if n <= max_values else f" ... (+{n - max_values} more)"
            print(
                f"{prefix}Value: numpy.ndarray shape={value.shape} dtype={value.dtype}"
            )
            print(f"{prefix}  values={vals}{suffix}")
            return

        # list/tuple
        if isinstance(value, (list, tuple)):
            n = len(value)
            show_n = min(n, max_values)
            vals = list(value[:show_n])
            suffix = "" if n <= max_values else f" ... (+{n - max_values} more)"
            print(f"{prefix}Value: {type(value).__name__} len={n}")
            print(f"{prefix}  values={vals}{suffix}")
            return

        # scalar / other
        print(f"{prefix}Value: {type(value)}")
        print(f"{prefix}  value={value}")


def convert_wallx_to_observation(
    batch: dict,
    processor,
    config,
    device=None,
    mode="train",
    paligemma_tokenizer=None,
) -> Observation:
    """Convert wallx batch format to PI0 Observation format.

    Args:
        batch: Wallx batch dict. Can be either:
            - Preprocessed format with keys: 'pixel_values', 'proprioception', 'input_ids', etc.
            - Raw format with 'obs' dict containing:
                - 'face_view': [B, C, H, W] or [B, H, W, C]
                - 'left_wrist_view': [B, C, H, W] or [B, H, W, C]
                - 'right_wrist_view': [B, C, H, W] or [B, H, W, C]
                - 'agent_pos': [B, state_dim]
                - 'instruction': List[str] or tensor
            - 'action': [B, action_horizon, action_dim] (optional, for training)
        processor: PaliGemma processor for tokenization
        config: PI0Config instance
        device: Device to move tensors to

    Returns:
        Observation object compatible with PI0 model
    """
    # Check if batch is in preprocessed format or raw format
    if "obs" in batch:
        # Raw format
        obs = batch["obs"]
    else:
        # Preprocessed format - need to extract from pixel_values and other keys
        # For now, we'll create a dummy obs dict and handle it differently
        obs = {}

        # Extract images from pixel_values if available
        # Note: pixel_values might be concatenated, we need to split them
        if "pixel_values" in batch:
            # pixel_values might be [B, num_images, C, H, W] or [B, C, H, W]
            # We need to know which images correspond to which views
            # For now, assume pixel_values contains all images concatenated
            pixel_values = batch["pixel_values"]
            if pixel_values.shape[0] != config.batch_size:
                pixel_values = pixel_values.reshape(
                    config.batch_size, -1, *pixel_values.shape[1:]
                )
            if device is not None:
                pixel_values = pixel_values.to(device)

            # Try to extract individual views if image_grid_thw is available
            # Otherwise, we'll need to split pixel_values based on config
            # For simplicity, assume 3 images per sample (face, left_wrist, right_wrist)
            if pixel_values.ndim == 5:  # [B, num_images, C, H, W]
                num_images = pixel_values.shape[1]
                if num_images >= 3:
                    obs["face_view"] = pixel_values[:, 0]  # First image
                    obs["left_wrist_view"] = pixel_values[:, 1]  # Second image
                    obs["right_wrist_view"] = pixel_values[:, 2]  # Third image
                elif num_images == 2:
                    obs["face_view"] = pixel_values[:, 0]
                    obs["right_wrist_view"] = pixel_values[:, 1]
                elif num_images == 1:
                    # Only one image, use it for all views (or just face_view)
                    obs["face_view"] = pixel_values[:, 0]
                    obs["left_wrist_view"] = pixel_values[:, 0]  # Duplicate
                    obs["right_wrist_view"] = pixel_values[:, 0]  # Duplicate
            elif pixel_values.ndim == 4:  # [B, C, H, W] - single image
                obs["face_view"] = pixel_values
                obs["left_wrist_view"] = pixel_values  # Duplicate
                obs["right_wrist_view"] = pixel_values  # Duplicate

        # Extract state from proprioception
        if "proprioception" in batch:
            obs["agent_pos"] = batch["proprioception"]
        elif "agent_pos" in batch:
            obs["agent_pos"] = batch["agent_pos"]

        # Extract instruction from input_ids or instruction key
        if "instruction" in batch:
            obs["instruction"] = batch["instruction"]
        elif "input_ids" in batch:
            # input_ids are already tokenized, we'll handle this later
            obs["input_ids"] = batch["input_ids"]
            if "attention_mask" in batch:
                obs["instruction_mask"] = batch["attention_mask"]

    # Now process obs dict

    # 1. Image format conversion
    key_mapping = {
        "face_view": "base_0_rgb",
        "left_wrist_view": "left_wrist_0_rgb",
        "right_wrist_view": "right_wrist_0_rgb",
    }

    images = {}
    image_masks = {}

    def process_image(img):
        """Process image: format conversion, normalization, and range conversion."""
        if device is not None:
            img = img.to(device)
        if img.ndim == 5:  # [B, 1, H, W, C] or [B, 1, C, H, W]
            img = img.squeeze(1)
        if img.ndim == 4 and img.shape[-1] == 3:
            img = img.permute(0, 3, 1, 2)  # [B, H, W, C] -> [B, C, H, W]
        if img.max() > 1.0:
            img = img / 255.0
        return img * 2.0 - 1.0  # Convert to [-1, 1] range (SigLIP expects this)

    # Process all required keys, pad missing ones with zeros
    processed_base_image = None

    # ------------------开源openpi适配--------------------
    # 加上缺失的图像left_wrist_0_rgb和对应的mask为0
    for wallx_key, openpi_key in key_mapping.items():
        if wallx_key in obs:

            if mode != "train":
                img = process_image(obs[wallx_key])
                images[openpi_key] = img
            else:
                images[openpi_key] = obs[wallx_key]

            image_masks[openpi_key] = torch.ones(
                images[openpi_key].shape[0],
                dtype=torch.bool,
                device=images[openpi_key].device,
            )

            # Store processed base_image for padding missing images
            if openpi_key == "base_0_rgb":
                processed_base_image = images[openpi_key]
        else:
            # Key doesn't exist, pad with zeros using processed base_image as reference
            if processed_base_image is None:
                if "face_view" not in obs:
                    raise ValueError(
                        f"Cannot pad missing image {wallx_key}: no base_image available"
                    )

            images[openpi_key] = torch.zeros_like(processed_base_image)
            if mode != "train":
                images[openpi_key] = process_image(images[openpi_key])

            image_masks[openpi_key] = torch.zeros(
                images[openpi_key].shape[0],
                dtype=torch.bool,
                device=images[openpi_key].device,
            )

    # 2. State conversion
    if "agent_pos" in obs:
        state = obs["agent_pos"]  # [B, state_dim] or [B, 1, state_dim]
    elif "proprioception" in batch:
        state = batch["proprioception"]
    elif "agent_pos" in batch:
        state = batch["agent_pos"]
    else:
        # Create dummy state if not available
        batch_size = images[list(images.keys())[0]].shape[0] if images else 1
        state = torch.zeros(
            batch_size,
            config.max_state_dim,
            device=device if device else torch.device("cpu"),
        )

    if state.ndim == 3:
        state = state.squeeze(1)
    if device is not None:
        state = state.to(device)

    # Pad state to max_state_dim if needed
    if state.shape[-1] < config.max_state_dim:
        pad_size = config.max_state_dim - state.shape[-1]
        state = torch.cat(
            [state, torch.zeros(state.shape[0], pad_size, device=state.device)], dim=-1
        )
    elif state.shape[-1] > config.max_state_dim:
        state = state[:, : config.max_state_dim]

    # 3. Language tokenization
    # Check if instruction is already tokenized (from preprocessed batch)
    if "input_ids" in obs:
        # Already tokenized
        lang_tokens = obs["input_ids"]
        if "instruction_mask" in obs:
            lang_masks = obs["instruction_mask"].bool()
        elif "attention_mask" in batch:
            lang_masks = batch["attention_mask"].bool()
        else:
            lang_masks = torch.ones_like(lang_tokens, dtype=torch.bool)

        # Pad or truncate to max_token_len
        if lang_tokens.shape[-1] < config.max_token_len:
            pad_size = config.max_token_len - lang_tokens.shape[-1]
            lang_tokens = torch.cat(
                [
                    lang_tokens,
                    torch.zeros(
                        lang_tokens.shape[0],
                        pad_size,
                        dtype=lang_tokens.dtype,
                        device=lang_tokens.device,
                    ),
                ],
                dim=-1,
            )
            lang_masks = torch.cat(
                [
                    lang_masks,
                    torch.zeros(
                        lang_masks.shape[0],
                        pad_size,
                        dtype=lang_masks.dtype,
                        device=lang_masks.device,
                    ),
                ],
                dim=-1,
            )
        elif lang_tokens.shape[-1] > config.max_token_len:
            lang_tokens = lang_tokens[:, : config.max_token_len]
            lang_masks = lang_masks[:, : config.max_token_len]
    else:
        instructions = obs.get("instruction", None)
        if instructions is not None:
            if isinstance(instructions, list):
                if paligemma_tokenizer is not None:
                    # Use PaligemmaTokenizer (aligned with training tokenization).
                    # Routed through the active data backend so this file does not import
                    # the closed-source ``x2robot_dataset.utils.preprocessing`` directly.
                    from wall_x.data import data_backend

                    tokenize_batch = data_backend().tokenize_batch_pi0

                    # Extract PI05 states for tokenizer (discretized state in prompt)
                    pi05_states = None
                    if (
                        getattr(config, "use_state_string_representation", False)
                        and state is not None
                    ):
                        state_np = (
                            state.cpu().numpy() if torch.is_tensor(state) else state
                        )
                        actual_dim = (
                            sum(config.agent_pos_config.values())
                            if config.agent_pos_config
                            else state_np.shape[-1]
                        )
                        pi05_states = [
                            state_np[i, :actual_dim] for i in range(len(instructions))
                        ]

                    tokens_np, masks_np = tokenize_batch(
                        instructions, tokenizer=paligemma_tokenizer, states=pi05_states
                    )
                    lang_tokens = torch.from_numpy(tokens_np.astype(np.int64))
                    lang_masks = torch.from_numpy(masks_np.astype(np.bool_))
                else:
                    # Fallback: original HF tokenizer (PI0 default)
                    # Ensure each instruction ends with newline (PaliGemma requirement)
                    instructions = [
                        inst if inst.endswith("\n") else f"{inst}\n"
                        for inst in instructions
                    ]

                    # ------------------开源openpi适配--------------------
                    # 确保每个instruction以bos token开头
                    tok = processor.tokenizer
                    if hasattr(tok, "add_bos_token"):
                        tok.add_bos_token = True
                    # ------------------开源openpi适配--------------------

                    tokenized = tok(
                        instructions,
                        padding="max_length",
                        padding_side="left",
                        max_length=config.max_token_len,
                        return_tensors="pt",
                        add_special_tokens=True,
                    )
                    lang_tokens = tokenized["input_ids"]
                    lang_masks = tokenized["attention_mask"].bool()
            else:
                # Already tokenized
                lang_tokens = instructions
                if "instruction_mask" in obs:
                    lang_masks = obs["instruction_mask"].bool()
                else:
                    lang_masks = torch.ones_like(lang_tokens, dtype=torch.bool)

            if device is not None:
                lang_tokens = lang_tokens.to(device)
                lang_masks = lang_masks.to(device)
        else:
            # Create empty tokens
            batch_size = state.shape[0]
            lang_tokens = torch.zeros(
                (batch_size, config.max_token_len),
                dtype=torch.long,
                device=state.device,
            )
            lang_masks = torch.zeros(
                (batch_size, config.max_token_len),
                dtype=torch.bool,
                device=state.device,
            )

    return Observation(
        images=images,
        image_masks=image_masks,
        state=state,
        tokenized_prompt=lang_tokens,
        tokenized_prompt_mask=lang_masks,
        frame_index=batch.get("frame_index", None),
    )
