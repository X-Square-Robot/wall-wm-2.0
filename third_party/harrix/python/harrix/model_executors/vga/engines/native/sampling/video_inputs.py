"""Prepare VGA open-loop video inputs."""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class VideoInputs:
    latents: torch.Tensor
    context: torch.Tensor
    num_views: int
    view_ids: torch.Tensor
    first_frame_latents: torch.Tensor | None = None

    @property
    def has_first_frame(self):
        return self.first_frame_latents is not None


def generate_noise(
    shape,
    *,
    seed,
    rand_device,
    device,
    dtype,
):
    generator = None
    if seed is not None:
        generator = torch.Generator(rand_device).manual_seed(seed)
    return torch.randn(
        shape,
        generator=generator,
        device=rand_device,
        dtype=torch.float32,
    ).to(device=device, dtype=dtype)


def _validate_shape(pipe, height, width, num_frames):
    values = {"height": height, "width": width, "num_frames": num_frames}
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 1
        for value in values.values()
    ):
        raise ValueError(f"VGA shape values must be positive integers: {values}")
    if height % pipe.height_division_factor:
        raise ValueError(
            f"height must be divisible by {pipe.height_division_factor}, got {height}"
        )
    if width % pipe.width_division_factor:
        raise ValueError(
            f"width must be divisible by {pipe.width_division_factor}, got {width}"
        )
    if num_frames % pipe.time_division_factor != pipe.time_division_remainder:
        raise ValueError(
            "num_frames must satisfy "
            f"num_frames % {pipe.time_division_factor} == "
            f"{pipe.time_division_remainder}, got {num_frames}"
        )
    return height, width, num_frames


def _prompt_context(pipe, prompt, num_views, use_cuda_graph):
    context = pipe.prompter.encode_prompt(
        prompt,
        device=pipe.device,
        use_cuda_graph=use_cuda_graph,
    )
    return context.repeat_interleave(num_views, dim=0)


def _normalize_tensor_frame(frame, pipe):
    if frame.dtype == torch.uint8:
        frame = frame.to(dtype=pipe.torch_dtype)
        scale = 2.0 / 255.0
    elif frame.is_floating_point():
        if not torch.isfinite(frame).all():
            raise ValueError("VGA floating input frame contains NaN or Inf")
        minimum = float(frame.min())
        maximum = float(frame.max())
        if minimum < 0 or maximum > 1:
            raise ValueError(
                f"VGA floating input frame must be in [0,1], got [{minimum}, {maximum}]"
            )
        frame = frame.to(dtype=torch.float32)
        scale = 2.0
    else:
        raise TypeError(
            f"VGA input frame must be uint8 or floating RGB, got {frame.dtype}"
        )
    frame = frame * scale - 1.0
    if frame.ndim == 3:
        frame = frame.permute(2, 0, 1).unsqueeze(0)
    else:
        frame = frame.permute(0, 3, 1, 2)
    return frame.to(dtype=pipe.torch_dtype)


def _tensor_frames(frames, pipe):
    if all(frame.device.type == "cpu" for frame in frames):
        batch = torch.stack(frames).to(device=pipe.device)
        return torch.stack([_normalize_tensor_frame(frame, pipe) for frame in batch])
    return torch.stack(
        [
            _normalize_tensor_frame(frame.to(device=pipe.device), pipe)
            for frame in frames
        ]
    )


def _pil_frames(frames, pipe, height, width):
    batch = torch.stack(
        [
            torch.from_numpy(np.array(frame.resize((width, height)), dtype=np.float32))
            for frame in frames
        ]
    ).to(device=pipe.device, dtype=pipe.torch_dtype)
    return [
        (frame * (2.0 / 255.0) - 1.0).permute(2, 0, 1).unsqueeze(0) for frame in batch
    ]


def _fuse_first_frame(
    pipe,
    latents,
    input_image,
    height,
    width,
    tiled,
    use_cuda_graph,
):
    tile_size, tile_stride = (30, 52), (15, 26)

    if isinstance(input_image[0], torch.Tensor):
        frames = [image[:, -1] if image.ndim == 5 else image for image in input_image]
        vae_input = _tensor_frames(frames, pipe)
        num_views, batch_size = vae_input.shape[:2]
        vae_input = vae_input.reshape(-1, *vae_input.shape[2:]).unsqueeze(2)
        first = pipe.vae.encode(
            vae_input,
            device=pipe.device,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
            use_cuda_graph=use_cuda_graph,
        ).to(device=pipe.device, dtype=pipe.torch_dtype)
        first = first.reshape(num_views, batch_size, *first.shape[1:])
        first = first.transpose(0, 1).reshape(-1, *first.shape[2:])
    else:
        encoded = []
        for frame in _pil_frames(input_image, pipe, height, width):
            frame = frame.transpose(0, 1)
            latent = pipe.vae.encode(
                [frame],
                device=pipe.device,
                tiled=tiled,
                tile_size=tile_size,
                tile_stride=tile_stride,
                use_cuda_graph=use_cuda_graph,
            )
            encoded.append(latent)
        first = torch.cat(encoded)

    expected_shape = latents[:, :, :1].shape
    if first.shape != expected_shape:
        raise ValueError(
            f"first-frame latents must have shape {tuple(expected_shape)}, "
            f"got {tuple(first.shape)}"
        )
    latents[:, :, :1] = first
    return first


def _prepare_conditioning(
    pipe,
    *,
    prompt,
    num_views,
    latents,
    input_image,
    height,
    width,
    tiled,
    streams,
    use_cuda_graph,
):
    if streams is None or input_image is None:
        context = _prompt_context(pipe, prompt, num_views, use_cuda_graph)
        first_frame = (
            None
            if input_image is None
            else _fuse_first_frame(
                pipe,
                latents,
                input_image,
                height,
                width,
                tiled,
                use_cuda_graph,
            )
        )
        return context, first_frame

    text_stream, vae_stream = streams
    current_stream = torch.cuda.current_stream(pipe.device)
    text_stream.wait_stream(current_stream)
    vae_stream.wait_stream(current_stream)

    with torch.cuda.stream(text_stream):
        context = _prompt_context(pipe, prompt, num_views, use_cuda_graph)
    with torch.cuda.stream(vae_stream):
        latents.record_stream(vae_stream)
        first_frame = _fuse_first_frame(
            pipe,
            latents,
            input_image,
            height,
            width,
            tiled,
            use_cuda_graph,
        )

    current_stream.wait_stream(text_stream)
    current_stream.wait_stream(vae_stream)
    context.record_stream(current_stream)
    if first_frame.device.type == "cuda":
        first_frame.record_stream(current_stream)
    return context, first_frame


def prepare_video_inputs(
    pipe,
    *,
    prompt,
    input_image,
    num_frames,
    height,
    width,
    num_views,
    batch_size,
    seed,
    rand_device,
    tiled,
    view_ids,
    conditioning_streams=None,
    randomize_latents=True,
    use_cuda_graph=False,
):
    if view_ids is None:
        raise ValueError("view_ids is required")
    view_ids = torch.as_tensor(view_ids, dtype=torch.long)
    if view_ids.ndim == 1:
        view_ids = view_ids.unsqueeze(0)
    expected_view_shape = (batch_size, num_views)
    if tuple(view_ids.shape) != expected_view_shape:
        raise ValueError(
            f"view_ids must have shape {expected_view_shape}, got {tuple(view_ids.shape)}"
        )
    if input_image is not None:
        if len(input_image) != num_views:
            raise ValueError(
                f"expected {num_views} input views, got {len(input_image)}"
            )
        if not pipe.dit.fuse_vae_embedding_in_latents:
            raise NotImplementedError(
                "only fused first-frame image conditioning is supported"
            )

    height, width, num_frames = _validate_shape(pipe, height, width, num_frames)
    latent_frames = (num_frames - 1) // 4 + 1
    latent_shape = (
        batch_size * num_views,
        pipe.vae.model.z_dim,
        latent_frames,
        height // pipe.vae.upsampling_factor,
        width // pipe.vae.upsampling_factor,
    )
    if randomize_latents:
        latents = generate_noise(
            latent_shape,
            seed=seed,
            rand_device=rand_device,
            device=pipe.device,
            dtype=pipe.torch_dtype,
        )
    else:
        latents = torch.empty(
            latent_shape,
            device=pipe.device,
            dtype=pipe.torch_dtype,
        )
    context, first_frame = _prepare_conditioning(
        pipe,
        prompt=prompt,
        num_views=num_views,
        latents=latents,
        input_image=input_image,
        height=height,
        width=width,
        tiled=tiled,
        streams=conditioning_streams,
        use_cuda_graph=use_cuda_graph,
    )
    if context.shape[0] != batch_size * num_views:
        raise ValueError(
            "prompt batch does not match video batch: "
            f"{context.shape[0]} != {batch_size * num_views}"
        )
    return VideoInputs(
        latents=latents,
        context=context,
        num_views=num_views,
        view_ids=view_ids,
        first_frame_latents=first_frame,
    )
