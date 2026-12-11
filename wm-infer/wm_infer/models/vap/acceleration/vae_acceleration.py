"""Wan VAE serving: exact cat/pad writes, optional Graph, and window-local streaming.

RGB is uint8 [3,T,H,W,3]; encoded output is BF16 [1,3,48,F,H/16,W/16].
Streaming consumes exactly 1 + 4 + 4 + 4 + 4 frames from one named window.
It never carries temporal features across windows or runs concurrently.
"""
from collections import OrderedDict
from dataclasses import dataclass
from functools import partial
import hashlib
from threading import Lock, get_ident

import torch
import triton
import triton.language as tl
from torch.nn import functional as F

from wm_infer.runtime.graphs import GraphCache

from .tensor_graph import weight_signature


@triton.jit
def _cat_pad(X, CACHED, OUT, N: tl.constexpr, CT: tl.constexpr,
             XS0: tl.constexpr, XS1: tl.constexpr, XS2: tl.constexpr, XS3: tl.constexpr, XS4: tl.constexpr,
             CS0: tl.constexpr, CS1: tl.constexpr, CS2: tl.constexpr, CS3: tl.constexpr, CS4: tl.constexpr,
             O0: tl.constexpr, O1: tl.constexpr, O2: tl.constexpr, O3: tl.constexpr, O4: tl.constexpr,
             OS0: tl.constexpr, OS1: tl.constexpr, OS2: tl.constexpr, OS3: tl.constexpr, OS4: tl.constexpr,
             T: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
             PT: tl.constexpr, PH: tl.constexpr, PW: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    n, c = i // OS0 % O0, i // OS1 % O1
    t, h, w = i // OS2 % O2 - PT, i // OS3 % O3 - PH, i // OS4 % O4 - PW
    valid = (i < N) & (h >= 0) & (h < H) & (w >= 0) & (w < W) & (t >= 0) & (t < T + CT)
    x = tl.load(X + n*XS0+c*XS1+(t-CT)*XS2+h*XS3+w*XS4, valid & (t >= CT), other=0)
    cached = tl.load(CACHED + n*CS0+c*CS1+t*CS2+h*CS3+w*CS4, valid & (t < CT), other=0)
    tl.store(OUT+i, tl.where(t < CT, cached, x), i < N)


class ConvWeightLayout:
    """Convert values once; restore current weights, never a stale weight copy.

    Keep Parameter identity and original strides across disable/load_state_dict.
    Layout changes precede Graph capture and invalidate its pointer signature.
    """
    def __init__(self, vae):
        self.entries = [(m, tuple(m.weight.shape), tuple(m.weight.stride()))
                        for m in vae.modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.Conv3d))]
        self.apply()

    @torch.no_grad()
    def apply(self):
        for module, shape, _ in self.entries:
            weight = module.weight
            if tuple(weight.shape) != shape:
                raise ValueError('VAE convolution shape changed while acceleration was enabled')
            fmt = torch.channels_last if weight.ndim == 4 else torch.channels_last_3d
            if not weight.is_contiguous(memory_format=fmt):
                weight.data = weight.detach().contiguous(memory_format=fmt)

    @torch.no_grad()
    def disable(self):
        for module, shape, stride in self.entries:
            weight = module.weight
            if tuple(weight.shape) != shape:
                raise ValueError('Cannot restore a different VAE convolution shape')
            if tuple(weight.stride()) != stride:
                weight.data = torch.empty_strided(shape, stride, device=weight.device,
                                                  dtype=weight.dtype).copy_(weight.detach())
        self.entries.clear()


class ConvInputFusion:
    """Learn only eager output strides, never cache observations or activations."""
    def __init__(self, vae):
        from wm_infer.models.vap.vae import CausalConv3d
        self.refs, self.layouts = [], OrderedDict()
        modules = list(vae.model.encoder.modules()) + [vae.model.conv1]
        for module in modules:
            if type(module) is CausalConv3d:
                self.refs.append((module, module.forward, 'forward' in module.__dict__))
                module.forward = partial(self.forward, module)

    def forward(self, module, x, cache_x=None):
        if torch.is_grad_enabled() or module.training or not x.is_cuda or x.dtype != torch.bfloat16:
            raise ValueError('VAE input fusion requires CUDA BF16 eval/no_grad')
        padding = list(module._padding)
        cache = cache_x if cache_x is not None and padding[4] > 0 else None
        if cache is not None:
            cache = cache.to(x.device)
            padding[4] -= cache.shape[2]
        key = (tuple(x.shape), tuple(x.stride()), None if cache is None else (tuple(cache.shape), tuple(cache.stride())),
               tuple(padding), x.dtype, x.device)
        if key not in self.layouts:
            value = F.pad(x if cache is None else torch.cat((cache, x), dim=2), padding)
            if len(self.layouts) >= 256:
                self.layouts.popitem(last=False)
            self.layouts[key] = (tuple(value.shape), tuple(value.stride()))
        else:
            shape, strides = self.layouts[key]
            value = torch.empty_strided(shape, strides, device=x.device, dtype=x.dtype)
            source = x if cache is None else cache
            _cat_pad[(triton.cdiv(value.numel(), 256),)](
                x, source, value, value.numel(), 0 if cache is None else cache.shape[2],
                *x.stride(), *source.stride(), *shape, *strides, *x.shape[2:],
                padding[4], padding[2], padding[0], 256)
        return torch.nn.Conv3d.forward(module, value)

    def disable(self):
        for module, reference, own in self.refs:
            if own: module.forward = reference
            else: del module.forward
        self.refs.clear()
        self.layouts.clear()


@dataclass
class EncodedVideo:
    owner: object
    window_id: object
    frames: int
    latents: torch.Tensor
    version: int
    signature: tuple
    consumed: bool = False


def rgb_digest(rgb):
    pixels=torch.as_tensor(rgb)
    if pixels.device.type != 'cpu' or pixels.dtype != torch.uint8 or not pixels.is_contiguous():
        return None
    return (tuple(pixels.shape),hashlib.sha256(memoryview(pixels.numpy())).digest())


class VideoWindow:
    def __init__(self, owner, window_id, frames, publish):
        if window_id is None or frames not in (1, 17):
            raise ValueError('A named VAE window must contain 1 or 17 frames')
        self.owner, self.window_id, self.expected = owner, window_id, frames
        self.count, self.outputs, self.closed = 0, [], False
        self.publish,self.rgb=publish,[]
        owner.vae.model.clear_cache()
        self.cache = [None] * owner.vae.model._enc_conv_num
        self.signature = weight_signature(owner.vae)

    @torch.no_grad()
    def append(self, rgb, *, start_frame):
        with self.owner.guard():
            if self.closed or start_frame != self.count or weight_signature(self.owner.vae) != self.signature:
                raise ValueError('Stale, closed, mutated or out-of-order VAE window')
            pixels = torch.as_tensor(rgb)
            length = 1 if self.count == 0 else 4
            r = self.owner.runtime
            if (pixels.dtype != torch.uint8 or tuple(pixels.shape) !=
                    (3, length, int(r.cfg.model.height), int(r.cfg.model.width), 3)
                    or self.count + length > self.expected):
                raise ValueError('Streaming RGB must supply the first frame, then exactly four frames')
            flat = r._uint8_preprocessor(pixels.contiguous(), device=r.device, dtype=r.dtype)
            if flat is None:
                raise ValueError('Streaming requires the exact uint8 preprocessor')
            from wm_infer.models.vap.vae import patchify
            output = self.owner.vae.model.encoder(patchify(flat, patch_size=2), feat_cache=self.cache, feat_idx=[0])
            self.outputs.append(output)
            if self.publish:self.rgb.append(pixels.clone())
            self.count += length

    @torch.no_grad()
    def finish(self):
        with self.owner.guard():
            if self.closed or self.count != self.expected or weight_signature(self.owner.vae) != self.signature:
                raise ValueError('Incomplete or stale VAE window')
            model = self.owner.vae.model
            x = self.outputs[0]
            for value in self.outputs[1:]:
                x = torch.cat((x, value), dim=2)
            mu = model.conv1(x).chunk(2, dim=1)[0]
            scale = [s.to(device=mu.device, dtype=mu.dtype) for s in self.owner.vae.scale]
            latent = ((mu-scale[0].view(1,model.z_dim,1,1,1))*scale[1].view(1,model.z_dim,1,1,1)).unsqueeze(0)
            self.closed = True
            self.outputs.clear(); self.cache.clear()
            token=EncodedVideo(self.owner, self.window_id, self.expected, latent, latent._version, self.signature)
            if self.publish:
                self.owner.pending=(rgb_digest(torch.cat(self.rgb,dim=1)),token)
                self.rgb.clear()
            return token


class VAEAcceleration:
    def __init__(self, runtime, *, graph=True, fuse_io=True, channels_last=False, batch_copy=True):
        from contextlib import contextmanager
        if hasattr(runtime,'begin_video_window'):
            raise RuntimeError('VAE window interface already installed')
        self.runtime, self.vae = runtime, runtime.model.vae
        self.original, self.original_encode_video = self.vae.encode, runtime.encode_video
        self.encode_was_own='encode' in self.vae.__dict__
        self.video_was_own='encode_video' in runtime.__dict__
        self.original_scale = self.vae.scale
        self.graphs = GraphCache(batch_copy=batch_copy)
        self.use_graph = graph
        self.weight_layout = ConvWeightLayout(self.vae) if channels_last else None
        self.fusion = ConvInputFusion(self.vae) if fuse_io else None
        self.signature = None
        self.lock, self.thread = Lock(), None
        self.enabled=True
        self.pending=None
        self.prefetch_hits=0
        @contextmanager
        def guard():
            if not self.enabled:raise RuntimeError('VAE accelerator is disabled')
            if self.thread not in (None, get_ident()) or not self.lock.acquire(blocking=False):
                raise RuntimeError('VAE operations require one non-reentrant inference worker')
            self.thread = get_ident()
            try: yield
            finally: self.lock.release()
        self.guard = guard
        self.vae.encode = self.encode
        runtime.encode_video = self.encode_video
        runtime.begin_video_window = self.begin_window

    def clear(self):
        self.graphs.clear()
        self.signature = None
        self.pending=None

    @torch.no_grad()
    def encode(self, x, *, device, tiled=False, **kwargs):
        with self.guard():
            self.prepare_weights(device)
            if (not self.use_graph or tiled or kwargs or not isinstance(x, torch.Tensor)
                    or not x.is_cuda or x.dtype != torch.bfloat16
                    or tuple(x.shape[:2]) != (3,3) or x.shape[2] not in (1,17)):
                return self.original(x, device=device, tiled=tiled, **kwargs)
            def factory(args):
                return lambda: (self.original(args[0], device=device, tiled=False),)
            return self.graphs.run(None, factory, [x])[0]

    def prepare_weights(self, device):
        signature = weight_signature(self.vae)
        if signature != self.signature:
            self.graphs.clear()
            if self.weight_layout is not None:
                self.weight_layout.apply()
            self.signature = weight_signature(self.vae)
            self.vae.scale = [s.to(device=device, dtype=self.runtime.dtype) for s in self.original_scale]

    def encode_video(self, video):
        if not isinstance(video, EncodedVideo):
            if self.pending is not None:
                digest,token=self.pending
                self.pending=None
                if rgb_digest(video)==digest:
                    self.prefetch_hits+=1
                    return self.encode_video(token)
            return self.original_encode_video(video)
        with self.guard():
            if (video.owner is not self or video.consumed or video.latents._version != video.version
                    or video.signature != weight_signature(self.vae)):
                raise ValueError('Encoded video belongs to another runtime or is stale/consumed')
            video.consumed = True
            if self.pending is not None and self.pending[1] is video:self.pending=None
            return video.latents

    def begin_window(self, window_id, *, frames=17, publish=False):
        with self.guard():
            self.prepare_weights(next(self.vae.parameters()).device)
            return VideoWindow(self, window_id, frames, publish)

    def disable(self):
        self.clear()
        self.enabled=False
        self.vae.scale = self.original_scale
        if self.encode_was_own:self.vae.encode=self.original
        else:del self.vae.encode
        if self.video_was_own:self.runtime.encode_video=self.original_encode_video
        else:del self.runtime.encode_video
        del self.runtime.begin_video_window
        if self.fusion is not None: self.fusion.disable()
        if self.weight_layout is not None: self.weight_layout.disable()

    def metadata(self):
        return dict(graph=self.use_graph, fuse_io=self.fusion is not None,
                    channels_last=self.weight_layout is not None,
                    prefetch_hits=self.prefetch_hits, pending_prefetch=self.pending is not None,
                    input_layouts=0 if self.fusion is None else len(self.fusion.layouts),
                    streaming='explicit named 1+4+4+4+4 window; one worker', **self.graphs.metadata())
