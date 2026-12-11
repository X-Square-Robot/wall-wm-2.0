"""Optional v4 task-state adapter, owned entirely by MotTextTower.

Current slots are computed from clean patch tokens BEFORE joint video layers,
raw instruction embeddings and causal history only. They never read the caption
canvas or predicted future. Future slots are revised at every mapped joint layer.
Targets are loss-only: no teacher state is injected into either stream.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class TaskStateAdapter(nn.Module):
    def __init__(self, text_dim: int, video_dim: int, history_dim: int,
                 num_tokens: int = 8, width: int = 256):
        super().__init__()
        if num_tokens < 2 or num_tokens % 2 or width % 4:
            raise ValueError("task state needs an even token count >=2 and width divisible by 4")
        self.num_tokens, self.width = num_tokens, width
        self.seeds = nn.Parameter(torch.randn(num_tokens, width) * 0.02)
        self.modality = nn.Parameter(torch.randn(3, width) * 0.02)
        self.text_in = nn.Linear(text_dim, width)
        self.video_in = nn.Linear(video_dim, width)
        self.history_in = nn.Linear(history_dim, width)
        self.observe = nn.MultiheadAttention(width, 4, batch_first=True)
        self.revise = nn.MultiheadAttention(width, 4, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, width * 4), nn.GELU(), nn.Linear(width * 4, width))
        self.to_text = nn.Linear(width, text_dim)
        self.from_text = nn.Linear(text_dim, width)
        self.phase = nn.Linear(text_dim, 3)
        self.boundary = nn.Linear(text_dim, 2)
        self.current_semantic = nn.Linear(text_dim, text_dim)
        self.next_semantic = nn.Linear(text_dim, text_dim)
        # Small but nonzero residual, so both the gate and adapter learn initially.
        self.revise_gate = nn.Parameter(torch.tensor(-2.0))

    def position(self, x, modality):
        # Initial clean patch features have not passed through Wan's RoPE yet.
        # Preserve ordered prompt / raster-patch / history positions, rather
        # than making the causal state a bag of words and image patches.
        pos = torch.arange(x.shape[1], device=x.device, dtype=torch.float32)
        freq = torch.exp(-torch.arange(0, self.width, 2, device=x.device).float()
                         * (9.210340371976184 / self.width))
        angle = pos[:, None] * freq[None]
        encoding = torch.stack([angle.sin(), angle.cos()], -1).flatten(-2)
        return x + encoding.to(x.dtype)[None] + self.modality[modality]

    def initialize(self, prompt, prompt_mask, current_video, history=None, history_mask=None):
        b = prompt.shape[0]
        memory = [self.position(self.text_in(prompt), 0), self.position(self.video_in(current_video), 1)]
        masks = [prompt_mask, torch.ones(current_video.shape[:2], dtype=torch.bool, device=prompt.device)]
        if history is not None:
            memory.append(self.position(self.history_in(history), 2))
            masks.append(history_mask)
        memory = torch.cat(memory, 1)
        visible = torch.cat(masks, 1)
        q = self.seeds[None].expand(b, -1, -1)
        observed = self.observe(q, memory, memory, key_padding_mask=~visible, need_weights=False)[0]
        return self.to_text(self.norm(q + observed))

    def step(self, slots, video, text, text_mask):
        n = self.num_tokens // 2
        current, future = slots[:, :n], slots[:, n:]
        q = self.from_text(future)
        memory = torch.cat([self.from_text(current), self.position(self.video_in(video), 1),
                            self.position(self.text_in(text), 0)], 1)
        visible = torch.cat([torch.ones(memory.shape[0], n + video.shape[1], device=memory.device,
                                        dtype=torch.bool), text_mask], 1)
        update = self.revise(self.norm(q), memory, memory, key_padding_mask=~visible, need_weights=False)[0]
        update = update + self.ff(self.norm(q + update))
        future = future + self.revise_gate.sigmoid() * self.to_text(update)
        return torch.cat([current, future], 1)

    def predictions(self, slots):
        n = self.num_tokens // 2
        current = slots[:, :n].mean(1)
        future = slots[:, n:].mean(1)
        return {"phase": self.phase(current), "boundary": self.boundary(current),
                "current_semantic": self.current_semantic(current),
                "next_semantic": self.next_semantic(future)}

    def loss(self, predictions, targets, semantic_targets):
        """Stable keys on every rank, including batches without annotations."""
        losses, metrics = [], {}
        for name in ("phase", "boundary"):
            logits = predictions[name].float()
            y = targets.get(name)
            y = (torch.full((len(logits),), -100, device=logits.device, dtype=torch.long)
                 if y is None else torch.as_tensor(y, device=logits.device, dtype=torch.long))
            if y.shape != logits.shape[:1]:
                raise ValueError(f"task_state {name}: expected [B] targets")
            valid = y != -100
            if bool(((y[valid] < 0) | (y[valid] >= logits.shape[-1])).any()):
                raise ValueError(f"invalid task_state {name} labels")
            loss = F.cross_entropy(logits[valid], y[valid]) if bool(valid.any()) else logits.sum() * 0
            losses.append(loss)
            metrics[f"task_state_{name}_loss"] = loss.detach()
            metrics[f"task_state_{name}_count"] = valid.sum().detach().float()
            metrics[f"task_state_{name}_hits"] = ((logits.argmax(-1) == y) & valid).sum().detach().float()
        for name in ("current_semantic", "next_semantic"):
            pred = predictions[name].float()
            target, valid = semantic_targets[name]
            error = 1 - F.cosine_similarity(pred, target.float(), dim=-1)
            loss = error[valid].mean() if bool(valid.any()) else pred.sum() * 0
            losses.append(loss)
            metrics[f"task_state_{name}_loss"] = loss.detach()
            metrics[f"task_state_{name}_count"] = valid.sum().detach().float()
        return sum(losses), metrics
