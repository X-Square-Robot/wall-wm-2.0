"""Prepare the keyframe and instruction, and decode the event's two-arm actions."""
import json
import re
from dataclasses import dataclass

import numpy as np
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

VIEWS = ("face_view", "left_wrist_view", "right_wrist_view")
EMBODIMENTS = ("embodiment_0", "embodiment_1", "embodiment_2", "embodiment_3")

# Front camera on top, the two wrist cameras share the bottom row: (y, x, h, w) on a 576x512 canvas.
TILES = {
    "face_view": (0, 0, 384, 512),
    "left_wrist_view": (384, 0, 192, 256),
    "right_wrist_view": (384, 256, 192, 256),
}


def compose_mosaic(views, layout):
    """{view: [T, h, w, 3] uint8} -> [T, H, W, 3] uint8 canvas; each view is resized into its tile."""
    height, width = layout["canvas"]
    canvas = torch.empty((len(next(iter(views.values()))), height, width, 3), dtype=torch.uint8)
    for view, (y, x, h, w) in layout["tiles"].items():
        chunk = torch.from_numpy(np.ascontiguousarray(views[view])).permute(0, 3, 1, 2)
        chunk = TF.resize(chunk, [h, w], interpolation=InterpolationMode.BILINEAR, antialias=True)
        canvas[:, y : y + h, x : x + w] = chunk.permute(0, 2, 3, 1)
    return canvas


def mosaic(views):
    """Three RGB views in VIEWS order -> uint8 [576, 512, 3]."""
    if len(views) != len(VIEWS):
        raise ValueError(f"views: expected {len(VIEWS)} images in the order {VIEWS}, received {len(views)}")
    frames = {name: np.ascontiguousarray(view, dtype=np.uint8)[None] for name, view in zip(VIEWS, views)}
    return compose_mosaic(frames, {"canvas": (576, 512), "tiles": TILES})[0].numpy()


# Instruction cleaning of the training captions: a leading frame-range prefix is stripped, HTML tags and
# title marks (<Title>, *Title*, **Title**) are unwrapped, trailing ".", ";", "," and ":" are dropped.
_FRAME_PREFIX = re.compile(
    r"^\s*(?:\(?\s*(?:(?:for|in|during|across|over|from|between|at|within)\s+)?(?:the\s+)?"
    r"(?:(?:video\s+)?(?:sequence|clip|segment|period|span|portion|interval|section|range)\s+"
    r"(?:in|of|from|covering|spanning)?\s*)?(?:the\s+)?frames?\s*#?\s*\d+\s*(?:-|–|—|to|~|and|through)\s*\d+"
    r"\s*\)?\s*[:,.;)\-–—]?\s*)+",
    re.I,
)
_FRAME_MENTION = re.compile(r"\bframes?\s*(?:#|no\.?|number)?\s*\d+", re.I)
_CJK = re.compile(
    "[\u2e80-\u2fdf\u3000-\u303f\u3040-\u30ff\u3100-\u312f\u3130-\u318f\u3400-\u4dbf"
    "\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]"
)
_TAG_ATTRS = r"(?:\s+[A-Za-z_:][\w:.-]*\s*=\s*(?:\"[^\"<>]*\"|'[^'<>]*'|[^\s\"'<>]+))*"
_HTML_TAG = re.compile(
    r"</?\s*(?:em|strong|small|big|sup|sub|span|div|br|hr|font|mark|del|ins|code|tt"
    r"|h[1-6]|li|ul|ol|center|blockquote|cite)" + _TAG_ATTRS + r"\s*/?>",
    re.I,
)
_HTML_TAG1_OPEN = re.compile(r"<\s*([abiuspq])" + _TAG_ATTRS + r"\s*>", re.I)
_HTML_TAG1_CLOSE = re.compile(r"</\s*([abiuspq])\s*>", re.I)
_TITLE_ANGLE = re.compile(r"(?<![\w<])<(?=[^\s<>=/-])([^<>\n]{1,200}?)(?<=[^\s<>=-])>(?![\w>=])")
_TITLE_STAR = re.compile(r"(?<![\w*])(\*{1,2})(?=[^\s*])([^*\n]{1,200}?)(?<=[^\s*])\1(?![\w*])")


def _has_text(text):
    text = text.strip()
    return text.upper() != "N/A" and re.search(r"\w", text) is not None


def _strip_title_marks(text):
    out = _HTML_TAG.sub(" ", text)
    if "</" in out:
        # Single-letter tags are HTML only when the same letter is both opened and closed.
        paired = {m.group(1).lower() for m in _HTML_TAG1_CLOSE.finditer(out)}
        paired &= {m.group(1).lower() for m in _HTML_TAG1_OPEN.finditer(out)}
        if paired:
            def drop(m):
                return " " if m.group(1).lower() in paired else m.group(0)

            out = _HTML_TAG1_CLOSE.sub(drop, _HTML_TAG1_OPEN.sub(drop, out))
    out = _TITLE_ANGLE.sub(lambda m: m.group(1) if re.search(r"[A-Za-z]", m.group(1)) else m.group(0), out)
    out = _TITLE_STAR.sub(lambda m: m.group(2) if re.search(r"[A-Za-z]", m.group(2)) else m.group(0), out)
    return re.sub(r"\s+", " ", out).strip() if out != text else text


def clean_instruction(text):
    """Normalize an instruction as the training captions were; raise ValueError for instructions it rejects."""
    text = " ".join(text.replace("_", " ").split())
    cleaned = _FRAME_PREFIX.sub("", text, count=1)
    stripped = cleaned != text
    cleaned = _strip_title_marks(cleaned).strip().rstrip(" .;,:").strip()
    if stripped and cleaned[:1].islower():
        cleaned = cleaned[:1].upper() + cleaned[1:]
    if not _has_text(cleaned):
        raise ValueError("instruction must contain letters or digits and must not be N/A")
    if _CJK.search(cleaned):
        raise ValueError("instruction must not contain CJK or fullwidth characters")
    if _FRAME_MENTION.search(cleaned):
        raise ValueError("instruction must not mention frame numbers")
    return cleaned


def rot6d_to_matrix(x):
    # Gram-Schmidt on the two rows of the row-major 6D rotation.
    r1 = x[..., 0:3] / (np.linalg.norm(x[..., 0:3], axis=-1, keepdims=True) + 1e-12)
    r2 = x[..., 3:6] - (r1 * x[..., 3:6]).sum(-1, keepdims=True) * r1
    r2 = r2 / (np.linalg.norm(r2, axis=-1, keepdims=True) + 1e-12)
    return np.stack([r1, r2, np.cross(r1, r2)], axis=-2)


def read_action_stats(path):
    """Per-embodiment slot statistics: {name: entry} with ``min`` and ``delta`` as float64 [slots, 20] arrays."""
    with open(path, encoding="utf-8") as f:
        table = json.load(f)["embodiments"]
    return {name: dict(entry, min=np.asarray(entry["min"], np.float64), delta=np.asarray(entry["delta"], np.float64))
            for name, entry in table.items()}


@dataclass
class ActionStats:
    embodiment: int
    min: np.ndarray
    delta: np.ndarray

    @classmethod
    def load(cls, path, dataset_type):
        if dataset_type not in EMBODIMENTS[:3]:
            raise ValueError(f"dataset_type must be one of {EMBODIMENTS[:3]}")
        stats = read_action_stats(path)[dataset_type]
        return cls(stats["id"], stats["min"], stats["delta"])

    def decode(self, normalized, state):
        """Model output [S, 20] and the follower end-effector state (per arm: XYZ, 6D rotation, gripper) ->
        anchor-frame and world actions.

        Every column maps [-1, 1] linearly onto its per-slot range. Poses are relative to the anchor
        end-effector frame: p = p_a + R_a dp, R = R_a dR.
        """
        normalized = np.clip(np.asarray(normalized, np.float64), -1.0, 1.0)
        slots = len(normalized)
        local = (normalized + 1.0) / 2.0 * self.delta[:slots] + self.min[:slots]
        anchor = np.asarray(state, np.float32).astype(np.float64)
        action = local.copy()
        for arm in (0, 10):
            position, rotation = slice(arm, arm + 3), slice(arm + 3, arm + 9)
            anchor_rotation = rot6d_to_matrix(anchor[rotation])
            action[:, position] = anchor[position] + local[:, position] @ anchor_rotation.T
            world = np.einsum("ij,njk->nik", anchor_rotation, rot6d_to_matrix(local[:, rotation]))
            action[:, rotation] = np.concatenate([world[:, 0], world[:, 1]], axis=-1)
        return dict(
            normalized_action=normalized.astype(np.float32),
            local_action=local.astype(np.float32),
            action=action.astype(np.float32),
        )
