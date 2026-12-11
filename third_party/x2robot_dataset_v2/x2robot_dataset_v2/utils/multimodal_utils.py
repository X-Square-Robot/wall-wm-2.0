"""Multimodal text utilities -- dialogue processing and grounding point scaling.

Ported from v1 ``x2robot_dataset.utils.multimodal_utils`` and
``x2robot_dataset.utils.grounding_utils``.

Entry point::

    from x2robot_dataset_v2.utils.multimodal_utils import process_dialogue, process_grounding_points

    dialogues = process_dialogue(raw_dialogues, seed=42)
    text = process_grounding_points(text, orig_h, orig_w, resized_h, resized_w, model_type)
"""

from __future__ import annotations

import random
import re
from copy import deepcopy
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

POINT_RE = re.compile(r"<point>\s*\[[^\]]+\]\s*</point>")


def _find_role_indices(dialogues: List[dict]) -> Tuple[Optional[int], Optional[int]]:
    user_idx = next(
        (i for i, x in enumerate(dialogues) if x.get("role") == "user"), None
    )
    asst_idx = next(
        (i for i, x in enumerate(dialogues) if x.get("role") == "assistant"), None
    )
    return user_idx, asst_idx


def _all_points(text: str) -> List[str]:
    return POINT_RE.findall(text or "")


def _first_point(text: str) -> Optional[str]:
    pts = _all_points(text)
    return pts[0] if pts else None


def _detect_lr_from_text(
    user_text: str, asst_text: str, left_markers: List[str], right_markers: List[str]
) -> Tuple[bool, bool]:
    has_left = any(m in user_text for m in left_markers) or any(
        m in asst_text for m in left_markers
    )
    has_right = any(m in user_text for m in right_markers) or any(
        m in asst_text for m in right_markers
    )
    return has_left, has_right


def _strip_image_tokens(text: str) -> str:
    return re.sub(r"(?:\s*<image>\s*)+", " ", text or "").strip()


_LEADING_IMAGE_RUN = re.compile(r"^(?:<image>)+")


def _set_image_count(text: str, n: int) -> str:
    """Force the leading run of ``<image>`` tokens in *text* to exactly *n*.

    Question templates carry a fixed 1- or 3-image prefix. This rewrites that
    prefix so the number of image placeholders matches the *actual* number of
    images in the sample (any count: 1, 2, 3, 4, 8, ...). Without this, a sample
    with 2 images gets 3 placeholders (collate fails: pads > images) and a
    sample with 4 images gets 3 placeholders (model forward fails: pads <
    images / feature-token mismatch).
    """
    if n < 0:
        n = 0
    body = _LEADING_IMAGE_RUN.sub("", text, count=1)
    return "<image>" * n + body


# ---------------------------------------------------------------------------
# Registry definitions
# ---------------------------------------------------------------------------

@dataclass
class TransformContext:
    rng: random.Random
    question_templates: Dict[str, List[str]]
    # actual number of images in the sample; when set, the template's image
    # placeholder count is forced to match it (see _set_image_count).
    num_images: Optional[int] = None


Transformer = Callable[[List[dict], TransformContext], List[dict]]
Matcher = Callable[[List[dict]], bool]


@dataclass
class RegisteredHandler:
    name: str
    matcher: Matcher
    transformer: Transformer


# ---------------------------------------------------------------------------
# Question templates
# ---------------------------------------------------------------------------

_QUESTION_TEMPLATES: Dict[str, List[str]] = {
    "grounding_three_views": [
        "<image><image><image>Please point to the {hand} gripper in the front view image.",
        "<image><image><image>What are the pixel coordinates of the {hand} end-effector in the front view image?",
        "<image><image><image>Locate the {hand} hand and return the <point> coordinates of the front view image.",
        "<image><image><image>Where is the {hand} gripper tip? Output only the <point> in the front view image.",
        "<image><image><image>Identify the {hand} end-effector position as <point> coordinates in the front view image.",
        "<image><image><image>In the front view image, provide the location of the {hand} hand using <point> tags.",
        "<image><image><image>Find the {hand} gripper and return its position in <point> format in the front view image.",
        "<image><image><image>Using the front view image, give the {hand} hand location as <point> coordinates.",
        "<image><image><image>Where can the {hand} end-effector be found? Provide <point> coordinates in the front view image.",
        "<image><image><image>Using the front view image, identify the {hand} gripper position as <point> coordinates.",
    ],
    "grounding_one_view": [
        "<image>Please point to the {hand} gripper in the image.",
        "<image>What are the pixel coordinates of the {hand} end-effector in the image?",
        "<image>Locate the {hand} hand and return the <point> coordinates in the image.",
        "<image>Where is the {hand} gripper tip? Output only the <point> in the image.",
        "<image>Identify the {hand} end-effector position as <point> coordinates in the image.",
        "<image>In the image, provide the location of the {hand} hand using <point> tags.",
        "<image>Find the {hand} gripper and return its position in <point> format in the image.",
        "<image>Using the image, give the {hand} hand location as <point> coordinates.",
        "<image>Where can the {hand} end-effector be found? Provide <point> coordinates in the image.",
        "<image>Using the image, identify the {hand} gripper position as <point> coordinates.",
    ],
    "traj_three_views": [
        "<image><image><image>Current instruction: {instruction} Provide 5 trajectory points for the {hand} hand as <point> coordinates of the front view image.",
        "<image><image><image>Current instruction: {instruction} What is the {hand} hand trajectory? Return 5 <point> coordinates of the front view image.",
        "<image><image><image>Current instruction: {instruction} Output the {hand} trajectory as 5 <point> coordinates of the front view image.",
        "<image><image><image>Current instruction: {instruction} Give the {hand} hand trajectory in 5 <point> coordinates of the front view image.",
        "<image><image><image>Current instruction: {instruction} List 5 trajectory points for the {hand} hand as <point> coordinates of the front view image.",
        "<image><image><image>Current instruction: {instruction} What are the 5 trajectory points for the {hand} hand? Return as <point> coordinates of the front view image.",
        "<image><image><image>Current instruction: {instruction} Provide the {hand} hand trajectory in 5 <point> coordinates of the front view image.",
        "<image><image><image>Current instruction: {instruction} Output 5 trajectory points for the {hand} hand as <point> coordinates of the front view image.",
        "<image><image><image>Current instruction: {instruction} Give the {hand} hand trajectory as 5 <point> coordinates of the front view image.",
        "<image><image><image>Current instruction: {instruction} List the {hand} hand trajectory in 5 <point> coordinates of the front view image.",
    ],
    "traj_one_view": [
        "<image>Current instruction: {instruction} Provide 5 trajectory points for the {hand} hand as <point> coordinates in the image.",
        "<image>Current instruction: {instruction} What is the {hand} hand trajectory? Return 5 <point> coordinates in the image.",
        "<image>Current instruction: {instruction} Output the {hand} trajectory as 5 <point> coordinates in the image.",
        "<image>Current instruction: {instruction} Give the {hand} hand trajectory in 5 <point> coordinates in the image.",
        "<image>Current instruction: {instruction} List 5 trajectory points for the {hand} hand as <point> coordinates in the image.",
        "<image>Current instruction: {instruction} What are the 5 trajectory points for the {hand} hand? Return as <point> coordinates in the image.",
        "<image>Current instruction: {instruction} Provide the {hand} hand trajectory in 5 <point> coordinates in the image.",
        "<image>Current instruction: {instruction} Output 5 trajectory points for the {hand} hand as <point> coordinates in the image.",
        "<image>Current instruction: {instruction} Give the {hand} hand trajectory as 5 <point> coordinates in the image.",
        "<image>Current instruction: {instruction} List the {hand} hand trajectory in 5 <point> coordinates in the image.",
    ],
    "2dpoint_three_views": [
        "<image><image><image>Please provide the 2D pixel coordinates of the {object} in the front view image.",
        "<image><image><image>What are the 2D point coordinates of the {object} in the front view image?",
        "<image><image><image>Locate the {object} in the front view image and return its 2D point coordinates.",
        "<image><image><image>In the front view image, where is the {object}? Provide its 2D point coordinates.",
        "<image><image><image>Using the front view image, give the 2D point coordinates of the {object}.",
        "<image><image><image>Identify the {object} in the front view image and return its 2D point coordinates.",
        "<image><image><image>Where is the {object} located in the front view image? Provide its 2D point coordinates.",
        "<image><image><image>Using the front view image, locate the {object} and return its 2D point coordinates.",
        "<image><image><image>Please identify the {object} in the front view image and provide its 2D point coordinates.",
        "<image><image><image>What are the 2D pixel coordinates of the {object} in the front view image?",
    ],
    "2dpoint_one_view": [
        "<image>Please provide the 2D pixel coordinates of the {object} in the image.",
        "<image>What are the 2D point coordinates of the {object} in the image?",
        "<image>Locate the {object} in the image and return its 2D point coordinates.",
        "<image>In the image, where is the {object}? Provide its 2D point coordinates.",
        "<image>Using the image, give the 2D point coordinates of the {object}.",
        "<image>Identify the {object} in the image and return its 2D point coordinates.",
        "<image>Where is the {object} located in the image? Provide its 2D point coordinates.",
        "<image>Using the image, locate the {object} and return its 2D point coordinates.",
        "<image>Please identify the {object} in the image and provide its 2D point coordinates.",
        "<image>What are the 2D pixel coordinates of the {object} in the image?",
    ],
    "bbox_three_views": [
        "<image><image><image>Please provide the bounding box coordinates of the {object} in the front view image.",
        "<image><image><image>What is the bounding box of the {object} in the front view image?",
        "<image><image><image>Locate the {object} in the front view image and return its bounding box coordinates.",
        "<image><image><image>In the front view image, where is the {object}? Provide its bounding box coordinates.",
        "<image><image><image>Using the front view image, give the bounding box coordinates of the {object}.",
        "<image><image><image>Identify the {object} in the front view image and return its bounding box coordinates.",
        "<image><image><image>Where is the {object} located in the front view image? Provide its bounding box coordinates.",
        "<image><image><image>Using the front view image, locate the {object} and return its bounding box coordinates.",
        "<image><image><image>Please identify the {object} in the front view image and provide its bounding box coordinates.",
        "<image><image><image>What are the bounding box coordinates of the {object} in the front view image?",
    ],
    "bbox_one_view": [
        "<image>Please provide the bounding box coordinates of the {object} in the image.",
        "<image>What is the bounding box of the {object} in the image?",
        "<image>Locate the {object} in the image and return its bounding box coordinates.",
        "<image>In the image, where is the {object}? Provide its bounding box coordinates.",
        "<image>Using the image, give the bounding box coordinates of the {object}.",
        "<image>Identify the {object} in the image and return its bounding box coordinates.",
        "<image>Where is the {object} located in the image? Provide its bounding box coordinates.",
        "<image>Using the image, locate the {object} and return its bounding box coordinates.",
        "<image>Please identify the {object} in the image and provide its bounding box coordinates.",
        "<image>What are the bounding box coordinates of the {object} in the image?",
    ],
    "caption": [
        "<image><image><image>Please provide a caption for the image.",
        "<image><image><image>Describe the content of the image in a single sentence.",
        "<image><image><image>What is happening in the image? Provide a brief caption.",
        "<image><image><image>Summarize the scene depicted in the image with a caption.",
        "<image><image><image>Generate a caption that describes the image content.",
        "<image><image><image>Provide a concise description of the image as a caption.",
        "<image><image><image>What does the image show? Write a brief caption.",
        "<image><image><image>Describe the main elements of the image in a caption.",
        "<image><image><image>Write a caption that captures the essence of the image.",
        "<image><image><image>Provide a caption summarizing the image content.",
    ],
    "next_action": [
        "<image><image><image>Current instruction: {instruction} Based on the image, what should be the robot's next action?",
        "<image><image><image>Current instruction: {instruction} Determine the next action for the robot from the image.",
        "<image><image><image>Current instruction: {instruction} What is the appropriate next action for the robot given the image?",
        "<image><image><image>Current instruction: {instruction} Based on the image, suggest the robot's next action.",
        "<image><image><image>Current instruction: {instruction} Identify the next action the robot should take from the image.",
        "<image><image><image>Current instruction: {instruction} What action should the robot perform next according to the image?",
        "<image><image><image>Current instruction: {instruction} From the image, what is the robot's next action?",
        "<image><image><image>Current instruction: {instruction} Suggest the next action for the robot based on the image.",
        "<image><image><image>Current instruction: {instruction} Determine the robot's next action from the image.",
        "<image><image><image>Current instruction: {instruction} What should be the robot's next action given the image?",
    ],
}


# ---------------------------------------------------------------------------
# process_dialogue -- main entry point
# ---------------------------------------------------------------------------

def process_dialogue(
    dialogues: List[dict],
    seed: Optional[int] = None,
    num_images: Optional[int] = None,
) -> List[dict]:
    """Process raw dialogue list through registered handlers.

    Auto-detects the dialogue type (grounding, traj, 2dpoint, bbox, caption,
    next_action) and applies the corresponding template transformation.
    Returns a new list (deep-copied) -- never mutates the input.

    ``num_images`` is the actual image count for the sample; when provided, the
    rewritten prompt is forced to carry exactly that many ``<image>``
    placeholders (handles 1/2/3/4/8 ... images). When ``None`` the legacy
    behavior is kept (placeholder count derived from the original text, which
    only handles 1- and 3-image data).
    """
    ctx = TransformContext(
        rng=random.Random(seed),
        question_templates=_QUESTION_TEMPLATES,
        num_images=num_images,
    )

    handlers = [
        RegisteredHandler("traj", _is_traj_sample, _transform_traj),
        RegisteredHandler("grounding", _is_grounding_sample, _transform_grounding),
        RegisteredHandler("2dpoint", _is_2dpoint_sample, _transform_2dpoint),
        RegisteredHandler("bbox", _is_bbox_sample, _transform_bbox),
        RegisteredHandler("caption", _is_caption_sample, _transform_caption),
        RegisteredHandler("next_action", _is_next_action_sample, _transform_next_action),
    ]

    for h in handlers:
        if h.matcher(dialogues):
            return h.transformer(dialogues, ctx)

    return deepcopy(dialogues)


# ---------------------------------------------------------------------------
# Grounding handler
# ---------------------------------------------------------------------------

LEFT_G = "<LEFT_GROUNDING>"
RIGHT_G = "<RIGHT_GROUNDING>"


def _is_grounding_sample(dialogues: List[dict]) -> bool:
    user_idx, asst_idx = _find_role_indices(dialogues)
    if user_idx is None or asst_idx is None:
        return False
    user_text = dialogues[user_idx].get("text") or ""
    asst_text = dialogues[asst_idx].get("text") or ""
    return (
        (LEFT_G in user_text)
        or (RIGHT_G in user_text)
        or ("<LEFT>" in asst_text)
        or ("<RIGHT>" in asst_text)
    )


def _transform_grounding(dialogues: List[dict], ctx: TransformContext) -> List[dict]:
    d = deepcopy(dialogues)
    user_idx, asst_idx = _find_role_indices(d)
    if user_idx is None or asst_idx is None:
        return d

    user_text = d[user_idx].get("text", "") or ""
    asst_text = d[asst_idx].get("text", "") or ""

    has_left, has_right = _detect_lr_from_text(
        user_text, asst_text,
        left_markers=[LEFT_G, "<LEFT>", "LEFT_GROUNDING"],
        right_markers=[RIGHT_G, "<RIGHT>", "RIGHT_GROUNDING"],
    )
    if not (has_left or has_right):
        return d

    if has_left and has_right:
        keep = ctx.rng.choice(["left", "right"])
    else:
        keep = "left" if has_left else "right"

    n_img = ctx.num_images if ctx.num_images is not None else user_text.count("<image>")
    tpl_key = "grounding_one_view" if n_img == 1 else "grounding_three_views"
    tpl = ctx.rng.choice(ctx.question_templates[tpl_key])
    d[user_idx]["text"] = _set_image_count(tpl.format(hand=keep), n_img)

    p = _first_point(asst_text)
    d[asst_idx]["text"] = p if p is not None else ""
    return d


# ---------------------------------------------------------------------------
# Traj handler
# ---------------------------------------------------------------------------

LEFT_T = "<LEFT_TRAJ>"
RIGHT_T = "<RIGHT_TRAJ>"


def _is_traj_sample(dialogues: List[dict]) -> bool:
    user_idx, asst_idx = _find_role_indices(dialogues)
    if user_idx is None or asst_idx is None:
        return False
    user_text = dialogues[user_idx].get("text") or ""
    return (LEFT_T in user_text) or (RIGHT_T in user_text) or ("_TRAJ" in user_text)


def _transform_traj(dialogues: List[dict], ctx: TransformContext) -> List[dict]:
    d = deepcopy(dialogues)
    user_idx, asst_idx = _find_role_indices(d)
    if user_idx is None or asst_idx is None:
        return d

    user_text = d[user_idx].get("text", "") or ""
    asst_text = d[asst_idx].get("text", "") or ""

    has_left = (LEFT_T in user_text) or ("LEFT_TRAJ" in user_text) or ("<LEFT_TRAJ" in asst_text)
    has_right = (RIGHT_T in user_text) or ("RIGHT_TRAJ" in user_text) or ("<RIGHT_TRAJ" in asst_text)

    pts = _all_points(asst_text)

    split_pos = None
    for tok in (LEFT_T, RIGHT_T):
        p = user_text.find(tok)
        if p != -1:
            split_pos = p if split_pos is None else min(split_pos, p)

    instruction = (
        user_text[:split_pos].strip() if split_pos is not None else user_text.strip()
    )
    instruction = _strip_image_tokens(instruction)
    instruction = re.sub(
        r"^\s*Current instruction:\s*", "", instruction, flags=re.IGNORECASE
    ).strip()
    if instruction and instruction[-1] not in ".!?":
        instruction = instruction + "."

    if has_left and has_right and len(pts) >= 10:
        left_pts = pts[:5]
        right_pts = pts[5:10]
    else:
        left_pts = pts[:5]
        right_pts = pts[:5]

    if has_left and has_right:
        keep = ctx.rng.choice(["left", "right"])
    elif has_left:
        keep = "left"
    elif has_right:
        keep = "right"
    else:
        keep = ctx.rng.choice(["left", "right"])

    kept_pts = left_pts if keep == "left" else right_pts

    n_img = ctx.num_images if ctx.num_images is not None else user_text.count("<image>")
    tpl_key = "traj_one_view" if n_img == 1 else "traj_three_views"
    tpl = ctx.rng.choice(ctx.question_templates[tpl_key])
    inst_field = (instruction + " ") if instruction else ""
    d[user_idx]["text"] = _set_image_count(
        tpl.format(instruction=inst_field, hand=keep), n_img
    )

    d[asst_idx]["text"] = "".join(kept_pts)
    return d


# ---------------------------------------------------------------------------
# 2D Point handler
# ---------------------------------------------------------------------------

OBJECT_TOKEN = "<2dpoint_question>"


def _is_2dpoint_sample(dialogues: List[dict]) -> bool:
    user_idx, asst_idx = _find_role_indices(dialogues)
    if user_idx is None or asst_idx is None:
        return False
    user_text = dialogues[user_idx].get("text") or ""
    return OBJECT_TOKEN in user_text


def _transform_2dpoint(dialogues: List[dict], ctx: TransformContext) -> List[dict]:
    d = deepcopy(dialogues)
    user_idx, asst_idx = _find_role_indices(d)
    if user_idx is None or asst_idx is None:
        return d

    user_text = d[user_idx].get("text", "") or ""
    asst_text = d[asst_idx].get("text", "") or ""

    before = user_text.split(OBJECT_TOKEN, 1)[0]
    before = re.sub(r"<image>", " ", before).strip()
    tokens = re.findall(r"[A-Za-z0-9_\-]+", before)
    obj = tokens[-1] if tokens else "object"
    obj = obj.lower().replace("_", " ")

    n_img = ctx.num_images if ctx.num_images is not None else user_text.count("<image>")
    tpl_key = "2dpoint_one_view" if n_img == 1 else "2dpoint_three_views"
    templates = ctx.question_templates.get(tpl_key, [])
    if templates:
        tpl = ctx.rng.choice(templates)
        text = tpl.format(object=obj)
    else:
        text = f"<image>Please provide the 2D pixel coordinates of the {obj} in the image."
    d[user_idx]["text"] = _set_image_count(text, n_img)

    p = _first_point(asst_text)
    d[asst_idx]["text"] = p if p is not None else ""
    return d


# ---------------------------------------------------------------------------
# Bbox handler
# ---------------------------------------------------------------------------

OBJECT_BBOX_TOKEN = "<bbox_question>"


def _is_bbox_sample(dialogues: List[dict]) -> bool:
    user_idx, asst_idx = _find_role_indices(dialogues)
    if user_idx is None or asst_idx is None:
        return False
    user_text = dialogues[user_idx].get("text") or ""
    return OBJECT_BBOX_TOKEN in user_text


def _transform_bbox(dialogues: List[dict], ctx: TransformContext) -> List[dict]:
    d = deepcopy(dialogues)
    user_idx, asst_idx = _find_role_indices(d)
    if user_idx is None or asst_idx is None:
        return d

    user_text = d[user_idx].get("text", "") or ""
    asst_text = d[asst_idx].get("text", "") or ""

    before = user_text.split(OBJECT_BBOX_TOKEN, 1)[0]
    before = re.sub(r"<image>", " ", before).strip()
    tokens = re.findall(r"[A-Za-z0-9_\-]+", before)
    obj = tokens[-1] if tokens else "object"
    obj = obj.lower().replace("_", " ")

    n_img = ctx.num_images if ctx.num_images is not None else user_text.count("<image>")
    tpl_key = "bbox_one_view" if n_img == 1 else "bbox_three_views"
    templates = ctx.question_templates.get(tpl_key, [])
    if templates:
        tpl = ctx.rng.choice(templates)
        text = tpl.format(object=obj)
    else:
        text = f"<image>Please provide the bounding box coordinates of the {obj} in the image."
    d[user_idx]["text"] = _set_image_count(text, n_img)

    d[asst_idx]["text"] = asst_text.replace("<bbox>", "<box>").replace("</bbox>", "</box>")
    return d


# ---------------------------------------------------------------------------
# Caption handler
# ---------------------------------------------------------------------------

CAPTION_TOKEN = "<caption_question>"


def _is_caption_sample(dialogues: List[dict]) -> bool:
    user_idx, asst_idx = _find_role_indices(dialogues)
    if user_idx is None or asst_idx is None:
        return False
    user_text = dialogues[user_idx].get("text") or ""
    return CAPTION_TOKEN in user_text


def _transform_caption(dialogues: List[dict], ctx: TransformContext) -> List[dict]:
    d = deepcopy(dialogues)
    user_idx, asst_idx = _find_role_indices(d)
    if user_idx is None or asst_idx is None:
        return d

    templates = ctx.question_templates.get("caption", [])
    if templates:
        text = ctx.rng.choice(templates)
    else:
        text = "<image><image><image>Please provide a caption for the image."
    # caption text carries no <image> in the source, so the count must come
    # from ctx.num_images; fall back to the template's own count when unset.
    n_img = ctx.num_images if ctx.num_images is not None else text.count("<image>")
    d[user_idx]["text"] = _set_image_count(text, n_img)
    return d


# ---------------------------------------------------------------------------
# Next action handler
# ---------------------------------------------------------------------------

NEXT_ACTION_TOKEN = "<next_action_question>"


def _is_next_action_sample(dialogues: List[dict]) -> bool:
    user_idx, asst_idx = _find_role_indices(dialogues)
    if user_idx is None or asst_idx is None:
        return False
    user_text = dialogues[user_idx].get("text") or ""
    return NEXT_ACTION_TOKEN in user_text


def _transform_next_action(dialogues: List[dict], ctx: TransformContext) -> List[dict]:
    d = deepcopy(dialogues)
    user_idx, asst_idx = _find_role_indices(d)
    if user_idx is None or asst_idx is None:
        return d

    user_text = d[user_idx].get("text", "") or ""

    instruction = user_text.split(NEXT_ACTION_TOKEN, 1)[0].strip()
    instruction = _strip_image_tokens(instruction)
    instruction = re.sub(
        r"^\s*Current instruction:\s*", "", instruction, flags=re.IGNORECASE
    ).strip()
    if instruction and instruction[-1] not in ".!?":
        instruction = instruction + "."

    templates = ctx.question_templates.get("next_action", [])
    if templates:
        tpl = ctx.rng.choice(templates)
        text = tpl.format(instruction=instruction)
    else:
        text = (
            f"<image><image><image>{instruction} Based on the image, "
            "what should be the robot's next action."
        )
    n_img = ctx.num_images if ctx.num_images is not None else text.count("<image>")
    d[user_idx]["text"] = _set_image_count(text, n_img)
    return d


# ---------------------------------------------------------------------------
# Grounding point scaling (ported from grounding_utils.py)
# ---------------------------------------------------------------------------

_POINT_BOX_RE = re.compile(r"<(point|box)>(.*?)</\1>")


def process_grounding_points(
    text: str,
    orig_height: int,
    orig_width: int,
    resized_height: int,
    resized_width: int,
    model_type: str = "qwen2",
) -> str:
    """Scale ``<point>`` and ``<box>`` coordinates after image resize.

    Supported model types:
    - ``"qwen2_5"``: pixel-space scaling
    - ``"qwen2"`` / ``"qwen3"``: normalize to [0, 1000)
    """

    def _process_match(match: re.Match) -> str:
        tag_name = match.group(1)
        coords_str = match.group(2)
        try:
            coords = list(map(int, re.findall(r"\d+", coords_str)))
            scale_w = resized_width / orig_width
            scale_h = resized_height / orig_height

            if len(coords) == 2:
                x, y = coords
                if model_type == "qwen2_5":
                    new_x = max(0, min(round(x * scale_w), resized_width - 1))
                    new_y = max(0, min(round(y * scale_h), resized_height - 1))
                elif model_type in ("qwen2", "qwen3"):
                    new_x = max(0, min(999.999, (x / orig_width) * 1000))
                    new_y = max(0, min(999.999, (y / orig_height) * 1000))
                else:
                    return match.group(0)
                coords = [new_x, new_y]

            if len(coords) == 4:
                x1, y1, x2, y2 = coords
                if model_type == "qwen2_5":
                    coords = [
                        max(0, min(round(x1 * scale_w), resized_width - 1)),
                        max(0, min(round(y1 * scale_h), resized_height - 1)),
                        max(0, min(round(x2 * scale_w), resized_width - 1)),
                        max(0, min(round(y2 * scale_h), resized_height - 1)),
                    ]
                elif model_type in ("qwen2", "qwen3"):
                    coords = [
                        max(0, min(999.999, (x1 / orig_width) * 1000)),
                        max(0, min(999.999, (y1 / orig_height) * 1000)),
                        max(0, min(999.999, (x2 / orig_width) * 1000)),
                        max(0, min(999.999, (y2 / orig_height) * 1000)),
                    ]
                else:
                    return match.group(0)

            return f'<{tag_name}>[{", ".join(map(str, coords))}]</{tag_name}>'
        except (ValueError, TypeError):
            return match.group(0)

    return _POINT_BOX_RE.sub(_process_match, text)
