"""Qwen-VLAct lineage shared library.

Pure functions and data shared verbatim by the qwen2_5 and qwen3_5 family
packages (extracted when the second consumer arrived). Prompt templates and
image-resize policies stay family-specific and do NOT belong here.
"""

#: Which numeric space an engine's actions come back in.
#:
#: The tracks legitimately differ here, and flattening that difference would
#: cost the vanilla track its reason to exist. wall_x's model code converts to
#: the checkpoint's units itself, so a wall_x user who changes how their
#: actions are normalized sees the change on the track that follows wall_x --
#: which is what "vanilla" is for. A harrix-owned track has no such obligation
#: and should not convert inside the forward pass; it returns normalized
#: actions and the postprocessor converts.
#:
#: Declared rather than guessed from which keys an output dict happens to
#: carry, and read by the composition root, so a track that changes space
#: says so in one line instead of shifting every consumer's numbers silently.
#: When the two tracks disagree about the conversion itself, that is what the
#: parity comparison is for.
ACTION_SPACE_CHECKPOINT = "checkpoint"
ACTION_SPACE_NORMALIZED = "normalized"
ACTION_SPACES = (ACTION_SPACE_CHECKPOINT, ACTION_SPACE_NORMALIZED)

__all__ = [
    "ACTION_SPACES",
    "ACTION_SPACE_CHECKPOINT",
    "ACTION_SPACE_NORMALIZED",
]
