from __future__ import annotations


QWEN35_RECIPE_BASE = "plain_text_eos_last_hidden_v1"


QWEN35_RECIPE_HEAD = "plain_text_head_truncate_eos_last_hidden_v1"


QWEN35_TRUNCATION_MODES = ("none", "head")


def qwen35_recipe_for_truncation(mode: str) -> str:
    """Return the immutable text recipe name for an explicit truncation mode."""
    if mode not in QWEN35_TRUNCATION_MODES:
        raise ValueError(f"qwen35_truncation must be one of {QWEN35_TRUNCATION_MODES}, got {mode!r}")
    return QWEN35_RECIPE_HEAD if mode == "head" else QWEN35_RECIPE_BASE


def qwen35_encode_ids(tokenizer, prompt: str, *, seq_len: int, eos_token_id: int,
                      truncation: str = "none") -> list[int]:
    """Tokenize plain text and preserve its prefix when head truncation is enabled."""
    if seq_len < 1:
        raise ValueError("Qwen text sequence length must be positive")
    if truncation not in QWEN35_TRUNCATION_MODES:
        raise ValueError(f"qwen35_truncation must be one of {QWEN35_TRUNCATION_MODES}, got {truncation!r}")
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    ids = [*ids, eos_token_id]
    if len(ids) > seq_len:
        if truncation != "head":
            raise ValueError(f"Prompt has {len(ids)} tokens > {seq_len}; no truncation")
        # Keep the beginning of the instruction and reserve the last slot for EOS.
        ids = [*ids[:seq_len - 1], eos_token_id]
    return ids

