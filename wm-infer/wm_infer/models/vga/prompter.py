import torch
import ftfy
import html
import string
import regex as re
from transformers import AutoTokenizer


def basic_clean(text):
    text = ftfy.fix_text(text)
    text = html.unescape(html.unescape(text))
    return text.strip()


def whitespace_clean(text):
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    return text


def canonicalize(text, keep_punctuation_exact_string=None):
    text = text.replace("_", " ")
    if keep_punctuation_exact_string:
        text = keep_punctuation_exact_string.join(
            part.translate(str.maketrans("", "", string.punctuation))
            for part in text.split(keep_punctuation_exact_string)
        )
    else:
        text = text.translate(str.maketrans("", "", string.punctuation))
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


class HuggingfaceTokenizer:

    def __init__(self, name, seq_len=None, clean=None, **kwargs):
        assert clean in (None, "whitespace", "lower", "canonicalize")
        self.name = name
        self.seq_len = seq_len
        self.clean = clean

        # init tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(name, **kwargs)
        self.vocab_size = self.tokenizer.vocab_size

    def __call__(self, sequence, **kwargs):
        return_mask = kwargs.pop("return_mask", False)

        # arguments
        _kwargs = {"return_tensors": "pt"}
        if self.seq_len is not None:
            _kwargs.update(
                {
                    "padding": "max_length",
                    "truncation": True,
                    "max_length": self.seq_len,
                }
            )
        _kwargs.update(**kwargs)

        # tokenization
        if isinstance(sequence, str):
            sequence = [sequence]
        if self.clean:
            sequence = [self._clean(u) for u in sequence]
        ids = self.tokenizer(sequence, **_kwargs)

        # output
        if return_mask:
            return ids.input_ids, ids.attention_mask
        else:
            return ids.input_ids

    def _clean(self, text):
        if self.clean == "whitespace":
            text = whitespace_clean(basic_clean(text))
        elif self.clean == "lower":
            text = whitespace_clean(basic_clean(text)).lower()
        elif self.clean == "canonicalize":
            text = canonicalize(basic_clean(text))
        return text


def encode_with_length_trimming(
    text_encoder,
    ids: torch.Tensor,
    mask: torch.Tensor,
    *,
    pad_to: int,
    multiple_of: int = 8,
) -> torch.Tensor:
    """Run a T5-style ``text_encoder(ids, mask)`` on only the batch's real
    token span and pad the result back to ``pad_to`` positions with zeros.

    The tokenizer pads every prompt to a fixed length (512 for Wan's umT5),
    and the encoder's cost is linear in that length: at batch 16 that is
    8192 token-positions through a 5.7B-parameter encoder for prompts that
    are typically a few dozen tokens long. Because the encoder masks padded
    keys, a real token's output does not depend on how many padding
    positions follow it, so encoding ``ids[:, :L]`` with ``L =
    round_up(max real length, multiple_of)`` is exact -- pinned against the
    untrimmed call on a real ``WanTextEncoder``. Rows past each prompt's own length
    are zeroed (the previous per-row ``prompt_emb[i, v:] = 0`` loop, without
    its per-row device syncs), and the output keeps the ``[B, pad_to, dim]``
    shape every downstream cross-attention expects. Works for any
    vocabulary or prompt distribution -- nothing is cached or keyed by text.
    """
    if ids.ndim != 2 or mask.shape != ids.shape:
        raise ValueError(
            f"ids/mask must both be [B, T], got {tuple(ids.shape)} / {tuple(mask.shape)}"
        )
    full_len = int(ids.shape[1])
    seq_lens = mask.gt(0).sum(dim=1).long()
    max_len = int(seq_lens.max().item()) if full_len > 0 else 0
    max_len = max(multiple_of, -(-max_len // multiple_of) * multiple_of)
    max_len = min(max_len, full_len)
    emb = text_encoder(ids[:, :max_len], mask[:, :max_len])
    keep = (
        torch.arange(max_len, device=emb.device)[None, :]
        < seq_lens.to(emb.device)[:, None]
    )
    emb = torch.where(
        keep[..., None], emb, torch.zeros((), dtype=emb.dtype, device=emb.device)
    )
    if pad_to > max_len:
        emb = torch.nn.functional.pad(emb, (0, 0, 0, pad_to - max_len))
    return emb



class WanPrompter:
    def __init__(self, tokenizer_path, text_encoder):
        self.tokenizer = HuggingfaceTokenizer(name=str(tokenizer_path), seq_len=512, clean="whitespace")
        self.text_encoder = text_encoder

    def encode_prompt(self, prompt, *, device):
        ids, mask = self.tokenizer(prompt, return_mask=True, add_special_tokens=True)
        return encode_with_length_trimming(self.text_encoder, ids.to(device), mask.to(device), pad_to=ids.shape[1])
