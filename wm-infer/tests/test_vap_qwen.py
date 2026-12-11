from types import SimpleNamespace

import pytest
import torch

from wm_infer.models.vap.base.qwen35_online import Qwen35OnlinePrompter
from wm_infer.models.vap.runtime import Runtime


@pytest.mark.parametrize(("tokens", "expected"), [([], [3]), ([1, 2], [1, 2, 3]), ([1, 2, 4, 5], [1, 2, 4, 3])])
def test_encode_text_reuses_token_ids(tokens, expected):
    calls = []

    def encode(prompt, *, add_special_tokens):
        assert not add_special_tokens
        calls.append(prompt)
        return tokens

    class EchoTokens(torch.nn.Module):
        def forward(self, *, input_ids, **kwargs):
            return SimpleNamespace(last_hidden_state=input_ids.unsqueeze(-1).float())

    config = SimpleNamespace(text_feature_seq_len=4, text_feature_hidden_dim=1,
                             qwen35_truncation="head", qwen35_encode_micro_batch=1,
                             prompt_template=None, prompt_priority_order=None)
    prompter = Qwen35OnlinePrompter(config)
    prompter.device = torch.device("cpu")
    prompter.text_encoder = EchoTokens()
    prompter.tokenizer = SimpleNamespace(eos_token_id=3, encode=encode)
    runtime = SimpleNamespace(model=SimpleNamespace(config=config, prompter=prompter),
                              device=prompter.device, dtype=torch.float32)

    text = Runtime.encode_text(runtime, "  pick  ")
    padding = config.text_feature_seq_len - len(expected)
    assert calls == ["pick"]
    assert text.hidden_states.dtype == torch.float32
    assert text.hidden_states[0, :, 0].tolist() == expected + [0] * padding
    assert text.valid_mask.tolist() == [[True] * len(expected) + [False] * padding]


def test_optional_planner_kernels_do_not_change_vap_text(tmp_path, monkeypatch):
    qwen = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    from transformers import AutoTokenizer

    config = qwen.Qwen3_5TextConfig(
        vocab_size=16, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, head_dim=16, layer_types=["linear_attention"],
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8,
    )
    monkeypatch.setattr(qwen, "FusedRMSNormGated", None)
    monkeypatch.setattr(qwen, "chunk_gated_delta_rule", None)
    monkeypatch.setattr(qwen, "causal_conv1d_fn", None)
    model = qwen.Qwen3_5TextModel(config)
    with torch.no_grad():
        model.layers[0].linear_attn.norm.weight.copy_(torch.linspace(0.5, 1.5, 8))
    model.save_pretrained(tmp_path)
    tokenizer = SimpleNamespace(eos_token_id=3, encode=lambda *args, **kwargs: [1, 2])
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer)
    settings = SimpleNamespace(qwen35_model_path=tmp_path, text_feature_seq_len=4,
                               text_feature_hidden_dim=32, qwen35_encode_micro_batch=1)
    expected = Qwen35OnlinePrompter(settings).encode_prompt("pick")

    def fused(*args, **kwargs):
        pytest.fail("VAP dispatched to an optional kernel")

    monkeypatch.setattr(qwen, "chunk_gated_delta_rule", fused)
    monkeypatch.setattr(qwen, "causal_conv1d_fn", fused)
    load = qwen.Qwen3_5TextModel.from_pretrained

    def load_with_fused_norm(*args, **kwargs):
        model, info = load(*args, **kwargs)
        block = model.layers[0].linear_attn
        weight = block.norm.weight
        block.norm = torch.nn.Module()
        block.norm.weight = weight
        return model, info

    monkeypatch.setattr(qwen.Qwen3_5TextModel, "from_pretrained", load_with_fused_norm)
    actual = Qwen35OnlinePrompter(settings).encode_prompt("pick")
    assert torch.equal(expected.hidden_states, actual.hidden_states)
    assert torch.equal(expected.valid_mask, actual.valid_mask)
    assert qwen.Qwen3_5GatedDeltaNet(config, layer_idx=0).chunk_gated_delta_rule is fused
