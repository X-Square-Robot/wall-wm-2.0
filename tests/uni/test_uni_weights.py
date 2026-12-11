"""Synthetic regression for the historical minimal checkpoint container."""
import hashlib
import json
from pathlib import Path
import struct

import pytest
import torch

from wall_x.model.uni.runtime.weights import load_weights, save_weights


def test_historical_minimal_container_loads_exactly_and_new_format_is_uni(tmp_path):
    model = torch.nn.Linear(3, 2)
    with torch.no_grad():
        model.weight.copy_(torch.arange(6).reshape(2, 3) / 10)
        model.bias.copy_(torch.tensor([0.25, -0.5]))
    checkpoint = tmp_path / "historical"
    save_weights(model.state_dict(), str(checkpoint), {"tiny": True}, {"test": True})
    tensor_path = checkpoint / "model.safetensors"
    raw = tensor_path.read_bytes()
    header_size = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + header_size])
    assert header["__metadata__"]["format"] == "uni-minimal-v1"
    header["__metadata__"]["format"] = "legacy-minimal-v1"
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    tensor_path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + raw[8 + header_size:])
    (checkpoint / "COMPLETE").write_text("legacy-minimal-v1\n")
    hashes = json.loads((checkpoint / "sha256.json").read_text())
    hashes["model.safetensors"] = hashlib.sha256(tensor_path.read_bytes()).hexdigest()
    (checkpoint / "sha256.json").write_text(json.dumps(hashes))

    restored = torch.nn.Linear(3, 2)
    load_weights(restored, str(checkpoint))
    for name, expected in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], expected, rtol=0, atol=0)

    (checkpoint / "config.json").write_text('{"tiny": false}')
    with pytest.raises(ValueError, match="Checkpoint digest mismatch"):
        load_weights(torch.nn.Linear(3, 2), str(checkpoint))


def _load_weights_module(path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("uni_weights_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_training_and_inference_checkpoint_readers_are_cross_compatible(tmp_path):
    from wall_x.model.uni.runtime.weights import load_weights as training_load
    from wall_x.model.uni.runtime.weights import save_weights as training_save

    root = Path(__file__).parents[2]
    inference = _load_weights_module(
        root / "wm-infer/wm_infer/models/uni/weights.py")

    class Outer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mot = torch.nn.Linear(3, 2)

    source = Outer()
    with torch.no_grad():
        source.mot.weight.copy_(torch.arange(6).reshape(2, 3) / 10)
        source.mot.bias.copy_(torch.tensor([0.25, -0.5]))
    reference = {key: value.detach().clone()
                 for key, value in source.state_dict().items()}

    for writer, reader, tag in (
            (training_save, inference.load_weights, "training-to-inference"),
            (inference.save_weights, training_load, "inference-to-training")):
        checkpoint = tmp_path / tag
        writer(reference, str(checkpoint), {"tiny": True}, {"test": tag})
        restored = Outer()
        reader(restored, str(checkpoint))
        for name, expected in reference.items():
            torch.testing.assert_close(
                restored.state_dict()[name], expected, rtol=0, atol=0)
