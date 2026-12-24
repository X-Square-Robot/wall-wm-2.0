import ast
import hashlib
from pathlib import Path
import tomllib


ROOT = Path(__file__).resolve().parents[1]


def test_copied_fsdp2_helpers_have_a_shipped_license():
    notice = (ROOT / 'third_party/dmuon/NOTICE').read_text()
    copied = notice.split('Incorporated / adapted code', 1)[1]
    copied = copied.split('Design inspiration (no code incorporated)', 1)[0]
    assert 'PyTorch — FSDP2 copied utilities' in copied
    for name in (
        'alloc_storage', 'free_storage', 'unsafe_setattr_param',
        'set_requires_grad_if_needed',
    ):
        assert name in copied
    assert 'v2.7.0' in copied
    assert 'third_party/pytorch/LICENSE' in copied
    license_text = (ROOT / 'third_party/pytorch/LICENSE').read_text()
    assert 'Redistribution and use in source and binary forms' in license_text
    assert 'THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS' in license_text


def test_fsdp2_copied_statements_match_the_public_pinned_revision():
    # Pinned from the public PyTorch v2.7.0 _fsdp_param.py. These hashes cover
    # executable statements, not the added local integration docstrings.
    expected = {
        'alloc_storage': '602f0c17ef5317f28987dfdd38fdab03b0540084f9c6391bd3d6058ccc0ab203',
        'free_storage': 'e05761e85bd78de37ac9b56f6a8c94d94d321552bf8635259551bfa24cde2a56',
        'unsafe_setattr_param': 'e86195ca101b4f90bdb4338ee2c6b35678f5b1310c823d652b4855dccdc61fc2',
        'set_requires_grad_if_needed': '7a4d82eebc754a1e2b6d23850fb6814b1d5ccf78dacd2f3e02d65a1f8a3770eb',
    }
    tree = ast.parse((ROOT / 'third_party/dmuon/dmuon/_core/internal_utils.py').read_text())
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    for name, expected_hash in expected.items():
        function = functions[name]
        assert isinstance(function.body[0], ast.Expr), name
        statement = ast.dump(ast.Module(body=function.body[1:], type_ignores=[]), include_attributes=False)
        assert hashlib.sha256(statement.encode()).hexdigest() == expected_hash, name


def test_bundled_component_licenses_are_distribution_metadata():
    with (ROOT / 'pyproject.toml').open('rb') as stream:
        project = tomllib.load(stream)['project']
    assert {
        'third_party/dmuon/LICENSE',
        'third_party/dmuon/NOTICE',
        'third_party/cameractrl/LICENSE',
        'third_party/pytorch/LICENSE',
        'third_party/fused-muon/LICENSE',
        'third_party/diffsynth-studio/LICENSE',
    } <= set(project['license-files'])
    for relative in project['license-files']:
        assert (ROOT / relative).is_file(), relative
