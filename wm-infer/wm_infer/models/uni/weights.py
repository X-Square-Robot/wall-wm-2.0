import hashlib
import json
import os

import torch
from safetensors.torch import load_file, save_file


IGNORED_FROZEN_PREFIXES = (
    'vae.', 'text_encoder.', 'chunk_ar.vae.', 'chunk_ar.text_encoder.',
    'proprio_encoder.', 'action_obs_visual_proj.',
    'chunk_ar.proprio_encoder.', 'chunk_ar.action_obs_visual_proj.',
)


def canonical_weights(source):
    mapped = {}
    for key, value in source.items():
        if any(key.startswith(prefix) for prefix in IGNORED_FROZEN_PREFIXES):
            continue
        if key.startswith('chunk_ar.dit.'):
            key = 'mot.' + key[len('chunk_ar.dit.'):]
        elif key.startswith('chunk_ar.video_expert.'):
            key = 'mot.mixtures.video.' + key[len('chunk_ar.video_expert.'):]
        elif key.startswith('chunk_ar.action_expert.'):
            key = 'mot.mixtures.action.' + key[len('chunk_ar.action_expert.'):]
        elif key.startswith('chunk_ar.mot.'):
            key = key[len('chunk_ar.'):]
        if key == '_tva_sample_cursor':
            continue
        if key in mapped:
            raise ValueError(f'Duplicate canonical checkpoint key: {key}')
        mapped[key] = value
    return mapped


def load_weights(model, path):
    if os.path.isdir(path):
        if not os.path.isfile(os.path.join(path, 'COMPLETE')):
            raise ValueError(f'Incomplete exported checkpoint: {path}')
        with open(os.path.join(path, 'sha256.json'), encoding='utf-8') as f:
            hashes = json.load(f)
        if set(hashes) != {'model.safetensors', 'config.json', 'provenance.json'}:
            raise ValueError('Export digest manifest must cover model, config and provenance exactly')
        for name, expected_hash in hashes.items():
            if digest_file(os.path.join(path, name)) != expected_hash:
                raise ValueError(f'Checkpoint digest mismatch: {name}')
        path = os.path.join(path, 'model.safetensors')
    if path.endswith('.safetensors'):
        source = load_file(path, device='cpu')
    else:
        source = torch.load(path, map_location='cpu', weights_only=True)
        if 'state_dict' in source:
            source = source['state_dict']
        elif 'model' in source:
            source = source['model']
    source = canonical_weights(source)
    expected = model.state_dict()
    missing = sorted(set(expected) - set(source))
    extra = sorted(set(source) - set(expected))
    bad_shape = [(key, tuple(source[key].shape), tuple(expected[key].shape))
                 for key in set(source) & set(expected)
                 if tuple(source[key].shape) != tuple(expected[key].shape)]
    if missing or extra or bad_shape:
        raise ValueError(f'Incompatible Uni weights: missing={missing[:12]}, '
                         f'extra={extra[:12]}, shape={bad_shape[:12]}')
    model.load_state_dict(source, strict=True)
    return path


def save_weights(state, path, cfg, provenance):
    if os.path.exists(path) or os.path.exists(path + '.writing'):
        raise FileExistsError(path)
    writing = path + '.writing'
    os.makedirs(writing)
    state = canonical_weights(state)
    state = {key: value.detach().cpu().contiguous() for key, value in state.items()}
    save_file(state, os.path.join(writing, 'model.safetensors'),
              metadata={'format': 'uni-minimal-v1'})
    with open(os.path.join(writing, 'config.json'), 'w', encoding='utf-8') as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    with open(os.path.join(writing, 'provenance.json'), 'w', encoding='utf-8') as f:
        json.dump(provenance, f, ensure_ascii=False, indent=2)
    names = ('model.safetensors', 'config.json', 'provenance.json')
    with open(os.path.join(writing, 'sha256.json'), 'w', encoding='utf-8') as f:
        json.dump({name: digest_file(os.path.join(writing, name)) for name in names}, f, indent=2)
    with open(os.path.join(writing, 'COMPLETE'), 'w', encoding='utf-8') as f:
        f.write('uni-minimal-v1\n')
    os.rename(writing, path)


def digest_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


__all__ = ['load_weights', 'save_weights', 'canonical_weights']
