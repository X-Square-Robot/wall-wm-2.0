import hashlib
import json
import os

import numpy as np
import torch

from .uni import TASK_ROLES


def action_stats(spec, action_dim):
    if spec == 'identity' or spec == {'type': 'identity'}:
        return None, None
    if not isinstance(spec, dict) or spec.get('type') != 'affine':
        raise ValueError('action_normalization must be identity or affine with mean/std')
    mean = np.asarray(spec['mean'], dtype=np.float32)
    std = np.asarray(spec['std'], dtype=np.float32)
    if mean.shape != (action_dim,) or std.shape != (action_dim,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError('action normalization mean/std must be D values and std > 0')
    return mean, std


def normalize_action(action, spec, action_dim):
    mean, std = action_stats(spec, action_dim)
    return action if mean is None else (action - mean) / std


def denormalize_action(action, spec, action_dim):
    mean, std = action_stats(spec, action_dim)
    return action if mean is None else action * std + mean


def load_instruction_table(path, expected_sha256):
    with open(path, 'rb') as f:
        content = f.read()
    actual_sha256 = hashlib.sha256(content).hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f'Instruction table SHA256 mismatch: expected {expected_sha256}, got {actual_sha256}')
    table = json.loads(content)
    if (not isinstance(table, dict) or not table
            or not all(isinstance(key, str) and key.strip()
                       and isinstance(value, str) and value.strip()
                       for key, value in table.items())):
        raise ValueError('Instruction table must be a nonempty string-to-string mapping')
    return table


def instruction_for_task(task, table):
    if not isinstance(task, str) or not task.startswith('DESKTOP_'):
        raise ValueError(f'Expected task with DESKTOP_ prefix, got {task!r}')
    key = task.removeprefix('DESKTOP_')
    if key not in table:
        raise ValueError(f'Task {task!r} is absent from the frozen instruction table')
    return table[key]


def read_manifest(path, instruction_table=None, instruction_sha256=None):
    if (instruction_table is None) != (instruction_sha256 is None):
        raise ValueError('instruction_table and instruction_sha256 must be set together')
    table = (load_instruction_table(instruction_table, instruction_sha256)
             if instruction_table is not None else None)
    root = os.path.dirname(os.path.abspath(path))
    with open(path, encoding='utf-8') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        raise ValueError(f'Empty manifest: {path}')
    for row in rows:
        if table is not None:
            row['instruction'] = instruction_for_task(row.get('task'), table)
        elif not isinstance(row.get('instruction'), str) or not row['instruction']:
            raise ValueError('Every JSONL row needs nonempty instruction')
        if not isinstance(row.get('npz'), str):
            raise ValueError('Every JSONL row needs npz path')
        row['npz'] = os.path.join(root, row['npz'])
    return rows


def history_arrays(archive, history, image_size):
    keys = set(archive.files)
    num_history = int((history or {}).get('num_history_frames', 0))
    history_keys = {'history_frames', 'history_valid', 'history_temporal_ids',
                    'history_episode_positions', 'history_current_episode_position'}
    present_history = history_keys & keys
    if not num_history:
        if present_history:
            raise ValueError('H0 data must not contain history fields')
        return None
    if num_history != 5:
        raise ValueError('History data supports H0 or H5')
    missing = sorted(history_keys - keys)
    if missing:
        raise ValueError(f'H5 data is missing history fields: {missing}')
    frames = archive['history_frames']
    valid = archive['history_valid'].astype(bool)
    temporal_ids = archive['history_temporal_ids']
    episode_positions = archive['history_episode_positions']
    current_position = archive['history_current_episode_position']
    if frames.shape != (5, *image_size, 3) or frames.dtype != np.uint8:
        raise ValueError('history_frames must be uint8 [5,H,W,3]')
    if valid.shape != (5,) or temporal_ids.shape != (5,):
        raise ValueError('history_valid and history_temporal_ids must be [5]')
    if episode_positions.shape != (5,) or current_position.shape != ():
        raise ValueError('history episode positions must be [5] plus scalar current position')
    if not np.isfinite(temporal_ids).all():
        raise ValueError('history_temporal_ids must be finite')
    if (not np.isfinite(current_position)
            or float(current_position) != int(current_position)
            or not np.isfinite(episode_positions).all()
            or not np.equal(episode_positions, episode_positions.astype(np.int64)).all()):
        raise ValueError('history episode positions must be finite integers')
    current_position = int(current_position)
    episode_positions = episode_positions.astype(np.int64)
    if current_position < 0:
        raise ValueError('history current episode position must be non-negative')
    if (episode_positions[valid] > current_position).any():
        raise ValueError('history contains a future frame')
    sampling = history['history_sampling']
    if sampling == 'sparse':
        expected_valid = np.arange(5) >= 5 - int(valid.sum())
        expected_positions = current_position + np.array([-160, -128, -96, -64, -32])
        if not np.array_equal(valid, expected_valid):
            raise ValueError('sparse H5 history_valid must be left padded')
        if not np.array_equal(episode_positions, expected_positions):
            raise ValueError('sparse H5 episode positions must be current-160..current-32')
        if not np.array_equal(valid, episode_positions >= 0):
            raise ValueError('sparse H5 valid mask must match non-negative episode positions')
        if not np.array_equal(temporal_ids, np.array([0, 8, 16, 24, 32])):
            raise ValueError('sparse H5 RoPE IDs must be [0,8,16,24,32]')
        if np.any(frames[~valid] != 0):
            raise ValueError('invalid sparse history frames must be zero')
    elif sampling == 'anchor_recent':
        expected_positions = np.maximum(
            current_position + np.array([-160, -128, -96, -64, -32]), 0)
        expected_positions[0] = 0
        if not valid.all():
            raise ValueError('anchor_recent H5 requires five valid frames')
        if not np.array_equal(episode_positions, expected_positions):
            raise ValueError('anchor_recent positions must be anchor + clamped recent slots')
        for slot in range(1, 5):
            earlier = np.flatnonzero(episode_positions[:slot] == episode_positions[slot])
            if len(earlier) and not np.array_equal(frames[slot], frames[earlier[0]]):
                raise ValueError('repeated anchor_recent positions must repeat identical pixels')
        expected_ids = 40.0 - (current_position - episode_positions) / 4.0
        if not np.array_equal(temporal_ids.astype(np.float64), expected_ids):
            raise ValueError('anchor_recent RoPE IDs must be 40-age/4')
    else:
        raise ValueError(f'Unexpected history sampling: {sampling}')
    value = torch.from_numpy(frames.copy()).float().permute(3, 0, 1, 2) / 255.0 * 2.0 - 1.0
    return dict(video_history=value.contiguous(),
                video_history_valid_mask=torch.from_numpy(valid.copy()),
                video_history_valid_len=torch.tensor(int(valid.sum())),
                video_history_frame_indices=torch.from_numpy(temporal_ids.copy()))


def load_history(path, history, image_size):
    with np.load(path, allow_pickle=False) as archive:
        return history_arrays(archive, history, image_size)


def load_row(row, task, action_dim, image_size, normalization='identity', history=None):
    if task not in TASK_ROLES:
        raise ValueError(f'Unexpected task: {task}')
    with np.load(row['npz'], allow_pickle=False) as archive:
        keys = set(archive.files)
        if 'frames' in keys:
            frames = archive['frames']
            if frames.shape != (9, *image_size, 3) or frames.dtype != np.uint8:
                raise ValueError(f"{row['npz']} frames must be uint8 [9,{image_size[0]},{image_size[1]},3]")
        elif 'image' in keys:
            image = archive['image']
            if image.shape != (*image_size, 3) or image.dtype != np.uint8:
                raise ValueError(f"{row['npz']} image must be uint8 [{image_size[0]},{image_size[1]},3]")
            frames = np.repeat(image[None], 9, axis=0)
        else:
            raise ValueError(f"{row['npz']} needs frames or image")
        need_video = TASK_ROLES[task][0] or task == 'tiv2a'
        need_action = TASK_ROLES[task][1] or task == 'tia2v'
        if need_video and 'frames' not in keys:
            raise ValueError(f'{task} needs all 9 video frames in {row["npz"]}')
        if need_action and 'action' not in keys:
            raise ValueError(f'{task} needs action [32,{action_dim}] in {row["npz"]}')
        if 'action' in keys:
            action = archive['action'].astype(np.float32)
            if action.shape != (32, action_dim):
                raise ValueError(f'{row["npz"]} action shape {action.shape} != (32,{action_dim})')
            finite = np.isfinite(action)
            dof = archive['action_dof_mask'].astype(bool) if 'action_dof_mask' in keys else np.ones_like(finite)
            if dof.shape != action.shape:
                raise ValueError('action_dof_mask must be [32,D]')
            dof &= finite
            action_valid = archive['action_valid'].astype(bool) if 'action_valid' in keys else np.ones(32, dtype=bool)
            if action_valid.shape != (32,):
                raise ValueError('action_valid must be [32]')
            action_valid &= dof.any(axis=1)
            dof &= action_valid[:, None]
            action = np.nan_to_num(action, nan=0.0, posinf=0.0, neginf=0.0)
            action = normalize_action(action, normalization, action_dim)
            action[~dof] = 0.0
        else:
            action = np.zeros((32, action_dim), dtype=np.float32)
            dof = np.zeros((32, action_dim), dtype=bool)
            action_valid = np.zeros(32, dtype=bool)
        if 'frame_valid' in keys:
            frame_valid = archive['frame_valid'].astype(bool)
            if frame_valid.shape != (9,):
                raise ValueError('frame_valid must be [9]')
        elif 'frames' not in keys:
            frame_valid = np.array([True] + [False] * 8)
        elif 'action' in keys:
            frame_valid = np.array([True] + [bool(action_valid[i * 4 - 1]) for i in range(1, 9)])
        else:
            frame_valid = np.ones(9, dtype=bool)
        if not frame_valid[0]:
            raise ValueError('initial frame must be valid')
        if need_video and not frame_valid[1:].any():
            raise ValueError(f'{task} needs at least one valid future frame')
        if need_action and not action_valid.any():
            raise ValueError(f'{task} needs at least one valid action')
        history_value = history_arrays(archive, history, image_size)
    video = torch.from_numpy(frames.copy()).float().permute(3, 0, 1, 2) / 255.0 * 2.0 - 1.0
    sample = dict(video=video.contiguous(), action=torch.from_numpy(action.copy()),
                  action_is_pad=torch.from_numpy(~action_valid.copy()),
                  action_dof_mask=torch.from_numpy(dof.copy()),
                  image_is_pad=torch.from_numpy(~frame_valid.copy()),
                  prompt=row['instruction'])
    if history_value is not None:
        sample.update(history_value)
    return sample


def make_batch(rows, tasks, model, image_size, action_dim, normalization='identity',
               encode_prompt=True, pin_memory=False):
    history = dict(num_history_frames=model.num_history_frames,
                   history_sampling=model.history_sampling)
    samples = [load_row(row, task, action_dim, image_size, normalization, history)
               for row, task in zip(rows, tasks)]
    result = {key: torch.stack([sample[key] for sample in samples])
              for key in ('video', 'action', 'action_is_pad', 'action_dof_mask', 'image_is_pad')}
    if model.num_history_frames:
        result.update({key: torch.stack([sample[key] for sample in samples]) for key in (
            'video_history', 'video_history_valid_mask', 'video_history_valid_len',
            'video_history_frame_indices')})
        result['video_temporal_position_ids'] = torch.tensor(
            [40, 44, 48], dtype=torch.long).repeat(len(samples), 1)
        action_offset = 40.0
    else:
        result['video_temporal_position_ids'] = torch.tensor(
            [0, 4, 8], dtype=torch.long).repeat(len(samples), 1)
        action_offset = 0.0
    result['action_rope_position_ids'] = torch.zeros(len(samples), 32, 3)
    result['action_rope_position_ids'][:, :, 0] = action_offset + torch.arange(1, 33).float() / 4.0
    prompts = [sample['prompt'] for sample in samples]
    if encode_prompt:
        result['context'], result['context_mask'] = model.encode_prompt(prompts)
    else:
        result['prompts'] = prompts
    if model.vae_latent_cache_size:
        cache_keys = []
        for row in rows:
            stat = os.stat(row['npz'])
            cache_keys.append(f"{os.path.abspath(row['npz'])}:{stat.st_mtime_ns}:{stat.st_size}")
        result['cache_keys'] = cache_keys
    if pin_memory:
        result = {key: value.pin_memory() if torch.is_tensor(value) else value
                  for key, value in result.items()}
    return result


__all__ = ['load_instruction_table', 'instruction_for_task', 'read_manifest',
           'load_row', 'make_batch', 'load_history',
           'normalize_action', 'denormalize_action']
