import numpy as np
import torch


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


def pixel_tensor(pixels, *, normalized, field):
    """Convert HWC or THWC RGB to CHW or CTHW in the model's [-1, 1] range."""
    if normalized:
        # FP32 antialiased interpolation of saturated uint8 can reach 1 + 2 ULPs.
        # Keep those original bits when passing the mosaic to the model.
        limit = 1.0 + 4 * np.finfo(np.float32).eps
        if (pixels.dtype != np.float32 or not pixels.size
                or not (-limit <= pixels.min() and pixels.max() <= limit)):
            raise ValueError(f'{field} must contain finite RGB float32 values in [-1, 1]')
    elif pixels.dtype != np.uint8:
        raise ValueError(f'{field} must contain RGB uint8 values')
    value = torch.from_numpy(pixels.copy()).movedim(-1, 0)
    # A frozen mosaic is channels-first when the VAE casts it to BF16.
    return value.contiguous() if normalized else value.float() / 255.0 * 2.0 - 1.0


def history_arrays(archive, history, image_size, *, normalized=False):
    keys = set(archive)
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
    valid = np.asarray(archive['history_valid'])
    temporal_ids = np.asarray(archive['history_temporal_ids'])
    episode_positions = np.asarray(archive['history_episode_positions'])
    current_position = np.asarray(archive['history_current_episode_position'])
    if valid.dtype.kind not in 'biuf' or not ((valid == 0) | (valid == 1)).all():
        raise ValueError('history_valid must contain only boolean or binary 0/1 values')
    valid = valid.astype(bool)
    if frames.shape != (5, *image_size, 3):
        raise ValueError('history_frames must be [5,H,W,3]')
    if valid.shape != (5,) or temporal_ids.shape != (5,):
        raise ValueError('history_valid and history_temporal_ids must be [5]')
    if episode_positions.shape != (5,) or current_position.shape != ():
        raise ValueError('history episode positions must be [5] plus scalar current position')
    if temporal_ids.dtype.kind not in 'iuf' or not np.isfinite(temporal_ids).all():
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
        if normalized:
            # The frozen encoder indexes its integer RoPE table for sparse H5.
            temporal_ids = temporal_ids.astype(np.int64, copy=False)
        # V03 repeats the first observation in masked slots, which the model crops.
        if not normalized and np.any(frames[~valid] != 0):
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
    value = pixel_tensor(frames, normalized=normalized, field='history_frames')
    return dict(video_history=value.contiguous(),
                video_history_valid_mask=torch.from_numpy(valid.copy()),
                video_history_valid_len=torch.tensor(int(valid.sum())),
                video_history_frame_indices=torch.from_numpy(temporal_ids.copy()))


def load_history(path, history, image_size, *, normalized=False):
    with np.load(path, allow_pickle=False) as archive:
        return history_arrays(archive, history, image_size, normalized=normalized)
