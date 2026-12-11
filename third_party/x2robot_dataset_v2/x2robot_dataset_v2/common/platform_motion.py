"""Online sample-local head/base motion gate; no new on-disk cache.

Units: metres, radians, seconds. Missing channels are assumed fixed by policy;
unreadable, malformed or nonfinite present channels are not missing channels.
"""
from collections import OrderedDict
import json
from pathlib import Path

import numpy as np

KEYS = (
    'head_rotation', 'head_yaw', 'head_pitch', 'lifting_mechanism_position',
    'car_pose', 'car_pose_odom', 'car_pose_position', 'car_pose_odom_position',
    'car_pose_rotation', 'car_pose_odom_rotation',
    'velocity_decomposed', 'velocity_decomposed_odom',
)


class PlatformMotionGate:
    def __init__(self, config):
        defaults = dict(head_rotation_rad=0.035, base_translation_m=0.01,
                        base_rotation_rad=0.035, base_speed_m_s=0.02,
                        base_yaw_speed_rad_s=0.05, lift_translation_m=0.005,
                        cache_entries=32, cache_mib=16, motion_trim_fraction=0.0)
        unknown = set(config) - set(defaults) - {'enabled'}
        if unknown:
            raise ValueError(f'Unknown platform motion settings: {sorted(unknown)}')
        defaults.update({k: v for k, v in config.items() if k != 'enabled'})
        if any(not np.isfinite(float(v)) or float(v) <= 0
               for k, v in defaults.items() if k != 'motion_trim_fraction'):
            raise ValueError('Platform motion tolerances/cache limits must be positive')
        if not 0 <= defaults['motion_trim_fraction'] < 0.25:
            raise ValueError('motion_trim_fraction must be in [0, 0.25)')
        self.cfg = defaults
        self.cache = OrderedDict()
        self.cache_bytes = 0

    @staticmethod
    def _arrays(raw):
        if isinstance(raw, dict) and 'data' in raw and not isinstance(raw['data'], list):
            raise ValueError('Invalid action data payload')
        if isinstance(raw, dict) and 'data' not in raw and not any(
                isinstance(v, list) and len(v) for v in raw.values()):
            raise ValueError('Action object contains no frame arrays')
        if isinstance(raw, dict) and isinstance(raw.get('data'), list):
            frames = raw['data']
            if not frames or not all(isinstance(f, dict) for f in frames):
                raise ValueError('Invalid action frame list')
            present = set().union(*(set(f) & set(KEYS) for f in frames))
            raw = {k: [f.get(k, float('nan')) for f in frames] for k in present}
        if not isinstance(raw, dict):
            raise ValueError('Invalid action object')
        result = {}
        for key in KEYS:
            if key in raw:
                array = np.asarray(raw[key], dtype=np.float64)
                if array.ndim == 1:
                    array = array[:, None]
                if array.ndim != 2 or not array.size:
                    raise ValueError(f'Invalid motion shape: {key}')
                result[key] = array
        return result

    def _read(self, path):
        path = Path(path)
        npy = path.with_suffix('.npy')
        meta = path.with_suffix('.npy.meta.json')
        # Use the existing raw-column sidecar when its schema is complete.
        # Otherwise inspect JSON, rather than silently interpreting a bad
        # sidecar or skipped motion column as absence of motion telemetry.
        if npy.is_file() and meta.is_file():
            try:
                info = json.loads(meta.read_text())
                if info.get('converter') != 'export_action_npy.py' or info.get('skipped_columns_count', 0):
                    raise ValueError('Incomplete/unrecognized sidecar schema')
                if info.get('source_json_size') != path.stat().st_size:
                    raise ValueError('Stale sidecar')
                matrix = np.load(npy, mmap_mode='r', allow_pickle=False)
                if matrix.ndim != 2 or tuple(info['shape']) != matrix.shape:
                    raise ValueError('Invalid sidecar shape')
                result = {}
                for col in info['columns']:
                    key = col.get('raw_key')
                    if key in KEYS:
                        lo, hi = int(col['start']), int(col['end'])
                        if not 0 <= lo < hi <= matrix.shape[1] or key in result:
                            raise ValueError('Invalid motion column')
                        result[key] = np.array(matrix[:, lo:hi], dtype=np.float64, copy=True)
                return result
            except (OSError, ValueError, KeyError, TypeError):
                pass
        return self._arrays(json.loads(path.read_text()))

    def load(self, path):
        if path in self.cache:
            self.cache.move_to_end(path)
            return self.cache[path][0]
        arrays = self._read(path)
        size = sum(a.nbytes for a in arrays.values())
        limit = self.cfg['cache_mib'] * 1024 * 1024
        if size <= limit:
            while self.cache and (len(self.cache) >= self.cfg['cache_entries'] or self.cache_bytes + size > limit):
                _, (_, old_size) = self.cache.popitem(last=False)
                self.cache_bytes -= old_size
            self.cache[path] = (arrays, size)
            self.cache_bytes += size
        return arrays

    def evaluate(self, arrays, start, stop):
        if start < 0 or stop <= start:
            return 'invalid_window'
        if not arrays:
            return 'missing_assumed_fixed'
        # A brief telemetry glitch must not mask the whole action window.
        # Keep malformed/nonfinite checks strict; trim only finite excursions.
        # Quantiles are computed per window (not episode), preserving sustained
        # motion and slow drift. Short windows use the conservative raw range.
        trim = self.cfg['motion_trim_fraction'] if stop - start >= 32 else 0.0
        def spread(x):
            lo, hi = np.quantile(x, [trim, 1 - trim], axis=0)
            return hi - lo

        def peak(x):
            return np.quantile(x, 1 - trim)
        for key, values in arrays.items():
            if stop > len(values):
                return 'invalid_motion_length'
            x = values[start:stop]
            if not np.isfinite(x).all():
                return 'invalid_motion_values'
            width = x.shape[1]
            if key == 'head_rotation':
                if width != 2:
                    return 'invalid_head_shape'
                magnitude = spread(np.unwrap(x, axis=0)).max()
                threshold = self.cfg['head_rotation_rad']
            elif key in ('head_yaw', 'head_pitch'):
                if width not in (1, 3):
                    return 'invalid_head_shape'
                # Telemetry triples are position/velocity/effort: use position.
                magnitude = spread(np.unwrap(x[:, 0]))
                threshold = self.cfg['head_rotation_rad']
            elif key == 'lifting_mechanism_position':
                if width != 1:
                    return 'invalid_lift_shape'
                magnitude = spread(x[:, 0])
                threshold = self.cfg['lift_translation_m']
            elif key.startswith('velocity_decomposed'):
                if width != 3:
                    return 'invalid_velocity_shape'
                if peak(np.linalg.norm(x[:, :2], axis=1)) > self.cfg['base_speed_m_s']:
                    return 'moving_base_speed'
                magnitude = peak(np.abs(x[:, 2]))
                threshold = self.cfg['base_yaw_speed_rad_s']
            elif key.endswith('_position'):
                if width != 3:
                    return 'invalid_base_shape'
                magnitude = np.linalg.norm(spread(x))
                threshold = self.cfg['base_translation_m']
            elif key.endswith('_rotation'):
                if width != 3:
                    return 'invalid_base_shape'
                magnitude = spread(np.unwrap(x, axis=0)).max()
                threshold = self.cfg['base_rotation_rad']
            else:  # car_pose[_odom] = [x, y, yaw]
                if width != 3:
                    return 'invalid_base_shape'
                if np.linalg.norm(spread(x[:, :2])) > self.cfg['base_translation_m']:
                    return 'moving_base_position'
                magnitude = spread(np.unwrap(x[:, 2]))
                threshold = self.cfg['base_rotation_rad']
            if magnitude > threshold:
                return 'moving_' + key
        return 'stationary'

    def check(self, json_path, start, stop):
        if json_path is None:
            return 'invalid_motion_source'
        try:
            return self.evaluate(self.load(json_path), start, stop)
        except (OSError, ValueError, TypeError, KeyError, IndexError, UnicodeError):
            return 'invalid_motion_source'
