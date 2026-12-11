import argparse
import json
import os

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='demo')
    parser.add_argument('--height', type=int, default=384)
    parser.add_argument('--width', type=int, default=320)
    parser.add_argument('--action-dim', type=int, default=26)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--history', choices=['none', 'sparse', 'anchor_recent'], default='none')
    parser.add_argument('--task', default='DESKTOP_pick_items_into_basket')
    args = parser.parse_args()
    if args.height <= 0 or args.width <= 0 or args.action_dim <= 0:
        parser.error('height, width and action-dim must be positive')
    os.makedirs(args.output, exist_ok=False)
    rng = np.random.default_rng(args.seed)
    rows = []
    for index in range(4):
        base = rng.integers(0, 256, size=(args.height, args.width, 3), dtype=np.uint8)
        frames = np.stack([np.roll(base, shift=(index + time) % 8, axis=1) for time in range(9)])
        action = rng.standard_normal((32, args.action_dim)).astype(np.float32) * 0.1
        path = f'sample-{index:02d}.npz'
        values = dict(frames=frames, action=action,
                      action_valid=np.ones(32, bool), frame_valid=np.ones(9, bool))
        if args.history != 'none':
            current = 64 + index * 32
            positions = current + np.array([-160, -128, -96, -64, -32])
            if args.history == 'sparse':
                valid = positions >= 0
                history = np.zeros((5, args.height, args.width, 3), dtype=np.uint8)
                for slot in np.flatnonzero(valid):
                    history[slot] = np.roll(base, int(positions[slot]) % 8, axis=0)
                temporal_ids = np.array([0, 8, 16, 24, 32], dtype=np.int64)
            else:
                positions = np.maximum(positions, 0)
                positions[0] = 0
                valid = np.ones(5, dtype=bool)
                history = np.stack([np.roll(base, int(position) % 8, axis=0)
                                    for position in positions])
                temporal_ids = 40.0 - (current - positions) / 4.0
            values.update(history_frames=history, history_valid=valid,
                          history_temporal_ids=temporal_ids,
                          history_episode_positions=positions,
                          history_current_episode_position=np.array(current, dtype=np.int64))
        np.savez_compressed(os.path.join(args.output, path), **values)
        rows.append(dict(npz=path, task=args.task,
                         instruction=f'move the object to target {index}'))
    with open(os.path.join(args.output, 'full.jsonl'), 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row) + '\n')
    side_values = {key: value for key, value in values.items()
                   if key.startswith('history_')}
    np.savez_compressed(os.path.join(args.output, 'image-action.npz'),
                        image=frames[0], action=action, **side_values)
    np.savez_compressed(os.path.join(args.output, 'video-only.npz'),
                        frames=frames, **side_values)
    for name, path in (('ti2a', 'image-action.npz'), ('ti2v', 'video-only.npz')):
        with open(os.path.join(args.output, name + '.jsonl'), 'w', encoding='utf-8') as f:
            f.write(json.dumps(dict(npz=path, task=args.task,
                                    instruction='move the object to target')) + '\n')
    np.save(os.path.join(args.output, 'input-image.npy'), frames[0])
    np.save(os.path.join(args.output, 'condition-action.npy'), action)
    np.save(os.path.join(args.output, 'condition-video.npy'), frames)
    print(f'Demo data: {args.output}')


if __name__ == '__main__':
    main()
