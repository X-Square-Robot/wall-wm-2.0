import argparse
import os
import tempfile

import numpy as np
import torch

from wall_x.model.uni.runtime.config import build_model, read_config
from wall_x.model.uni.runtime.data import load_row, make_batch
from wall_x.model.uni.runtime.weights import load_weights, save_weights


def rejects(function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError('Expected input/weight validation to reject the case')


def condition_checks(model, sample, kwargs):
    action = sample['action'][:1]
    video = sample['video'][:1]
    left = model.sample(mode='tia2v', condition_action=action, **kwargs)['video_latents']
    right = model.sample(mode='tia2v', condition_action=action + 2, **kwargs)['video_latents']
    assert not torch.equal(left, right), 'tia2v ignores its action condition'
    changed_video = video.clone()
    changed_video[:, :, 1:] = -changed_video[:, :, 1:]
    left = model.sample(mode='tiv2a', condition_video=video, **kwargs)['action']
    right = model.sample(mode='tiv2a', condition_video=changed_video, **kwargs)['action']
    assert not torch.equal(left, right), 'tiv2a ignores its future video condition'
    first = model.sample(mode='ti2a', **kwargs)['action']
    joint = model.sample(mode='tiav', **kwargs)
    second = model.sample(mode='tia2v', condition_action=first, **kwargs)
    assert torch.equal(first, joint['action'])
    assert torch.equal(second['video_latents'], joint['video_latents'])
    video_only = model.sample(mode='ti2v', **kwargs)
    video_first = model.sample(mode='tiva', **kwargs)
    assert torch.equal(video_only['video_latents'], video_first['video_latents'])
    for mode in ('ti2a', 'ti2v', 'ti2va', 'tiav', 'tiva'):
        rejects(model.sample, mode=mode, condition_video=video, **kwargs)
        rejects(model.sample, mode=mode, condition_action=action, **kwargs)
    rejects(model.sample, mode='tia2v', **kwargs)
    rejects(model.sample, mode='tiv2a', **kwargs)
    bad = video.clone()
    bad[:, :, -1] = float('nan')
    rejects(model.sample, mode='tiv2a', condition_video=bad, **kwargs)
    print('Condition sensitivity, staged composition and unused-GT rejection passed')


def smoke(action_dim):
    cfg = read_config('configs/models/uni/tiny.yaml')
    cfg['model']['action_dim'] = action_dim
    torch.manual_seed(42)
    model = build_model(cfg)
    model.mot.train()
    rng = np.random.default_rng(17)
    with tempfile.TemporaryDirectory() as folder:
        frames = rng.integers(0, 256, (9, 32, 32, 3), dtype=np.uint8)
        action = rng.standard_normal((32, action_dim)).astype(np.float32)
        np.savez(os.path.join(folder, 'full.npz'), frames=frames, action=action)
        np.savez(os.path.join(folder, 'action.npz'), image=frames[0], action=action)
        np.savez(os.path.join(folder, 'video.npz'), frames=frames)
        row = dict(npz=os.path.join(folder, 'full.npz'), instruction='move object')
        action_row = dict(npz=os.path.join(folder, 'action.npz'), instruction='move object')
        video_row = dict(npz=os.path.join(folder, 'video.npz'), instruction='move object')
        np.savez(os.path.join(folder, 'invalid-action.npz'), frames=frames, action=action,
                 action_valid=np.zeros(32, dtype=bool), frame_valid=np.ones(9, dtype=bool))
        np.savez(os.path.join(folder, 'invalid-video.npz'), frames=frames, action=action,
                 frame_valid=np.array([True] + [False] * 8))
        for name, task in (('invalid-action', 'tia2v'), ('invalid-video', 'tiv2a')):
            rejects(load_row, dict(npz=os.path.join(folder, name + '.npz'), instruction='move'),
                    task, action_dim, (32, 32))
        load_row(action_row, 'ti2a', action_dim, (32, 32))
        load_row(video_row, 'ti2v', action_dim, (32, 32))
        for bad_row, task in ((action_row, 'ti2v'), (video_row, 'ti2a')):
            try:
                load_row(bad_row, task, action_dim, (32, 32))
            except ValueError:
                pass
            else:
                raise AssertionError(f'{task} accepted absent target')
        for task in ('ti2a', 'ti2va', 'ti2v', 'tia2v', 'tiv2a'):
            model.zero_grad(set_to_none=True)
            sample = make_batch([row], [task], model, (32, 32), action_dim)
            loss, metrics = model.training_loss_tva(sample, task)
            assert torch.isfinite(loss) and metrics['tva_task/' + task] == 1.0
            loss.backward()
            assert any(p.grad is not None for p in model.mot.parameters())
            print(f'D={action_dim} task={task} loss={float(loss.detach()):.5f}')
        model.zero_grad(set_to_none=True)
        tasks = ('ti2a', 'ti2va', 'ti2v', 'tia2v', 'tiv2a')
        sample = make_batch([row] * 5, tasks, model, (32, 32), action_dim)
        loss, _ = model.training_loss_tva(sample, tasks)
        loss.backward()
        assert torch.isfinite(loss)
        for task, key in (('ti2a', 'video'), ('ti2v', 'action')):
            single = make_batch([row], [task], model, (32, 32), action_dim)
            changed = dict(single)
            changed[key] = single[key].clone()
            if key == 'video':
                changed[key][:, :, 1:] = -single[key][:, :, 1:]
            else:
                changed[key] = single[key] + 20
            torch.manual_seed(789)
            before, _ = model.training_loss_tva(single, task)
            torch.manual_seed(789)
            after, _ = model.training_loss_tva(changed, task)
            assert torch.equal(before, after), f'{task} leaked unused future labels'
        model.eval()
        context, context_mask = model.encode_prompt('move object')
        image = sample['video'][:1, :, 0]
        kwargs = dict(input_image=image, context=context, context_mask=context_mask,
                      video_temporal_position_ids=sample['video_temporal_position_ids'][:1],
                      action_rope_position_ids=sample['action_rope_position_ids'][:1],
                      num_inference_steps=2, seed=7)
        for mode in ('ti2a', 'ti2va', 'ti2v', 'tia2v', 'tiv2a', 'tiav', 'tiva'):
            condition = {}
            if mode == 'tia2v':
                condition['condition_action'] = sample['action'][:1]
            if mode == 'tiv2a':
                condition['condition_video'] = sample['video'][:1]
            result = model.sample(mode=mode, **kwargs, **condition)
            assert ('action' in result) == (mode in ('ti2a', 'ti2va', 'tiv2a', 'tiav', 'tiva'))
            assert ('video_latents' in result) == (mode in ('ti2va', 'ti2v', 'tia2v', 'tiav', 'tiva'))
            print(f'D={action_dim} infer={mode} ok')
        condition_checks(model, sample, kwargs)
        with tempfile.TemporaryDirectory() as weights:
            export = os.path.join(weights, 'export')
            save_weights(model.state_dict(), export, cfg, {'test_only': True})
            other = build_model(cfg)
            load_weights(other, export)
            for key, value in model.state_dict().items():
                assert torch.equal(value, other.state_dict()[key]), key
            broken = os.path.join(weights, 'incomplete.pt')
            state = model.state_dict()
            state.pop(next(iter(state)))
            torch.save(state, broken)
            rejects(load_weights, other, broken)
    print(f'D={action_dim} smoke passed')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--action-dims', type=int, nargs='+', default=[7, 26])
    args = parser.parse_args()
    torch.set_num_threads(1)
    for action_dim in args.action_dims:
        smoke(action_dim)


if __name__ == '__main__':
    main()
