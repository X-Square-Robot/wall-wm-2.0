import torch
from wall_x.model.vga.mot.supervision_reduction import action_supervision_scale
from wall_x.model.vga.mot.video_loss_pad_mask import compute_weighted_action_loss


def test_video_only_rows_do_not_dilute_action_gradient():
    pred = torch.ones(3, 4, 20, requires_grad=True)
    mask = torch.zeros_like(pred, dtype=torch.bool)
    mask[0] = True
    pad = ~mask.any(-1)
    scale, fraction = action_supervision_scale(pad, mask, pred)
    loss = compute_weighted_action_loss(pred, torch.zeros_like(pred), torch.ones(3), pad, mask) * scale
    loss.backward()
    assert torch.allclose(loss, torch.tensor(1.))
    assert torch.allclose(fraction, torch.tensor(1/3))
    assert pred.grad[1:].count_nonzero() == 0
    assert torch.allclose(pred.grad[0], torch.full((4,20), 2/80))


def test_all_video_only_is_finite_differentiable_zero():
    pred = torch.ones(2, 4, 20, requires_grad=True)
    mask = torch.zeros_like(pred, dtype=torch.bool)
    pad = ~mask.any(-1)
    scale, fraction = action_supervision_scale(pad, mask, pred)
    loss = compute_weighted_action_loss(pred, torch.zeros_like(pred), torch.ones(2), pad, mask) * scale
    loss.backward()
    assert loss.item() == 0 and fraction.item() == 0 and pred.grad.count_nonzero() == 0


def _distributed_worker(rank, init_path):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    dist.init_process_group('gloo', init_method='file://' + init_path, rank=rank, world_size=2)
    try:
        layer = torch.nn.Linear(1, 1, bias=False)
        torch.nn.init.ones_(layer.weight)
        model = DistributedDataParallel(layer)
        pred = model(torch.ones(2 + rank, 4, 1))
        mask = torch.full_like(pred, rank == 0, dtype=torch.bool)
        pad = ~mask.any(-1)
        scale, fraction = action_supervision_scale(pad, mask, pred)
        loss = compute_weighted_action_loss(pred, torch.zeros_like(pred), torch.ones(2 + rank), pad, mask) * scale
        loss.backward()
        assert torch.allclose(fraction, torch.tensor(0.4))
        assert torch.allclose(layer.weight.grad, torch.full_like(layer.weight, 2.0))
    finally:
        dist.destroy_process_group()


def test_two_ranks_one_entirely_video_only(tmp_path):
    torch.multiprocessing.spawn(_distributed_worker, args=(str(tmp_path/'rendezvous'),), nprocs=2, join=True)


def test_checkpoint_only_embeds_supervised_domains(tmp_path, prepared_data_template):
    import json
    from pathlib import Path
    import yaml
    from wall_x.trainer.fsdp_trainer.checkpoint_io import _save_mot_chunk_relative_stats
    root = Path(__file__).resolve().parents[1]
    data = prepared_data_template
    d = data['dataset']
    d.pop('sources_include', None)
    d['processors']['action']['type'] = 'mixed_ee20chunkrel'
    targets = d['processors']['action']['params']['chunk_relative_targets']
    for key in ('action_stats_path', 'proprio_stats_path', 'stats_fallback_path'):
        targets[key] = str(root/targets[key])
    d['sources'] = [{'paths': [
        {'path':'/real', 'episode_type':'domain_x', 'action_supervised':True},
        {'path':'/video', 'episode_type':'video_only', 'action_supervised':False}]}]
    path = tmp_path/'data.yml'
    path.write_text(yaml.safe_dump(data))
    _save_mot_chunk_relative_stats(str(tmp_path), {'mot_enabled':True},
        {'mot_chunk_relative_action':True, 'dataset_config_path':str(path)}, lambda *a, **k: None)
    resolved = json.loads((tmp_path/'mot_chunk_relative_resolved_stats.json').read_text())
    assert 'domain_x' in resolved and 'video_only' not in resolved
