import pytest
import torch

from .test_mot_noise_select_chunk import towers, CHUNK, CHUNKS, D, Z
from wall_x.model.vga.mot.loss import mot_training_loss
from wall_x.model.vga.mot.scheduler_continuous import WanContinuousFlowMatchScheduler


class RecordingScheduler(WanContinuousFlowMatchScheduler):
    def timestep_from_u(self, u, dtype):
        self.u = u.clone()
        return super().timestep_from_u(u, dtype)


@pytest.mark.parametrize('candidates', [0, 3])
def test_pure_video_keeps_action_rng_and_has_direct_video_gradient(towers, candidates, monkeypatch):
    dit, tower = towers
    torch.manual_seed(321)
    inputs = dict(input_latents=torch.randn(2, Z, 3, 4, 4),
                  context=torch.randn(2, 6, 32), action=torch.randn(2, CHUNK*CHUNKS, D))
    import wall_x.model.vga.mot.loss as loss_module
    seen = []
    forward_name = "mot_wan_forward" if candidates <= 1 else "mot_prefill_video_tokens_and_editor_cache"
    original = getattr(loss_module, forward_name)
    def capture(*args, **kwargs):
        seen.append(kwargs["latents"].detach().clone())
        return original(*args, **kwargs)
    monkeypatch.setattr(loss_module, forward_name, capture)
    observed = []
    for probability, weight in [(0., 'constant'), (1., 'constant'), (1., 'bump')]:
        vs, ac = RecordingScheduler(shift=3), RecordingScheduler(shift=1)
        torch.manual_seed(78)
        expected_noise = torch.randn_like(inputs["input_latents"])
        torch.manual_seed(78)
        loss, metrics = mot_training_loss(
            dit, tower, video_scheduler=vs, action_scheduler=ac,
            action_chunk_size=CHUNK, action_chunk_causal=True,
            action_loss_noise_candidates=candidates,
            action_loss_noise_select='chunk', action_loss_time_weight='constant',
            video_loss_time_weight=weight, video_pure_noise_prob=probability,
            loss_lambda_action=0., **inputs)
        observed.append(ac.u)
        assert torch.isfinite(loss)
        assert metrics['video_pure_noise_fraction'] == probability
        assert torch.equal(seen[-1][:, :, :1], inputs["input_latents"][:, :, :1])
        if probability:
            assert torch.equal(seen[-1][:, :, 1:], expected_noise[:, :, 1:])
            assert torch.equal(vs.u, torch.ones_like(vs.u))
            if weight == 'constant':
                assert metrics['loss_video'] > 0
                grads = torch.autograd.grad(loss, list(dit.parameters()), allow_unused=True)
                assert all(torch.isfinite(g).all() for g in grads if g is not None)
                assert any(g is not None and g.abs().sum() > 0 for g in grads)
            else:
                assert metrics['loss_video'] == 0
    assert torch.equal(observed[0], observed[1])
    assert torch.equal(observed[1], observed[2])
