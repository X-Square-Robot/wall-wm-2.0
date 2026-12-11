from types import SimpleNamespace as NS
import pytest
import torch
from harrix.model_executors.vga_mot.engines.wallx import WallxEngine


def sample(key, value, history=0):
    return NS(session_key=key,obs_pixels=torch.full((3,2,2),float(value)),
              proprio_condition=torch.full((20,),float(value)),instruction=str(key),
              recent_frames=tuple(torch.full((3,2,2),float(value)) for _ in range(history)))


class FakePolicy:
    device='cpu'
    def __init__(self):self.calls=[]
    def step(self,obs,proprio,instruction,**kw):
        self.calls.append((obs,proprio,instruction,kw))
        return dict(action=proprio[:,None,:].expand(-1,32,-1),anchor=proprio)


def test_one_forward_with_per_row_prompts_history_and_stable_slots():
    policies=[]
    def factory():
        p=FakePolicy();policies.append(p);return p
    e=WallxEngine(None,policy_factory=factory);e.configure_lockstep_batch()
    e.infer_batch(NS(samples=[sample('a',1),sample('b',2),sample('c',3)]))
    assert len(policies)==1 and len(policies[0].calls)==1
    assert policies[0].calls[0][2]==['a','b','c']
    out=e.infer_batch(NS(samples=[sample('c',30,16),sample('a',10,16)]))
    assert out.normalized_actions[:,0,0].tolist()==[30,10]
    assert policies[0].calls[-1][0][:,0,0,0].tolist()==[10,30,30]
    assert len(policies[0].calls[-1][3]['recent_frames'])==16
    with pytest.raises(ValueError,match='revive'):
        e.infer_batch(NS(samples=[sample('b',2)]))
    for key in ['a','b','c']:e.reset_session(key)
    e.infer_batch(NS(samples=[sample('b',4)]))
    assert len(policies)==2


def test_bad_cohort_rejected_before_forward():
    e=WallxEngine(None,policy_factory=FakePolicy);e.configure_lockstep_batch()
    with pytest.raises(ValueError,match='distinct'):
        e.infer_batch(NS(samples=[sample('a',1),sample('a',2)]))
    with pytest.raises(ValueError,match='observation lengths'):
        e.infer_batch(NS(samples=[sample('a',1,16),sample('b',2,0)]))


def test_finished_rows_compact_only_at_plan_boundary():
    class CompactPolicy(FakePolicy):
        selected = None
        def needs_prefill(self): return len(self.calls) % 4 == 0
        def compact_finished_slots(self, indices): self.selected = indices
    e = WallxEngine(None, policy_factory=CompactPolicy)
    e.configure_lockstep_batch(compact_finished_slots=True)
    e.infer_batch(NS(samples=[sample('a', 1), sample('b', 2), sample('c', 3)]))
    for _ in range(3):
        e.infer_batch(NS(samples=[sample('c', 30), sample('a', 10)]))
    p = e._cohort['policy']
    assert p.selected is None and len(p.calls[-1][0]) == 3
    out = e.infer_batch(NS(samples=[sample('c', 31), sample('a', 11)]))
    assert p.selected == [0, 2]
    assert e._cohort['keys'] == ['a', 'c']
    assert len(p.calls[-1][0]) == 2
    assert out.normalized_actions[:, 0, 0].tolist() == [31, 11]
    with pytest.raises(ValueError, match='revive'):
        e.infer_batch(NS(samples=[sample('b', 9)]))
    for key in ['a', 'b', 'c']: e.reset_session(key)
    assert e._cohort is None
