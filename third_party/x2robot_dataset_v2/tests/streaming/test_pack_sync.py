"""Cross-rank pack class sync: who votes, which class a round deals, and
liveness without breaking one pack per round.

The voters are scheduler.world_size, else the process group, else
WORLD_SIZE.  Each round deals the class that falls due first among those
with supply for every rank.  A round short of votes is decided after
pack_sync_timeout_s with the votes present; missing acks are reported, never
skipped; a rank that cannot deal the decided class deals the other one for
the round (pack_fallback_s).
"""
import logging
from types import SimpleNamespace

import pytest

from x2robot_dataset_v2.streaming.client import group_key
from x2robot_dataset_v2.streaming.config import sync_world_size
from x2robot_dataset_v2.streaming.sampler_loop import feed_once

from .test_due import ACT, VID, alloc_world, pack_client, pack_lease
from .test_snapshot import FakeClock


class TestVoters:
    @pytest.mark.parametrize("sch,env,want", [
        ({"world_size": 2}, "16", 2),      # explicit wins over the env
        ({}, "4", 4),
    ], ids=["explicit", "env"])
    def test_resolved(self, monkeypatch, sch, env, want):
        monkeypatch.setenv("WORLD_SIZE", env)
        assert sync_world_size(SimpleNamespace(scheduler=sch)) == want

    @pytest.mark.parametrize("sch,env,err", [
        ({}, "4,4", "WORLD_SIZE"),         # never a bare int() of the env
        ({}, "x", "WORLD_SIZE"),
        ({"world_size": 0}, "4", "scheduler.world_size"),
    ], ids=["env-list", "env-text", "explicit-zero"])
    def test_refused(self, monkeypatch, sch, env, err):
        monkeypatch.setenv("WORLD_SIZE", env)
        with pytest.raises(ValueError, match=err):
            sync_world_size(SimpleNamespace(scheduler=sch))


def _svc(ws, *, timeout=600.0):
    clock = FakeClock()
    svc, st = alloc_world([0.5, 0.5], ["X", "V"], [ACT, VID], ws=ws,
                          pack_sync_timeout_s=timeout, now_fn=clock)
    return svc, st, clock


def _vote(svc, nid, ack=None):
    req = {"node_id": nid, "can_action": True, "can_video": True,
           "pooled": {"action": 0, "video": 0}}
    if ack is not None:
        req["ack_round"] = ack
    return svc._pack_class(req)


class TestClassChoice:
    def test_class_by_due_among_supplied(self):
        svc, st, _ = _svc(2)
        st.delivered_anchors[:] = [40, 0]          # video is owed more
        assert _vote(svc, "a")["wait"]
        assert _vote(svc, "b")["class"] == "video"

    def test_class_needs_supply_for_the_step(self):
        svc, st, _ = _svc(2)
        st.delivered_anchors[:] = [40, 0]
        st.free_stock[1] = 5                       # video cannot fill 2 x 10
        _vote(svc, "a")
        assert _vote(svc, "b")["class"] == "action"

    def test_votes_carry_pooled_events(self):
        cli = pack_client()
        cli._add_leases({"now": 0.0, "leases": [
            pack_lease(0, 2), pack_lease(1, 1, layout=("face_view",))]})
        assert cli.available_classes() == {"action", "video"}
        assert cli.pooled_by_class() == {"action": 2, "video": 1}
        sent = []
        cli._post = lambda path, p: (sent.append(p), None)[1]
        cli.sync_pack_class(can_action=True, can_video=True,
                            pooled=cli.pooled_by_class())
        assert sent[-1]["pooled"] == {"action": 2, "video": 1}


class TestServerTimeouts:
    def test_short_round_is_decided_after_the_timeout(self, caplog):
        svc, _, clock = _svc(3)
        assert _vote(svc, "a")["wait"] and _vote(svc, "b")["wait"]
        clock.t += 599
        assert _vote(svc, "a")["wait"]
        clock.t += 2
        with caplog.at_level(logging.WARNING):
            r = _vote(svc, "a")
        assert not r["wait"] and r["class"] in ("action", "video")
        assert svc.pack_partial_decisions == 1
        assert "2/3 ranks voted" in caplog.text
        # the late rank gets the same class for the same round
        assert _vote(svc, "c") == r

    def test_missing_ack_is_reported_not_skipped(self, caplog):
        svc, _, clock = _svc(2)
        _vote(svc, "a")
        cls = _vote(svc, "b")["class"]
        assert _vote(svc, "a", ack=0)["wait"]          # a dealt, b has not
        clock.t += 601
        with caplog.at_level(logging.WARNING):
            r = _vote(svc, "b")
        assert r == {"round": 0, "class": cls, "wait": False}   # no skip
        assert svc.pack_ack_stalls == 1 and "waiting for ['b']" in caplog.text
        _vote(svc, "b")                                  # reported once
        assert svc.pack_ack_stalls == 1
        assert _vote(svc, "b", ack=0)["round"] == 1      # b acks: next round
        assert svc._pack_decided is None and svc._pack_stall_reported is False

    def test_zero_timeout_waits(self):
        svc, _, clock = _svc(2, timeout=0)
        _vote(svc, "a")
        clock.t += 10**6
        assert _vote(svc, "a")["wait"]
        assert svc.pack_partial_decisions == 0

    def test_health_block(self):
        svc, _, clock = _svc(2)
        _vote(svc, "a")
        clock.t += 5
        ps = svc._pack_sync_health(clock())
        assert ps["round"] == 0 and ps["votes"] == 1 and ps["acks"] == 0
        assert ps["world_size"] == 2 and ps["round_open_s"] == 5.0
        assert ps["decided"] is None


def _client(fallback_s=600.0):
    return pack_client(pack_class_sync=True, pack_fallback_s=fallback_s)


def _wire(cli, decided="action"):
    sent = []

    def post(path, payload):
        sent.append((path, payload))
        if path == "/pack_class":
            return {"round": 0, "class": decided, "wait": False}
        return {"now": 0.0, "group": None, "dry": True, "leases": []}
    cli._post = post
    return sent


class TestClientFallback:
    def test_overdue_rank_deals_the_other_class_and_acks(self, caplog):
        cli = _client(fallback_s=60)
        cli._add_leases({"now": 0.0, "leases": [pack_lease(0, 2, ("face_view",))]})
        _wire(cli)
        assert feed_once(cli) is None                    # action: nothing to deal
        cli._want_since -= 61                            # a minute passes
        with caplog.at_level(logging.WARNING):
            b = feed_once(cli)
        assert b is not None and len(b.samples) == 2     # the video pack
        assert cli.pack_fallbacks == 1 and cli._pack_ack_round == 0
        assert "dealt a video pack instead" in caplog.text

    def test_overdue_refill_names_the_other_class_and_unpins(self):
        cli = _client(fallback_s=60)
        cli._alloc_group = group_key(ACT)
        sent = _wire(cli)
        feed_once(cli)
        cli._want_since -= 61
        feed_once(cli)
        leases = [p for path, p in sent if path == "/lease"]
        assert leases[0]["class"] == "action" and leases[0]["group"] == group_key(ACT)
        assert leases[-1]["class"] == "video" and leases[-1]["group"] is None

    def test_within_the_timeout_it_keeps_asking_for_the_decided_class(self):
        cli = _client()
        cli._add_leases({"now": 0.0, "leases": [pack_lease(0, 2, ("face_view",))]})
        sent = _wire(cli)
        assert feed_once(cli) is None
        assert feed_once(cli) is None
        assert cli.pack_fallbacks == 0
        assert all(p["class"] == "action" for path, p in sent if path == "/lease")
