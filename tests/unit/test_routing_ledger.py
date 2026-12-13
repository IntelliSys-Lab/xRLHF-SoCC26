import itertools

import pytest

from xrlhf.accounting import StepLedger, union_length
from xrlhf.scheduler.routing import RouterState
from xrlhf.scheduler.types import ActorSpec


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def actors(capacity=8):
    return [
        ActorSpec("colo", 2, colocated=True, capacity=capacity),
        ActorSpec("a1", 2, capacity=capacity),
        ActorSpec("a2", 2, capacity=capacity),
    ]


def test_assignment_routing_and_release():
    clock = Clock()
    st = RouterState(actors(), clock=clock)
    st.begin_step(0, ["colo", "a1"], {"u0": "colo", "u1": "a1"}, {"colo": 2, "a1": 2}, 4, ready=["colo"])
    assert st.choose("u0", "r0") == "colo"
    assert st.choose("u0", "r1") == "colo"
    assert st.choose("u1", "r2") == "a1"
    assert st.choose("u1", "r3") == "a1"
    st.mark_ready("a1")
    clock.t = 1.0
    assert st.finish("a1", "r2", "u1", aborted=False, response_len=10) == []
    clock.t = 2.0
    assert st.finish("a1", "r3", "u1", aborted=False, response_len=30) == ["a1"]
    assert st.runs["a1"].t_done == 2.0
    assert not st.step_done
    st.finish("colo", "r0", "u0", False, 5)
    assert st.finish("colo", "r1", "u0", False, 7) == ["colo"]
    assert st.step_done
    assert st.lengths == {"u1": [10, 30], "u0": [5, 7]}


def test_abort_without_migration_returns_to_same_actor():
    st = RouterState(actors())
    # colo has no share, so it is done from the start
    assert st.begin_step(0, ["colo", "a1"], {"u0": "a1"}, {"a1": 1}, 1, ready=["colo", "a1"]) == ["colo"]
    assert st.choose("u0", "r0") == "a1"
    assert st.finish("a1", "r0", "u0", aborted=True) == []
    assert st.choose("u0", "r0") == "a1"
    assert st.finish("a1", "r0", "u0", aborted=False, response_len=3) == ["a1"]


def test_spread_mode_least_loaded_and_done_after_full_batch():
    st = RouterState(actors())
    st.begin_step(0, ["colo", "a1"], None, None, 4, ready=["colo"])
    # an actor that is not ready yet still takes its share (the request waits for it)
    assert [st.choose(None, f"r{i}") for i in range(3)] == ["colo", "a1", "colo"]
    assert st.finish("colo", "r0", None, False, 1) == []
    # nothing left on colo, but the batch is not fully routed yet
    assert st.finish("colo", "r2", None, False, 1) == []
    assert st.choose(None, "r3") == "colo"
    assert st.finish("colo", "r3", None, False, 1) == ["colo"]
    assert st.finish("a1", "r1", None, False, 1) == ["a1"]
    assert st.step_done


def test_spread_mode_idle_actor_done_when_batch_routed():
    st = RouterState(actors())
    st.begin_step(0, ["colo", "a1", "a2"], None, None, 2, ready=["colo", "a1", "a2"])
    st.choose(None, "r0")
    st.choose(None, "r1")
    # a2 got nothing and the batch is fully routed: it is done right away
    assert st.runs["a2"].done
    assert st.pop_done() == ["a2"]


def test_cut_and_migrate_moves_unfinished_requests():
    clock = Clock()
    st = RouterState(actors(capacity=4), cut_migrate=True, cut_threshold=0.5, clock=clock)
    assignment = {"u0": "colo", "u1": "a1"}
    st.begin_step(0, ["colo", "a1"], assignment, {"colo": 2, "a1": 4}, 6, ready=["colo", "a1"])
    st.choose("u0", "c0")
    st.choose("u0", "c1")
    for i in range(4):
        st.choose("u1", f"r{i}")
    st.finish("colo", "c0", "u0", False, 1)
    assert st.check_cuts() == []  # a1 has done 0/4
    st.finish("a1", "r0", "u1", False, 1)
    st.finish("a1", "r1", "u1", False, 1)
    assert st.check_cuts() == []  # colo is still decoding its own share
    assert st.finish("colo", "c1", "u0", False, 1) == ["colo"]
    (mig,) = st.check_cuts()
    assert mig.source == "a1" and set(mig.moves) == {"r2", "r3"}
    assert set(mig.moves.values()) == {"colo"}
    assert st.check_cuts() == []  # no second cut of the same actor
    # r3 finishes on a1 before the abort lands: the move is undone
    st.finish("a1", "r3", "u1", False, 1)
    assert "r3" not in st.redirect
    # r2 comes back aborted and is re-routed to the destination
    assert st.finish("a1", "r2", "u1", aborted=True) == ["a1"]
    assert st.runs["a1"].migrated_out == 1
    assert st.choose("u1", "r2") == "colo"
    assert st.runs["colo"].migrated_in == 1
    assert st.finish("colo", "r2", "u1", False, 1) == ["colo"]
    assert st.step_done
    assert sorted(st.lengths["u1"]) == [1, 1, 1, 1]


def test_migration_counted_once_when_reroute_precedes_abort_record():
    st = RouterState(actors(capacity=4), cut_migrate=True, cut_threshold=0.5)
    st.begin_step(0, ["colo", "a1"], {"u0": "colo", "u1": "a1"}, {"colo": 1, "a1": 4}, 5, ready=["colo", "a1"])
    st.choose("u0", "c0")
    for i in range(4):
        st.choose("u1", f"r{i}")
    st.finish("a1", "r0", "u1", False, 1)
    st.finish("a1", "r1", "u1", False, 1)
    st.finish("colo", "c0", "u0", False, 1)
    (mig,) = st.check_cuts()
    assert set(mig.moves) == {"r2", "r3"}
    # r2: the client re-sends before the source's abort is recorded
    assert st.choose("u1", "r2") == "colo"
    st.finish("a1", "r2", "u1", aborted=True)
    # r3: the usual order
    st.finish("a1", "r3", "u1", aborted=True)
    assert st.choose("u1", "r3") == "colo"
    assert st.runs["a1"].migrated_out == 2
    assert st.runs["colo"].migrated_in == 2
    assert not st.moved_from


def test_cut_needs_enough_free_slots_and_skips_colocated_sources():
    st = RouterState(actors(capacity=2), cut_migrate=True, cut_threshold=0.5)
    st.begin_step(0, ["colo", "a1"], {"u0": "colo", "u1": "a1"}, {"colo": 2, "a1": 4}, 6, ready=["colo", "a1"])
    st.choose("u0", "c0")
    st.choose("u0", "c1")
    for i in range(4):
        st.choose("u1", f"r{i}")
    st.finish("a1", "r0", "u1", False, 1)
    st.finish("a1", "r1", "u1", False, 1)
    assert st.check_cuts() == []  # colo has 0 free slots
    st.finish("colo", "c0", "u0", False, 1)
    assert st.check_cuts() == []  # 1 free slot < 2 pending
    assert st.finish("colo", "c1", "u0", False, 1) == ["colo"]
    # colo finished its share but still takes the migrated requests
    assert [m.source for m in st.check_cuts()] == ["a1"]
    assert not st.runs["colo"].done
    st.finish("a1", "r2", "u1", aborted=True)
    assert st.finish("a1", "r3", "u1", aborted=True) == ["a1"]
    assert st.choose("u1", "r2") == st.choose("u1", "r3") == "colo"
    st.finish("colo", "r2", "u1", False, 1)
    assert st.finish("colo", "r3", "u1", False, 1) == ["colo"]
    assert st.step_done


def test_validation_mode_least_loaded():
    st = RouterState(actors())
    st.begin_validation(["colo", "a1", "a2"])
    picks = [st.choose(None, f"v{i}") for i in range(6)]
    assert sorted(picks) == sorted(["colo", "a1", "a2"] * 2)
    assert st.finish("a1", "v1", None, False, 1) == []


def test_union_length():
    assert union_length([(0, 2), (1, 3), (5, 6)]) == 4
    assert union_length([]) == 0
    assert union_length([(0, 5), (1, 2)]) == 5


def test_ledger_charges_actors_while_active_and_the_learner_while_busy():
    led = StepLedger(step=0, t_start=0.0, learner_gpus=2)
    led.actor("colo", 2, 1.0, 6.0, colocated=True)
    led.actor("a1", 2, 1.0, 4.0)
    led.actor("a2", 2, 1.0, 8.0)
    led.learner("prep", 0.0, 1.0)
    led.learner("learn", 8.0, 10.0)
    led.generation(1.0, 8.0)
    m = led.close(10.0)
    assert m["xrlhf/time/step"] == 10.0
    assert m["xrlhf/time/gen"] == 7.0
    assert m["xrlhf/gpu_s/rollout"] == pytest.approx(2 * 3 + 2 * 7)
    # prep, the co-located actor's rollout and learning; the gap 6-8 s is idle
    assert m["xrlhf/gpu_s/learner"] == pytest.approx(2 * 8)
    assert m["xrlhf/gpu_s/total"] == pytest.approx(36)


def test_every_request_finishes_exactly_once_under_random_cuts():
    # a small randomized check of the bookkeeping invariants
    import random

    for seed in range(30):
        rng = random.Random(seed)
        st = RouterState(actors(capacity=6), cut_migrate=True, cut_threshold=0.3)
        uids = {f"u{i}": rng.choice(["colo", "a1", "a2"]) for i in range(5)}
        expected = {}
        for a in uids.values():
            expected[a] = expected.get(a, 0) + 2
        st.begin_step(0, ["colo", "a1", "a2"], uids, expected, 10, ready=["colo", "a1", "a2"])
        live = {}
        for uid, k in itertools.product(uids, range(2)):
            rid = f"{uid}-{k}"
            live[rid] = (st.choose(uid, rid), uid)
        finished = []
        while live:
            rid = rng.choice(sorted(live))
            actor, uid = live.pop(rid)
            moved = st.redirect.get(rid)
            if moved is not None and moved != actor and rng.random() < 0.7:
                st.finish(actor, rid, uid, aborted=True)
                live[rid] = (st.choose(uid, rid), uid)
            else:
                st.finish(actor, rid, uid, aborted=False, response_len=1)
                finished.append(rid)
            for mig in st.check_cuts():
                for r in mig.moves:
                    assert r in live
        assert sorted(finished) == sorted(f"{u}-{k}" for u in uids for k in range(2))
        assert st.step_done, seed
        assert all(r.incoming == 0 and not r.inflight for r in st.runs.values())


def test_busy_standalone_actor_is_never_a_destination():
    st = RouterState(actors(capacity=8), cut_migrate=True, cut_threshold=0.5)
    st.begin_step(0, ["colo", "a1", "a2"], {"u0": "colo", "u1": "a1", "u2": "a2"}, {"colo": 2, "a1": 4, "a2": 4}, 10,
                  ready=["colo", "a1", "a2"])
    st.choose("u0", "c0")
    st.choose("u0", "c1")
    for i in range(4):
        st.choose("u1", f"r{i}")
        st.choose("u2", f"s{i}")
    st.finish("a1", "r0", "u1", False, 1)
    st.finish("a1", "r1", "u1", False, 1)
    assert st.check_cuts() == []  # a2 has free slots but is busy; colo has not finished its share
