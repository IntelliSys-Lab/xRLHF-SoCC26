import pytest

from xrlhf.scheduler.placement import check_overlap, order_actors, sync_targets
from xrlhf.scheduler.profile import DecodeModel, PerfProfile
from xrlhf.scheduler.types import ActorEstimate, ActorSpec


# ---------------------------------------------------------------------- decode model and profile
def test_decode_time_batch_and_cap():
    assert DecodeModel(base_s=0.01, per_seq_s=0.001, max_num_seqs=8).decode_time([100]) == pytest.approx(1.1)
    # two run together for 10 iterations, the third alone for 10 more
    assert DecodeModel(base_s=0.01, per_seq_s=0.0, max_num_seqs=2).decode_time([10, 10, 10]) == pytest.approx(0.2)
    assert DecodeModel(base_s=0.01, per_seq_s=0.0, max_num_seqs=8).decode_time([10, 10, 10]) == pytest.approx(0.1)


def test_decode_time_context_term_matches_bruteforce():
    m = DecodeModel(base_s=0.0, per_seq_s=0.0, per_ctx_token_s=1.0, max_num_seqs=2)
    lengths, prompts = [3, 1, 2], [5, 7, 4]
    running, queue, cost, progress = [], list(range(3)), 0.0, {}
    while queue or running:
        while queue and len(running) < 2:
            j = queue.pop(0)
            running.append(j)
            progress[j] = 0
        cost += sum(prompts[j] + progress[j] for j in running)
        for j in running:
            progress[j] += 1
        running = [j for j in running if progress[j] < lengths[j]]
    assert m.decode_time(lengths, prompts) == pytest.approx(cost)


def test_decode_model_fit_recovers_coefficients():
    true = DecodeModel(base_s=0.02, per_seq_s=1e-4, per_ctx_token_s=1e-7)
    fit = DecodeModel.fit([(a, c, true.iter_time(a, c)) for a in (1, 8, 32, 128) for c in (1000, 50000, 200000)])
    assert (fit.base_s, fit.per_seq_s, fit.per_ctx_token_s) == pytest.approx((0.02, 1e-4, 1e-7), rel=1e-6)


def test_profile_roundtrip_ignores_unknown_keys(tmp_path):
    prof = PerfProfile(decode=DecodeModel(base_s=0.03), sync_s={"a": 1.5})
    path = tmp_path / "p.json"
    prof.save(str(path))
    assert PerfProfile.load(str(path)) == prof
    loaded = PerfProfile.from_dict({**prof.to_dict(), "init_s": 60.0, "regroup_s": 0.0})
    assert loaded.sync_time("a") == 1.5 and loaded.sync_time("b") == prof.default_sync_s
    assert loaded.regroup_s == 1.5


def test_calibration_and_regroup_follow_measurements():
    prof = PerfProfile()
    assert prof.calibrate(3.0, 1.0) == pytest.approx(2.0)
    assert prof.observe_regroup(0.0) == 1.5  # a sync without a setup teaches nothing
    assert prof.observe_regroup(2.5) == pytest.approx(2.0)


# ---------------------------------------------------------------------- placement
def test_order_actors_colocated_then_same_node_by_rank_then_sync_time():
    acts = [
        ActorSpec("slow", 2, node_id="n2", rank=1),
        ActorSpec("fast", 2, node_id="n3", rank=2),
        ActorSpec("near2", 2, node_id="n1", rank=4),
        ActorSpec("near1", 2, node_id="n1", rank=3),
        ActorSpec("c", 2, node_id="n1", colocated=True),
    ]
    prof = PerfProfile(sync_s={"slow": 5.0, "fast": 1.0, "near1": 9.0})
    assert [a.actor_id for a in order_actors(acts, prof)] == ["c", "near1", "near2", "fast", "slow"]


def test_check_overlap():
    colo = ActorEstimate("c", 2, True, 1, 3, t_decode=10.0, t_wait=2.0)
    ok = ActorEstimate("a", 2, False, 1, 3, t_sync=2.0, t_decode=10.0)
    bad = ActorEstimate("b", 2, False, 1, 3, t_sync=2.0, t_decode=13.0)
    assert check_overlap([colo, ok], prefill_time=1.0) == (True, 0.0)
    feasible, excess = check_overlap([colo, ok, bad], prefill_time=1.0)
    assert not feasible and excess == pytest.approx(2.0)
    assert check_overlap([colo, bad], prefill_time=1.0, slack=None) == (True, pytest.approx(2.0))


def test_sync_targets_keep_one_order_and_skip_current_actors():
    standalone = ["s1", "s2", "s3"]
    assert sync_targets(["s2", "c", "s1"], standalone) == ["s1", "s2"]
    assert sync_targets(["s3", "s2"], standalone, current=["s2"]) == ["s3"]
    assert sync_targets(standalone, standalone, current=standalone) == []
