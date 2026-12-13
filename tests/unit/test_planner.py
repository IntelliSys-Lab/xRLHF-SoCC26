import dataclasses
import os

import pytest

from xrlhf.scheduler.config import XRLHFConfig
from xrlhf.scheduler.planner import StepPlanner, profile_from_config
from xrlhf.scheduler.profile import DecodeModel, PerfProfile
from xrlhf.scheduler.scaling import PlanOptions, estimate_plan, score_plans
from xrlhf.scheduler.types import ActorEstimate, ActorSpec, PlanEstimate, PromptSpec

# a long-tailed batch: a few prompts need most of the decode tokens
TAILED = [4096, 4000, 3600, 3000, 2500] + [1500] * 5 + [900] * 10 + [500] * 20


def make_actors(n=4):
    out = [ActorSpec("colo", 2, node_id="n1", colocated=True, rank=0, capacity=64)]
    out += [ActorSpec(f"a{i}", 2, node_id="n1", rank=i, capacity=64) for i in range(1, n)]
    return out


def make_prompts(lengths, n=3, prompt_len=200):
    return [PromptSpec(uid=f"u{i}", key=f"k{i}", n=n, prompt_len=prompt_len, ref_len=int(x)) for i, x in enumerate(lengths)]


def predicted(lengths, n=3, prompt_len=100):
    return [
        PromptSpec(uid=f"u{i}", key=f"k{i}", n=n, prompt_len=prompt_len, predicted_len=float(x)) for i, x in enumerate(lengths)
    ]


def profile(sync=1.0):
    return PerfProfile(decode=DecodeModel(base_s=0.02, per_seq_s=2e-4, max_num_seqs=64), default_sync_s=sync)


def long_profile(sync=8.0):
    decode = DecodeModel(base_s=3.9e-3, per_seq_s=4.4e-5, per_ctx_token_s=1.07e-7, max_num_seqs=256)
    return PerfProfile(decode=decode, sync_s={f"a{i}": sync for i in range(1, 8)})


def fixed_plan(n, t, c, feasible=True, violation=0.0):
    """Two 1-GPU actors: time = t, cost = c (needs c - t <= t)."""
    actors = [ActorEstimate("x", 1, False, 1, 1, t_decode=t), ActorEstimate("z", 1, False, 1, 1, t_decode=c - t)]
    return PlanEstimate(num_actors=n, actors=actors, feasible=feasible, violation=violation)


# ---------------------------------------------------------------------- scoring and estimates
def test_score_plans_minmax_and_ties():
    plans = [fixed_plan(1, 100, 110), fixed_plan(2, 60, 74), fixed_plan(3, 50, 100)]
    assert score_plans(plans, time_weight=0.7).num_actors == 2
    assert score_plans(plans, time_weight=1.0).num_actors == 3
    assert score_plans(plans, time_weight=0.0).num_actors == 2


def test_score_plans_skips_infeasible():
    plans = [fixed_plan(1, 100, 110), fixed_plan(2, 10, 20, feasible=False, violation=3.0)]
    assert score_plans(plans, time_weight=1.0).num_actors == 1 and plans[1].score is None
    only_bad = [fixed_plan(2, 10, 20, feasible=False, violation=3.0), fixed_plan(3, 10, 20, feasible=False, violation=1.0)]
    assert score_plans(only_bad, 0.7).num_actors == 3


def test_heaviest_group_goes_to_the_colocated_actor():
    ps = predicted([1000, 900, 800, 100, 90, 80, 50, 40])
    plan, pairs = estimate_plan(ps, make_actors(4), 2, profile(), PlanOptions())
    assert pairs[0][0].colocated
    assert {ps[i].uid for i in pairs[0][1]} == {"u0", "u1", "u2", "u3"}
    colo, other = plan.actors
    assert colo.t_sync == 0 and other.t_sync == 1.0
    # the co-located actor starts when the standalone actor has its weights
    assert colo.t_wait == 1.0
    assert plan.time == max(colo.total, other.total)
    assert plan.cost == pytest.approx(colo.total * 2 + other.total * 2)


def test_time_split_shortens_a_long_tailed_step():
    ps = predicted(TAILED)
    count, _ = estimate_plan(ps, make_actors(), 4, long_profile(), PlanOptions(split="count"))
    timed, pairs = estimate_plan(ps, make_actors(), 4, long_profile(), PlanOptions(split="time"))
    assert timed.time < 0.8 * count.time
    assert pairs[0][0].colocated and 0 < len(pairs[0][1]) < len(ps) // 4
    # given groups are estimated as executed
    again, _ = estimate_plan(ps, make_actors(), 4, long_profile(), PlanOptions(split="time"), groups=[g for _, g in pairs])
    assert again.time == pytest.approx(timed.time)


def test_a_sync_to_another_set_of_actors_pays_for_a_new_transfer_group():
    ps = predicted([300] * 64)
    prof = profile(sync=2.0)
    last = frozenset({"a1", "a2"})
    same, _ = estimate_plan(ps, make_actors(), 3, prof, PlanOptions(sync_group=last))
    assert {a.actor_id: a.t_sync for a in same.actors if not a.colocated} == {"a1": 2.0, "a2": 2.0}
    more, _ = estimate_plan(ps, make_actors(), 4, prof, PlanOptions(sync_group=last))
    assert all(a.t_sync == 3.5 for a in more.actors if not a.colocated)
    assert next(a for a in more.actors if a.colocated).t_wait == pytest.approx(3.5)
    # nothing is charged when the last targets are not known, or when nothing is synced
    unknown, _ = estimate_plan(ps, make_actors(), 4, prof, PlanOptions())
    assert all(a.t_sync == 2.0 for a in unknown.actors if not a.colocated)
    current, _ = estimate_plan(ps, make_actors(), 3, prof, PlanOptions(sync_group=last, synced=frozenset({"a1", "a2"})))
    assert all(a.t_sync == 0.0 and a.t_wait == 0.0 for a in current.actors)


# ---------------------------------------------------------------------- the planner
def test_xrlhf_plan_covers_every_prompt():
    planner = StepPlanner(XRLHFConfig(), make_actors(4), profile(), default_len=256)
    ps = make_prompts([50 * (i + 1) for i in range(24)])
    plan = planner.plan(0, ps)
    assert plan.actors[0] == "colo" and plan.reason == "scaled"
    assert set(plan.assignment) == {p.uid for p in ps}
    assert set(plan.assignment.values()) <= set(plan.actors)
    assert sum(plan.expected_requests.values()) == plan.total_requests == 72
    assert len(plan.candidates) == 4  # first epoch: equal-count cuts only


def test_verl_plan_uses_the_static_count_and_spreads_requests():
    planner = StepPlanner(XRLHFConfig(system="verl"), make_actors(4), profile(), default_len=256)
    plan = planner.plan(0, make_prompts([100] * 12))
    assert len(plan.actors) == 3 and plan.actors[0] == "colo"
    assert plan.assignment is None and plan.reason == "static"


def test_the_time_split_is_scored_once_prompts_have_history():
    planner = StepPlanner(XRLHFConfig(), make_actors(), long_profile(), default_len=1000)
    ps = make_prompts(TAILED, prompt_len=100)
    first = planner.plan(1, ps)
    assert {c["split"] for c in first.candidates} == {"count"}
    planner.observe(1, {p.uid: [p.ref_len] * p.n for p in ps})
    second = planner.plan(2, [dataclasses.replace(p, uid=f"{p.uid}-e2") for p in ps])
    assert {c["split"] for c in second.candidates} == {"count", "time"}
    assert second.chosen["split"] == "time"  # long tail, time-weighted score


def test_synced_actors_are_planned_without_a_weight_sync():
    prof = profile(sync=5.0)
    prompts = make_prompts([100] * 64)
    planner = StepPlanner(XRLHFConfig(), make_actors(4), prof, default_len=256)
    assert planner.plan(0, prompts).chosen["time"] > 5.0
    plan = planner.plan(1, prompts, synced=["a1", "a2", "a3"])
    assert len(plan.actors) > 1 and plan.chosen["time"] < 5.0
    assert all(a["t_sync"] == 0.0 and a["t_wait"] == 0.0 for a in plan.chosen["actors"])


def test_more_actors_when_time_dominates():
    fast = StepPlanner(XRLHFConfig(time_weight=1.0), make_actors(4), profile(), default_len=256)
    cheap = StepPlanner(XRLHFConfig(time_weight=0.0), make_actors(4), profile(), default_len=256)
    assert len(fast.plan(0, make_prompts([2000] * 64)).actors) >= len(cheap.plan(0, make_prompts([2000] * 64)).actors)


def test_falls_back_to_the_static_count_after_a_bad_replay():
    planner = StepPlanner(XRLHFConfig(static_num_actors=4), make_actors(4), profile(), default_len=256)
    ps = make_prompts([10] * 32)  # predicted short, really very long
    assert len(planner.plan(0, ps).actors) < 4
    assert planner.observe(0, {p.uid: [4000] * p.n for p in ps})["xrlhf/replay/fallback_next"] == 1.0
    plan = planner.plan(1, make_prompts([10] * 32))
    assert plan.reason == "static (fallback)" and len(plan.actors) == 4
    assert planner.plan(2, make_prompts([10] * 32)).reason == "scaled"  # for one step


def test_observe_updates_the_predictor_and_calibrates_the_decode_speed():
    planner = StepPlanner(XRLHFConfig(system="verl", static_num_actors=1), make_actors(2), profile(), default_len=256)
    plan = planner.plan(0, make_prompts([100, 200]))
    est = plan.chosen["actors"][0]
    lengths = {"u0": [100] * 3, "u1": [200] * 3}
    metrics = planner.observe(0, lengths, {plan.actors[0]: 3.0 * (est["t_decode"] + est["t_prefill"])})
    assert metrics["xrlhf/profile/decode_scale"] == pytest.approx(2.0, rel=0.05)  # halfway to 3
    ps = make_prompts([0, 0])
    planner.plan(1, ps)
    assert [p.predicted_len for p in ps] == [100, 200]


def test_state_dict_roundtrip():
    planner = StepPlanner(XRLHFConfig(), make_actors(2), profile(), default_len=256)
    planner.plan(0, make_prompts([100]))
    planner.observe(0, {"u0": [123]})
    planner.profile.observe_regroup(2.5)
    other = StepPlanner(XRLHFConfig(), make_actors(2), profile(), default_len=256)
    other.load_state_dict(planner.state_dict())
    assert other.predictor.predict_one("k0") == 123
    assert other.profile.regroup_s == pytest.approx(2.0)


# ---------------------------------------------------------------------- config
def test_config_validation():
    with pytest.raises(ValueError):
        XRLHFConfig(system="baseline")
    with pytest.raises(ValueError):
        XRLHFConfig.from_dict({"lambda": 0.5})
    assert XRLHFConfig.from_dict({"time_weight": 0.5}).time_weight == 0.5
    assert profile_from_config(XRLHFConfig()).regroup_s == 1.5


def test_packaged_config_has_exactly_the_dataclass_options():
    # Hydra rejects `xrlhf.<key>=...` overrides for keys missing from the packaged YAML
    yaml = pytest.importorskip("yaml")
    import xrlhf

    path = os.path.join(os.path.dirname(xrlhf.__file__), "config", "xrlhf_trainer.yaml")
    with open(path) as handle:
        packaged = yaml.safe_load(handle)["xrlhf"]
    assert set(packaged) == {f.name for f in dataclasses.fields(XRLHFConfig)}
    assert XRLHFConfig.from_dict(packaged) == XRLHFConfig()
