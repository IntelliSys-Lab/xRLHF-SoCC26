"""Cost-aware actor scaling (paper §4.4).

For each candidate actor count N the planner builds the prompt assignment and placement, then
estimates every actor's time

    T(X_i, G_i) = T_sync(i) + T_prefill(X_i) + T_decode(X_i, G_i)

The co-located actor needs no sync but starts once the standalone actors have their weights
(the learner sends them from its GPUs). The step's generation time is the slowest actor, the
cost is sum_i T(X_i, G_i) * G_i. Both are min-max normalised over the feasible candidates and
N' = argmin of lambda * T~ + (1 - lambda) * C~.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from xrlhf.scheduler.assignment import balanced_split, rank_and_split, spread
from xrlhf.scheduler.placement import OVERLAP_SLACK, check_overlap
from xrlhf.scheduler.profile import PerfProfile
from xrlhf.scheduler.types import ActorEstimate, ActorSpec, PlanEstimate, PromptSpec


@dataclass
class PlanOptions:
    # False: requests are spread over the actors (the verl system)
    prompt_assignment: bool = True
    # "count" (equal prompt counts) or "time" (balanced estimated times), see assignment.py
    split: str = "count"
    # standalone actors that already hold this step's weights: they need no sync
    synced: frozenset[str] = frozenset()
    # the standalone actors of the previous weight sync; a sync to another set pays
    # ``profile.regroup_s`` for a new transfer group. None: not known, nothing charged
    sync_group: frozenset[str] | None = None
    overlap_slack: float | None = OVERLAP_SLACK


def _response_lengths(prompt: PromptSpec, lengths: dict[str, Sequence[float]] | None) -> list[float]:
    if lengths is not None and prompt.uid in lengths:
        return list(lengths[prompt.uid])
    if prompt.predicted_lens is not None and len(prompt.predicted_lens) == prompt.n:
        return list(prompt.predicted_lens)
    return [prompt.predicted_len] * prompt.n


def _estimate_actor(
    actor: ActorSpec,
    group: Sequence[int],
    prompts: Sequence[PromptSpec],
    profile: PerfProfile,
    options: PlanOptions,
    lengths: dict[str, Sequence[float]] | None,
    sync_window: float,
    regroup: float,
) -> ActorEstimate:
    req_lengths: list[float] = []
    req_prompts: list[float] = []
    prefill = 0.0
    for i in group:
        prompt = prompts[i]
        rl = _response_lengths(prompt, lengths)
        req_lengths.extend(rl)
        req_prompts.extend([prompt.prompt_len] * len(rl))
        prefill += prompt.prompt_len  # the prefix cache computes a prompt once per actor
    est = ActorEstimate(
        actor_id=actor.actor_id,
        gpus=actor.gpus,
        colocated=actor.colocated,
        num_prompts=len(group),
        num_requests=len(req_lengths),
    )
    scale = profile.decode_scale
    est.t_decode = scale * profile.decode.decode_time(req_lengths, req_prompts)
    est.t_prefill = scale * profile.decode.prefill_time(prefill)
    if actor.colocated:
        est.t_wait = sync_window
    elif actor.actor_id not in options.synced:
        est.t_sync = profile.sync_time(actor.actor_id) + regroup
    return est


def estimate_plan(
    prompts: Sequence[PromptSpec],
    ordered_actors: Sequence[ActorSpec],
    num_actors: int,
    profile: PerfProfile,
    options: PlanOptions,
    lengths: dict[str, Sequence[float]] | None = None,
    groups: Sequence[Sequence[int]] | None = None,
) -> tuple[PlanEstimate, list[tuple[ActorSpec, list[int]]]]:
    """Estimate one candidate plan.

    Args:
        prompts: the step's prompts with ``predicted_len`` filled.
        ordered_actors: actors closest-first (``placement.order_actors``); the first
            ``num_actors`` are used, the heaviest group on the first.
        lengths: optional uid -> actual response lengths. When given (the replay after a
            step), they replace the predictions in the time estimates. Groups are still
            formed from the predictions, as they were before the step.
        groups: prompt indices per actor, to re-estimate a plan that already ran.

    Returns:
        The estimate and the (actor, prompt indices) pairs it is based on.
    """
    if not 1 <= num_actors <= len(ordered_actors):
        raise ValueError(f"num_actors={num_actors} outside [1, {len(ordered_actors)}]")
    actors = list(ordered_actors[:num_actors])
    split = options.split if options.prompt_assignment and num_actors > 1 else "count"
    # the selected standalone actors that need weights receive them together
    stale = [a for a in actors if not a.colocated and a.actor_id not in options.synced]
    changed = bool(stale) and options.sync_group is not None and frozenset(a.actor_id for a in stale) != options.sync_group
    regroup = profile.regroup_s if changed else 0.0
    sync_window = max((profile.sync_time(a.actor_id) for a in stale), default=0.0) + regroup

    def estimate(actor: ActorSpec, group: Sequence[int], given: dict | None) -> ActorEstimate:
        return _estimate_actor(actor, group, prompts, profile, options, given, sync_window, regroup)

    if groups is not None:
        if len(groups) != num_actors:
            raise ValueError("need exactly one group per actor")
        groups = [list(g) for g in groups]
    elif not options.prompt_assignment:
        groups = spread(prompts, num_actors)
    elif split == "time":
        groups = balanced_split(prompts, num_actors, lambda group, slot: estimate(actors[slot], group, None).total)
    elif split == "count":
        groups = rank_and_split(prompts, num_actors)
    else:
        raise ValueError(f"unknown split {split!r}")
    pairs = [(actor, list(group)) for actor, group in zip(actors, groups)]
    estimates = [estimate(actor, group, lengths) for actor, group in pairs]
    prefill_time = next((e.t_prefill for e in estimates if e.colocated), 0.0)
    feasible, violation = check_overlap(estimates, prefill_time, options.overlap_slack)
    plan = PlanEstimate(
        num_actors=num_actors, actors=estimates, feasible=feasible, violation=violation, split=split
    )
    return plan, pairs


def score_plans(plans: Sequence[PlanEstimate], time_weight: float) -> PlanEstimate:
    """Min-max normalise time and cost over the feasible plans and return the argmin of
    ``time_weight * T~ + (1 - time_weight) * C~``.

    Infeasible plans get ``score=None``. If no plan is feasible, the one with the smallest
    overlap violation is returned (and the caller falls back to the static count).
    Ties prefer fewer actors.
    """
    if not plans:
        raise ValueError("no candidate plans")
    if not 0.0 <= time_weight <= 1.0:
        raise ValueError("time_weight must be in [0, 1]")
    feasible = [p for p in plans if p.feasible]
    for p in plans:
        p.score = None
    if not feasible:
        return min(plans, key=lambda p: (p.violation, p.num_actors))
    t_min, t_max = min(p.time for p in feasible), max(p.time for p in feasible)
    c_min, c_max = min(p.cost for p in feasible), max(p.cost for p in feasible)
    for p in feasible:
        t_norm = 0.0 if t_max == t_min else (p.time - t_min) / (t_max - t_min)
        c_norm = 0.0 if c_max == c_min else (p.cost - c_min) / (c_max - c_min)
        p.score = time_weight * t_norm + (1.0 - time_weight) * c_norm
    return min(feasible, key=lambda p: (p.score, p.num_actors))
