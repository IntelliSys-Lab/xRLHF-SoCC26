"""Locality-aware actor placement (paper §4.5).

The learner-co-located actor takes the heaviest group: it needs no weight sync. The remaining
groups go to actors in order of distance from the learner: same node first, by rank; actors on
other nodes by measured sync time. Lighter work goes farther.

Within the learner's node the order is fixed rather than re-sorted by each step's measured sync
time: a weight-transfer group is built per set of target actors, so a set that changes from step
to step pays the group setup every time. With a fixed order the set only changes with the actor
count.

A plan is feasible when every other actor's sync and decoding fit inside the critical path of the
co-located actor:

    T_sync(i) + T_decode(X_i) <= T_wait + T_prefill + T_decode(X_1)   for i = 2..N
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence

from xrlhf.scheduler.profile import PerfProfile
from xrlhf.scheduler.types import ActorEstimate, ActorSpec

# a plan stays feasible while every excess is at most this share of the co-located actor's time
OVERLAP_SLACK = 0.1


def order_actors(actors: Sequence[ActorSpec], profile: PerfProfile, learner_node: str | None = None) -> list[ActorSpec]:
    """Co-located actor first, then same-node actors by rank, then other nodes by sync time."""
    if learner_node is None:
        learner_node = next((a.node_id for a in actors if a.colocated), "")

    def key(a: ActorSpec):
        remote = a.node_id != learner_node
        return (not a.colocated, remote, profile.sync_time(a.actor_id) if remote else 0.0, a.rank)

    return sorted(actors, key=key)


def sync_targets(wanted: Iterable[str], standalone: Sequence[str], current: Collection[str] = ()) -> list[str]:
    """The standalone actors of ``wanted`` that need the weights, in the order of ``standalone``.

    VERL's vLLM transfer engine keeps its group only while the ordered list of target replicas
    stays the same, so the targets are always listed in the trainer's fixed order.

    Args:
        wanted: actors the step uses (other ids, such as the co-located actor's, are ignored).
        standalone: every standalone actor, in a fixed order.
        current: actors that already hold the current weights.
    """
    wanted = set(wanted)
    return [a for a in standalone if a in wanted and a not in current]


def check_overlap(
    estimates: Sequence[ActorEstimate], prefill_time: float, slack: float | None = OVERLAP_SLACK
) -> tuple[bool, float]:
    """Check the overlap condition.

    Args:
        slack: allowed excess as a share of the co-located actor's time; ``None`` only reports.

    Returns:
        (feasible, largest excess in seconds).
    """
    colocated = [e for e in estimates if e.colocated]
    if not colocated:
        return True, 0.0
    budget = colocated[0].t_wait + prefill_time + colocated[0].t_decode
    excess = 0.0
    for e in estimates:
        if not e.colocated:
            excess = max(excess, e.t_sync + e.t_decode - budget)
    if slack is None:
        return True, excess
    return excess <= slack * budget + 1e-9, excess
