"""Prompt assignment (paper §4.3).

Ranking-based assignment sorts prompts by predicted response length and cuts the sorted list
into contiguous groups, one per actor, longest first. All responses of a prompt stay in one
group, so an actor computes each prompt's prefill once (deduplicated prefill) and actors with
short work finish, and are released, early.

Two ways to place the cuts:

- ``rank_and_split`` (the paper's): equal prompt counts per group.
- ``balanced_split``: cuts that minimise the slowest group's estimated time. With a long-tailed
  length distribution the equal-count head group holds most of the decode tokens.

``spread`` approximates the verl system's least-loaded routing, for its estimates.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from xrlhf.scheduler.types import PromptSpec

def _split_sizes(total: int, parts: int) -> list[int]:
    base, extra = divmod(total, parts)
    return [base + (1 if i < extra else 0) for i in range(parts)]


def _ranked(prompts: Sequence[PromptSpec]) -> list[int]:
    """Prompt indices, longest predicted response first.

    Ties in predicted length are broken by prompt length, then by input order, so the
    result is deterministic.
    """
    return sorted(range(len(prompts)), key=lambda i: (-prompts[i].predicted_len, -prompts[i].prompt_len, i))


def balanced_split(
    prompts: Sequence[PromptSpec],
    num_actors: int,
    group_time: Callable[[list[int], int], float],
    tolerance_s: float = 0.05,
) -> list[list[int]]:
    """Contiguous groups of the ranked prompts that minimise the slowest group's time.

    Args:
        group_time: (prompt indices, slot) -> estimated seconds for the actor that takes
            group ``slot`` (0 is the head group). It must not decrease when prompts are added.
        tolerance_s: precision of the search on the makespan.

    Every group gets at least one prompt. For a candidate makespan T a greedy pass gives each
    slot the longest run of prompts that fits in T; with monotone group times this finds a
    partition whenever one exists, so a bisection on T gives the optimum within tolerance.
    """
    if num_actors < 1:
        raise ValueError("num_actors must be >= 1")
    order = _ranked(prompts)
    total = len(order)
    if num_actors == 1 or total <= num_actors:
        return rank_and_split(prompts, num_actors)

    cache: dict[tuple[int, int, int], float] = {}

    def time_of(start: int, end: int, slot: int) -> float:
        key = (start, end, slot)
        if key not in cache:
            cache[key] = group_time(order[start:end], slot)
        return cache[key]

    def cuts_within(limit: float) -> list[int] | None:
        cuts: list[int] = []
        start = 0
        for slot in range(num_actors - 1):
            lo, hi = start + 1, total - (num_actors - 1 - slot)
            if time_of(start, lo, slot) > limit:
                return None
            while lo < hi:  # largest end with time <= limit
                mid = (lo + hi + 1) // 2
                if time_of(start, mid, slot) <= limit:
                    lo = mid
                else:
                    hi = mid - 1
            cuts.append(lo)
            start = lo
        if time_of(start, total, num_actors - 1) > limit:
            return None
        return cuts

    def groups_from(cuts: list[int]) -> list[list[int]]:
        bounds = [0, *cuts, total]
        return [order[bounds[k] : bounds[k + 1]] for k in range(num_actors)]

    # the equal-count split is one valid partition, so its makespan is an upper bound
    sizes = _split_sizes(total, num_actors)
    equal_cuts = [sum(sizes[: k + 1]) for k in range(num_actors - 1)]
    bounds = [0, *equal_cuts, total]
    hi_t = max(time_of(bounds[k], bounds[k + 1], k) for k in range(num_actors))
    best = equal_cuts
    lo_t = 0.0
    while hi_t - lo_t > tolerance_s:
        mid_t = (lo_t + hi_t) / 2.0
        cuts = cuts_within(mid_t)
        if cuts is None:
            lo_t = mid_t
        else:
            best, hi_t = cuts, mid_t
    return groups_from(best)


def rank_and_split(prompts: Sequence[PromptSpec], num_actors: int) -> list[list[int]]:
    """Indices of ``prompts`` per actor, heaviest group first, equal prompt counts."""
    if num_actors < 1:
        raise ValueError("num_actors must be >= 1")
    order = _ranked(prompts)
    groups: list[list[int]] = []
    start = 0
    for size in _split_sizes(len(order), num_actors):
        groups.append(order[start : start + size])
        start += size
    return groups


def spread(prompts: Sequence[PromptSpec], num_actors: int) -> list[list[int]]:
    """Round-robin over the length-sorted list: every actor gets a similar mix."""
    if num_actors < 1:
        raise ValueError("num_actors must be >= 1")
    order = sorted(range(len(prompts)), key=lambda i: (-prompts[i].predicted_len, i))
    groups: list[list[int]] = [[] for _ in range(num_actors)]
    for position, index in enumerate(order):
        groups[position % num_actors].append(index)
    return groups
