"""Active GPU-second ledger (the cost metric of the paper's evaluation).

Both systems are charged by the same rules:

* a standalone rollout actor costs its GPUs from activation (start of its weight sync) to
  release (end of its share of the step);
* the learner's GPUs cost the time they are busy preparing, syncing weights, learning or
  running the co-located actor's rollout. The co-located actor runs on the learner's GPUs, so
  those GPUs are never charged twice.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any


def union_length(intervals: Iterable[tuple[float, float]]) -> float:
    total = 0.0
    end = None
    for start, stop in sorted((s, e) for s, e in intervals if e > s):
        if end is None or start > end:
            total += stop - start
            end = stop
        elif stop > end:
            total += stop - end
            end = stop
    return total


@dataclass
class StepLedger:
    step: int
    t_start: float
    learner_gpus: int
    actor_intervals: dict[str, list[tuple[float, float]]] = field(default_factory=dict)
    actor_gpus: dict[str, int] = field(default_factory=dict)
    colocated: set[str] = field(default_factory=set)
    learner_intervals: dict[str, list[tuple[float, float]]] = field(default_factory=dict)
    gen_start: float | None = None
    gen_end: float | None = None

    def actor(self, actor_id: str, gpus: int, start: float, end: float, colocated: bool = False) -> None:
        self.actor_intervals.setdefault(actor_id, []).append((start, end))
        self.actor_gpus[actor_id] = gpus
        if colocated:
            self.colocated.add(actor_id)

    def learner(self, phase: str, start: float, end: float) -> None:
        self.learner_intervals.setdefault(phase, []).append((start, end))

    def generation(self, start: float, end: float) -> None:
        self.gen_start, self.gen_end = start, end

    def close(self, t_end: float) -> dict[str, Any]:
        step_time = t_end - self.t_start
        rollout_gpu_s = 0.0
        per_actor = {}
        for aid, intervals in self.actor_intervals.items():
            active = union_length(intervals)
            per_actor[aid] = active
            if aid not in self.colocated:
                rollout_gpu_s += active * self.actor_gpus[aid]
        busy = [iv for ivs in self.learner_intervals.values() for iv in ivs]
        busy += [iv for aid in self.colocated for iv in self.actor_intervals.get(aid, [])]
        learner_gpu_s = union_length(busy) * self.learner_gpus
        metrics: dict[str, Any] = {
            "xrlhf/time/step": step_time,
            "xrlhf/gpu_s/rollout": rollout_gpu_s,
            "xrlhf/gpu_s/learner": learner_gpu_s,
            "xrlhf/gpu_s/total": rollout_gpu_s + learner_gpu_s,
        }
        if self.gen_start is not None and self.gen_end is not None:
            metrics["xrlhf/time/gen"] = self.gen_end - self.gen_start
        for phase, intervals in self.learner_intervals.items():
            metrics[f"xrlhf/time/{phase}"] = union_length(intervals)
        record = {
            "step": self.step,
            "t_start": self.t_start,
            "t_end": t_end,
            "metrics": metrics,
            "actor_active_s": per_actor,
            "actor_gpus": self.actor_gpus,
            "actor_intervals": self.actor_intervals,
            "learner_intervals": self.learner_intervals,
        }
        self.record = record
        return metrics


class TraceWriter:
    """Appends one JSON line per step to ``<trace_dir>/steps.jsonl``."""

    def __init__(self, trace_dir: str | None):
        self.path = None
        if trace_dir:
            os.makedirs(trace_dir, exist_ok=True)
            self.path = os.path.join(trace_dir, "steps.jsonl")

    def write(self, record: dict[str, Any]) -> None:
        if self.path is None:
            return
        with open(self.path, "a") as f:
            f.write(json.dumps(record, default=_jsonable) + "\n")


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, set):
        return sorted(obj)
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    if hasattr(obj, "item"):
        return obj.item()
    return str(obj)
