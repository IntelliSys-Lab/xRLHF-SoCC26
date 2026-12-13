"""Plain data types shared by the planner, the router state and the ledger."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class PromptSpec:
    """One prompt of the step batch.

    Attributes:
        uid: VERL's per-step prompt id (``batch["uid"]``); all ``n`` responses share it.
        key: stable identity across epochs (data source + dataset index, or a content hash).
        n: number of responses to sample for this prompt.
        prompt_len: prompt length in tokens (chat template applied).
        ref_len: tokenized reference-answer length, used before any history exists.
        predicted_len: predicted mean response length (filled by the predictor).
        predicted_lens: predicted lengths of the ``n`` responses, ascending (filled by the
            predictor); the time model uses them when present.
    """

    uid: str
    key: str
    n: int
    prompt_len: int
    ref_len: int | None = None
    predicted_len: float = 0.0
    predicted_lens: list[float] | None = None


@dataclass(frozen=True)
class ActorSpec:
    """One rollout actor (a VERL rollout replica).

    Attributes:
        actor_id: the server address VERL uses as the replica's id in its load balancer.
        gpus: GPUs held by the actor (the replica's world size).
        node_id: Ray node id of the actor's first GPU.
        colocated: True for the actor on the learner's GPUs (VERL's hybrid replica); it needs
            no weight sync.
        rank: replica rank, used for a stable order.
        capacity: concurrent sequences the engine can run (``max_num_seqs``).
    """

    actor_id: str
    gpus: int
    node_id: str = ""
    colocated: bool = False
    rank: int = 0
    capacity: int = 256


@dataclass
class ActorEstimate:
    """Estimated time of one actor in a candidate plan (seconds)."""

    actor_id: str
    gpus: int
    colocated: bool
    num_prompts: int
    num_requests: int
    t_sync: float = 0.0
    t_prefill: float = 0.0
    t_decode: float = 0.0
    # co-located actor: waiting for the standalone actors' weight sync before it starts
    t_wait: float = 0.0

    @property
    def total(self) -> float:
        return self.t_wait + self.t_sync + self.t_prefill + self.t_decode

    @property
    def cost(self) -> float:
        return self.total * self.gpus

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["total"] = self.total
        out["cost"] = self.cost
        return out


@dataclass
class PlanEstimate:
    """Estimated generation time and cost of one candidate plan."""

    num_actors: int
    actors: list[ActorEstimate]
    feasible: bool = True
    violation: float = 0.0
    score: float | None = None
    split: str = "count"  # how the ranked prompts were cut into groups: "count" or "time"

    @property
    def time(self) -> float:
        return max((a.total for a in self.actors), default=0.0)

    @property
    def cost(self) -> float:
        return sum(a.cost for a in self.actors)

    def summary(self) -> dict[str, Any]:
        return {
            "num_actors": self.num_actors,
            "time": self.time,
            "cost": self.cost,
            "feasible": self.feasible,
            "violation": self.violation,
            "score": self.score,
            "split": self.split,
        }


@dataclass
class StepPlan:
    """What the runtime executes for one training step.

    ``assignment`` maps prompt uid to actor id; ``None`` means requests are spread by
    least-loaded routing over ``actors`` (the verl system).
    """

    step: int
    actors: list[str]
    assignment: dict[str, str] | None
    expected_requests: dict[str, int]
    total_requests: int
    chosen: dict[str, Any] = field(default_factory=dict)
    candidates: list[dict[str, Any]] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
