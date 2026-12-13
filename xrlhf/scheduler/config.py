"""The ``xrlhf:`` config block."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

SYSTEMS = ("xrlhf", "verl")


@dataclass
class XRLHFConfig:
    # xrlhf: prompt assignment, actor scaling, locality-aware placement, deduplicated prefill,
    #        cut-and-migrate, and the short weight sync (bf16 on the wire, KV cache kept, sync
    #        before the co-located actor starts).
    # verl:  the paper's baseline. ``static_num_actors`` actors every step, requests spread over
    #        them as VERL's load balancer does, VERL's own weight sync.
    system: str = "xrlhf"

    # paper parameters
    time_weight: float = 0.7  # lambda in Eq. (1)
    cut_threshold: float = 0.7  # tau
    ewma_window: int = 1
    min_actors: int = 1
    max_actors: int = 4
    # the actor count of the verl system, and xRLHF's fallback count
    static_num_actors: int = 3

    # decode profile written by scripts/profile_actors.py (null: built-in defaults, which are
    # rescaled online by the measured generation times)
    profile_path: str | None = None
    # per-step trace (steps.jsonl), read by scripts/compare.py and scripts/plot.py
    trace_dir: str | None = None

    def __post_init__(self) -> None:
        if self.system not in SYSTEMS:
            raise ValueError(f"xrlhf.system must be one of {SYSTEMS}, got {self.system!r}")
        if not 0.0 <= self.time_weight <= 1.0:
            raise ValueError("xrlhf.time_weight must be in [0, 1]")
        if not 0.0 < self.cut_threshold <= 1.0:
            raise ValueError("xrlhf.cut_threshold must be in (0, 1]")
        if self.ewma_window < 1:
            raise ValueError("xrlhf.ewma_window must be at least 1")
        if self.min_actors < 1 or self.max_actors < self.min_actors:
            raise ValueError("need 1 <= xrlhf.min_actors <= xrlhf.max_actors")

    @property
    def is_xrlhf(self) -> bool:
        return self.system == "xrlhf"

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> XRLHFConfig:
        data = dict(data or {})
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown xrlhf config keys: {unknown}")
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)
