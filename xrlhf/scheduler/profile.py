"""Performance models used by actor scaling (paper §4.4).

``DecodeModel`` gives the time of one decode iteration as a linear function of the number
of running sequences and of the total context they attend to:

    t_iter = base_s + per_seq_s * active + per_ctx_token_s * sum(context lengths)

It is fitted from dummy batches before training (``scripts/profile_actors.py``), as the paper
does with TPOT profiles. ``decode_time`` replays continuous batching with a concurrency cap to
turn predicted response lengths into time. ``PerfProfile`` adds the weight-sync costs.
"""

from __future__ import annotations

import dataclasses
import heapq
import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class DecodeModel:
    base_s: float = 0.020
    per_seq_s: float = 5.0e-5
    per_ctx_token_s: float = 0.0
    max_num_seqs: int = 256
    prefill_tokens_per_s: float = 20000.0

    def iter_time(self, active: int, ctx_tokens: float = 0.0) -> float:
        return self.base_s + self.per_seq_s * active + self.per_ctx_token_s * ctx_tokens

    def prefill_time(self, tokens: float) -> float:
        return max(0.0, tokens) / self.prefill_tokens_per_s

    def decode_time(self, lengths: Sequence[float], prompt_lens: Sequence[float] | None = None) -> float:
        """Time to generate ``lengths[j]`` tokens for every request j, all submitted at t=0.

        Requests start in the given order as slots free up (at most ``max_num_seqs`` run at
        once). Between two completions the running set is fixed, so each segment is summed
        in closed form.
        """
        if not lengths:
            return 0.0
        if prompt_lens is not None and len(prompt_lens) != len(lengths):
            raise ValueError("prompt_lens and lengths must have the same size")
        steps = [max(1, int(math.ceil(x))) for x in lengths]
        prompts = [float(p) for p in prompt_lens] if prompt_lens is not None else [0.0] * len(steps)
        cap = max(1, int(self.max_num_seqs))

        total = 0.0
        now = 0  # iterations elapsed
        heap: list[tuple[int, int]] = []  # (finish iteration, request index)
        ctx = 0.0  # summed context of running requests at iteration `now`
        start_of: dict[int, int] = {}
        queue = 0
        while queue < len(steps) and len(heap) < cap:
            heapq.heappush(heap, (now + steps[queue], queue))
            start_of[queue] = now
            ctx += prompts[queue]
            queue += 1
        while heap:
            finish = heap[0][0]
            span = finish - now
            active = len(heap)
            # sum over the span of (base + per_seq*active + per_ctx*(ctx + active*k)), k = 0..span-1
            total += span * (self.base_s + self.per_seq_s * active)
            total += self.per_ctx_token_s * (span * ctx + active * span * (span - 1) / 2.0)
            ctx += active * span
            now = finish
            while heap and heap[0][0] == now:
                _, index = heapq.heappop(heap)
                ctx -= prompts[index] + (now - start_of.pop(index))
            while queue < len(steps) and len(heap) < cap:
                heapq.heappush(heap, (now + steps[queue], queue))
                start_of[queue] = now
                ctx += prompts[queue]
                queue += 1
        return total

    @classmethod
    def fit(cls, samples: Iterable[tuple[float, float, float]], **kwargs: Any) -> DecodeModel:
        """Least-squares fit of (active, ctx_tokens, iter_seconds) samples.

        Falls back to a fit without the context term when the context column carries no
        information (for example, all samples measured at the same context length).
        """
        rows = [(float(a), float(c), float(t)) for a, c, t in samples]
        if len(rows) < 2:
            raise ValueError("need at least two samples to fit a decode model")

        def solve(columns: list[list[float]], target: list[float]) -> list[float] | None:
            k = len(columns)
            ata = [[sum(columns[i][r] * columns[j][r] for r in range(len(target))) for j in range(k)] for i in range(k)]
            atb = [sum(columns[i][r] * target[r] for r in range(len(target))) for i in range(k)]
            # Gaussian elimination with partial pivoting
            for col in range(k):
                pivot = max(range(col, k), key=lambda r: abs(ata[r][col]))
                if abs(ata[pivot][col]) < 1e-12:
                    return None
                ata[col], ata[pivot] = ata[pivot], ata[col]
                atb[col], atb[pivot] = atb[pivot], atb[col]
                for r in range(col + 1, k):
                    factor = ata[r][col] / ata[col][col]
                    for c in range(col, k):
                        ata[r][c] -= factor * ata[col][c]
                    atb[r] -= factor * atb[col]
            coef = [0.0] * k
            for r in range(k - 1, -1, -1):
                coef[r] = (atb[r] - sum(ata[r][c] * coef[c] for c in range(r + 1, k))) / ata[r][r]
            return coef

        ones = [1.0] * len(rows)
        actives = [r[0] for r in rows]
        ctxs = [r[1] for r in rows]
        times = [r[2] for r in rows]
        coef = solve([ones, actives, ctxs], times)
        if coef is not None and all(math.isfinite(c) for c in coef) and coef[2] >= 0:
            base, per_seq, per_ctx = coef
        else:
            two = solve([ones, actives], times)
            if two is None:
                raise ValueError("decode samples are degenerate")
            base, per_seq = two
            per_ctx = 0.0
        return cls(base_s=max(base, 0.0), per_seq_s=max(per_seq, 0.0), per_ctx_token_s=max(per_ctx, 0.0), **kwargs)


@dataclass
class PerfProfile:
    """Decode model plus weight-sync costs, refined online by the trainer.

    Attributes:
        decode: decode/prefill model of one actor (all actors share a tensor-parallel size).
        sync_s: measured weight-sync seconds per standalone actor id.
        default_sync_s: sync estimate for an actor not measured yet.
        decode_scale: measured / modelled generation time (``calibrate``); the offline profile
            misses costs of a real step (scheduling, detokenization, request handling).
        regroup_s: extra seconds of a sync whose target actors differ from the previous sync's
            (the transfer engine sets up a new group); ``observe_regroup`` refines it.
    """

    decode: DecodeModel = field(default_factory=DecodeModel)
    sync_s: dict[str, float] = field(default_factory=dict)
    default_sync_s: float = 2.0
    decode_scale: float = 1.0
    regroup_s: float = 1.5

    def observe_regroup(self, setup_s: float, weight: float = 0.5) -> float:
        """Fold one measured group setup into ``regroup_s``."""
        if setup_s > 0:
            self.regroup_s = (1.0 - weight) * self.regroup_s + weight * setup_s
        return self.regroup_s

    def calibrate(self, measured_s: float, modelled_s: float, weight: float = 0.5, bounds=(0.25, 4.0)) -> float:
        """Fold one step's measured vs. modelled (unscaled) generation time into ``decode_scale``."""
        if measured_s > 0 and modelled_s > 0:
            ratio = min(max(measured_s / modelled_s, bounds[0]), bounds[1])
            self.decode_scale = (1.0 - weight) * self.decode_scale + weight * ratio
        return self.decode_scale

    def sync_time(self, actor_id: str) -> float:
        return self.sync_s.get(actor_id, self.default_sync_s)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PerfProfile:
        data = dict(data)
        decode = DecodeModel(**data.pop("decode", {}))
        known = {f.name for f in dataclasses.fields(cls)}
        profile = cls(decode=decode, **{k: v for k, v in data.items() if k in known})
        if profile.regroup_s <= 0:
            profile.regroup_s = cls.regroup_s
        return profile

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, sort_keys=True)

    @classmethod
    def load(cls, path: str) -> PerfProfile:
        with open(path) as f:
            return cls.from_dict(json.load(f))
