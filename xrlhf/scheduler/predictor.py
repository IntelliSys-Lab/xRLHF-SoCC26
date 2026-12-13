"""Response-length prediction (paper §4.3).

Each prompt's next response lengths are an exponentially weighted moving average of its last
``window`` observations (window 1, the paper's default, means "the last value").

Two refinements over a single number per prompt, both needed for the time model to be useful:

* A prompt has ``n`` responses and the slowest of them sets when its actor finishes, so the
  predictor keeps the ``n`` lengths, sorted, and averages them position by position. The mean
  (``predicted_len``) still drives prompt assignment and the error statistics.
* A prompt with no history (the first epoch) falls back to its tokenized reference answer,
  scaled by how much longer the policy's answers were than the references of the prompts seen
  so far, and spread like the responses seen so far. Before anything is observed the raw
  reference length is used; without a reference, the mean of everything observed, then a
  default.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from xrlhf.scheduler.types import PromptSpec

_SPREAD_SAMPLES = 4096  # relative lengths kept for the spread of unseen prompts


def ewma(values: Sequence[float], window: int) -> float:
    """EWMA of the last ``window`` values, oldest first, with smoothing 2 / (window + 1)."""
    if not values:
        raise ValueError("ewma of an empty sequence")
    recent = list(values)[-window:]
    alpha = 2.0 / (window + 1)
    estimate = float(recent[0])
    for value in recent[1:]:
        estimate = alpha * float(value) + (1.0 - alpha) * estimate
    return estimate


def quantiles(values: Sequence[float], n: int) -> list[float]:
    """``n`` evenly spaced quantiles (at (j + 0.5) / n) of ``values``, ascending, interpolated."""
    if n < 1:
        raise ValueError("n must be >= 1")
    data = sorted(float(v) for v in values)
    if not data:
        raise ValueError("quantiles of an empty sequence")
    if len(data) == 1:
        return [data[0]] * n
    out = []
    for j in range(n):
        pos = (j + 0.5) / n * len(data) - 0.5
        pos = min(max(pos, 0.0), len(data) - 1.0)
        lo = int(pos)
        hi = min(lo + 1, len(data) - 1)
        out.append(data[lo] + (data[hi] - data[lo]) * (pos - lo))
    return out


@dataclass
class PredictionError:
    count: int
    mae: float
    mean_signed: float
    under_fraction: float

    def to_dict(self, prefix: str = "xrlhf/pred") -> dict[str, float]:
        return {
            f"{prefix}/count": float(self.count),
            f"{prefix}/mae": self.mae,
            f"{prefix}/mean_signed_error": self.mean_signed,
            f"{prefix}/under_fraction": self.under_fraction,
        }


class LengthPredictor:
    """Per-prompt EWMA response-length predictor with first-epoch fallbacks."""

    def __init__(self, window: int = 1, default_len: float = 512.0):
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = window
        self.default_len = float(default_len)
        self._history: dict[str, deque[list[float]]] = {}
        self._sum = 0.0  # sum of observed per-prompt mean lengths
        self._count = 0
        self._ref_sum = 0.0  # reference lengths of observed prompts that have one
        self._ref_obs_sum = 0.0  # and their observed mean lengths
        self._spread: deque[float] = deque(maxlen=_SPREAD_SAMPLES)  # length / its prompt's mean

    def __contains__(self, key: str) -> bool:
        return key in self._history

    # ------------------------------------------------------------------ prediction
    def _fallback_mean(self, ref_len: int | None) -> float:
        if ref_len is not None and ref_len > 0:
            if self._ref_sum > 0:
                return float(ref_len) * self._ref_obs_sum / self._ref_sum
            return float(ref_len)
        if self._count > 0:
            return self._sum / self._count
        return self.default_len

    def predict_lengths(self, key: str, n: int = 1, ref_len: int | None = None) -> list[float]:
        """Predicted lengths of a prompt's ``n`` responses, ascending."""
        history = self._history.get(key)
        if history:
            rows = [quantiles(lengths, n) for lengths in history]
            return [ewma([row[j] for row in rows], self.window) for j in range(n)]
        mean = self._fallback_mean(ref_len)
        if n == 1 or not self._spread:
            return [mean] * n
        return [mean * r for r in quantiles(self._spread, n)]

    def predict_one(self, key: str, ref_len: int | None = None) -> float:
        """Predicted mean response length of a prompt."""
        history = self._history.get(key)
        if history:
            return ewma([sum(lengths) / len(lengths) for lengths in history], self.window)
        return self._fallback_mean(ref_len)

    def predict(self, prompts: Iterable[PromptSpec]) -> list[float]:
        """Fill ``predicted_len`` and ``predicted_lens`` of every prompt; return the means."""
        out = []
        for prompt in prompts:
            lens = self.predict_lengths(prompt.key, max(1, prompt.n), prompt.ref_len)
            prompt.predicted_lens = lens
            prompt.predicted_len = self.predict_one(prompt.key, prompt.ref_len)
            out.append(prompt.predicted_len)
        return out

    # ------------------------------------------------------------------ feedback
    def observe(
        self,
        observed: dict[str, Sequence[int]],
        predicted: dict[str, float] | None = None,
        ref_lens: dict[str, int | None] | None = None,
    ) -> PredictionError:
        """Record the response lengths of a finished step.

        Args:
            observed: prompt key -> lengths of that prompt's responses in this step.
            predicted: prompt key -> the mean prediction that was used, for error statistics.
            ref_lens: prompt key -> reference-answer length, to scale the first-epoch fallback.
        """
        errors = []
        for key, lengths in observed.items():
            if not lengths:
                continue
            value = sum(lengths) / len(lengths)
            if predicted is not None and key in predicted:
                errors.append(value - predicted[key])
            history = self._history.setdefault(key, deque(maxlen=self.window))
            history.append(sorted(float(x) for x in lengths))
            self._sum += value
            self._count += 1
            ref = (ref_lens or {}).get(key)
            if ref:
                self._ref_sum += float(ref)
                self._ref_obs_sum += value
            if value > 0:
                self._spread.extend(float(x) / value for x in lengths)
        if not errors:
            return PredictionError(0, 0.0, 0.0, 0.0)
        return PredictionError(
            count=len(errors),
            mae=sum(abs(e) for e in errors) / len(errors),
            mean_signed=sum(errors) / len(errors),
            under_fraction=sum(1 for e in errors if e > 0) / len(errors),
        )

    # ------------------------------------------------------------------ checkpointing
    def state_dict(self) -> dict[str, Any]:
        return {
            "window": self.window,
            "history": {key: [list(v) for v in values] for key, values in self._history.items()},
            "sum": self._sum,
            "count": self._count,
            "ref_sum": self._ref_sum,
            "ref_obs_sum": self._ref_obs_sum,
            "spread": list(self._spread),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._history = {
            key: deque((list(v) for v in values), maxlen=self.window)
            for key, values in state.get("history", {}).items()
        }
        self._sum = float(state.get("sum", 0.0))
        self._count = int(state.get("count", 0))
        self._ref_sum = float(state.get("ref_sum", 0.0))
        self._ref_obs_sum = float(state.get("ref_obs_sum", 0.0))
        self._spread = deque(state.get("spread", []), maxlen=_SPREAD_SAMPLES)
