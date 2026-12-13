"""Weight sync to standalone actors, with per-phase timing.

VERL's ``CheckpointEngineManager.update_weights`` pauses generation on the target replicas, may
free their KV cache, moves the weights, then restores the cache and resumes generation. Timing
the phases separates the transfer from the rest, which tells when a sync had to set up a new
transfer group.
"""

from __future__ import annotations

import time
from collections import defaultdict

from verl.checkpoint_engine import CheckpointEngineManager


class TimedCheckpointEngineManager(CheckpointEngineManager):
    """A ``CheckpointEngineManager`` that records seconds spent per update phase."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.phase_s: dict[str, float] = defaultdict(float)

    async def _timed(self, name, fn, *args, **kwargs):
        start = time.perf_counter()
        try:
            return await fn(*args, **kwargs)
        finally:
            self.phase_s[name] += time.perf_counter() - start

    async def abort_replicas(self, *args, **kwargs):
        return await self._timed("abort", super().abort_replicas, *args, **kwargs)

    async def release_kv_cache_replicas(self, *args, **kwargs):
        return await self._timed("release_kv", super().release_kv_cache_replicas, *args, **kwargs)

    async def resume_kv_cache_replicas(self, *args, **kwargs):
        return await self._timed("resume_kv", super().resume_kv_cache_replicas, *args, **kwargs)

    async def resume_generation_replicas(self, *args, **kwargs):
        return await self._timed("resume_generation", super().resume_generation_replicas, *args, **kwargs)

    def pop_phases(self, total_s: float) -> dict[str, float]:
        """Phase times since the last call; ``transfer`` is the rest of ``total_s``."""
        phases = dict(self.phase_s)
        self.phase_s.clear()
        phases["transfer"] = max(0.0, total_s - sum(phases.values()))
        return phases
