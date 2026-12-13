"""Weight sync that puts the engines' dtype on the wire (the xrlhf system).

VERL's ``vllm_nccl`` checkpoint engine hands the learner's parameters to vLLM's NCCL weight
transfer as they are. A learner that keeps fp32 weights (VERL's default) then sends twice the
bytes its bf16 engines keep. vLLM declares each parameter with a wire dtype
(``ParamMeta.dtype``) and the receiving engine loads whatever dtype arrives, so the cast can move
to the sender: the engines end up with the same values, cast on the learner's GPUs instead of
their own.

``xrlhf_nccl`` is ``vllm_nccl`` with that cast: floating-point parameters go out in
``rollout_dtype`` (the engines' dtype, set by the trainer), everything else as it is. The trainer
points ``checkpoint_engine.custom_backend_module`` at this module, which VERL imports in every
process that builds a checkpoint engine.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from functools import cached_property
from typing import Any

import torch
from verl.checkpoint_engine.base import CheckpointEngineRegistry
from verl.checkpoint_engine.vllm_weight_transfer import VerlEngineWeightSource, VLLMWeightTransferCheckpointEngine
from vllm.distributed.weight_transfer.base import ParamMeta, WeightSource

BACKEND = "xrlhf_nccl"
# vLLM's transfer engine on both ends (``weight_transfer_config.backend`` of the servers)
VLLM_BACKEND = "nccl"


def wire_dtype(dtype: torch.dtype, target: torch.dtype) -> torch.dtype:
    """The dtype a parameter of ``dtype`` is sent in: ``target`` if it is floating point."""
    return target if dtype.is_floating_point else dtype


class CastingWeightSource(WeightSource):
    """Another source's parameters, the floating-point ones cast to one dtype.

    Metadata and iteration stay those of the wrapped source (names, shapes, order, owners, the
    collectives of an FSDP gather); only the dtype changes, in both.
    """

    def __init__(self, inner: WeightSource, dtype: torch.dtype) -> None:
        self._inner = inner
        self._dtype = dtype

    @property
    def _engine(self) -> Any:
        # VERL keeps a source for as long as it wraps the same training engine
        return self._inner._engine

    @cached_property
    def metadata(self) -> list[ParamMeta]:
        return [replace(m, dtype=wire_dtype(m.dtype, self._dtype)) for m in self._inner.metadata]

    def iter_full(self) -> Iterator[tuple[str, torch.Tensor]]:
        for name, tensor in self._inner.iter_full():
            dtype = wire_dtype(tensor.dtype, self._dtype)
            yield name, tensor if tensor.dtype == dtype else tensor.detach().to(dtype)


class XRLHFNCCLCheckpointEngine(VLLMWeightTransferCheckpointEngine):
    """``vllm_nccl`` that sends floating-point parameters in ``rollout_dtype``."""

    vllm_backend = VLLM_BACKEND

    def casting_source(self, engine: Any) -> CastingWeightSource:
        """The source for ``engine``; the same object until the training engine changes."""
        source = self._weight_source
        if isinstance(source, CastingWeightSource) and source._engine is engine:
            return source
        world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
        inner = VerlEngineWeightSource(engine, layered_summon=self.layered_summon, trainer_world_size=world_size)
        return CastingWeightSource(inner, self.rollout_dtype)

    def _ensure_trainer_engine(self, engine: Any) -> Any:
        if self._trainer_engine is None:
            # VERL builds its own source only when none wraps this training engine
            self._weight_source = self.casting_source(engine)
        return super()._ensure_trainer_engine(engine)


CheckpointEngineRegistry.register(BACKEND)(XRLHFNCCLCheckpointEngine)
