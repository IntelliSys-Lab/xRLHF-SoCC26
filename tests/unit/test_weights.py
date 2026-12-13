"""xrlhf/runtime/weights.py: the checkpoint engine that sends the engines' dtype.

Needs torch, VERL and vLLM, so it runs on the testbed and is skipped on a laptop."""

from functools import cached_property

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("verl.checkpoint_engine.vllm_weight_transfer")
pytest.importorskip("vllm.distributed.weight_transfer.base")

from verl.checkpoint_engine.base import CheckpointEngineRegistry  # noqa: E402
from vllm.distributed.weight_transfer.base import ParamMeta, WeightSource  # noqa: E402

from xrlhf.runtime import weights  # noqa: E402


class FakeSource(WeightSource):
    """Three parameters of a learner that keeps fp32 weights."""

    def __init__(self):
        self._engine = object()
        gen = torch.Generator().manual_seed(0)
        self.params = [
            ("w", torch.randn(4, 3, generator=gen) * 1e-2),
            ("ids", torch.arange(5)),
            ("b", torch.randn(7, generator=gen, dtype=torch.float32, requires_grad=True)),
        ]

    @cached_property
    def metadata(self):
        return [ParamMeta(name, t.dtype, tuple(t.shape), owners=(0, 1)) for name, t in self.params]

    def iter_full(self):
        return iter(self.params)


def test_wire_dtype_changes_floating_point_only():
    assert weights.wire_dtype(torch.float32, torch.bfloat16) == torch.bfloat16
    assert weights.wire_dtype(torch.bfloat16, torch.bfloat16) == torch.bfloat16
    assert weights.wire_dtype(torch.int64, torch.bfloat16) == torch.int64
    assert weights.wire_dtype(torch.bool, torch.bfloat16) == torch.bool


def test_metadata_and_tensors_carry_the_wire_dtype():
    inner = FakeSource()
    source = weights.CastingWeightSource(inner, torch.bfloat16)
    meta = source.metadata
    assert [(m.name, m.dtype, m.shape) for m in meta] == [
        ("w", torch.bfloat16, (4, 3)),
        ("ids", torch.int64, (5,)),
        ("b", torch.bfloat16, (7,)),
    ]
    assert [m.owners for m in meta] == [(0, 1)] * 3  # the layout is the wrapped source's
    sent = list(source.iter_full())
    # vLLM checks every sent tensor against the metadata: name, dtype, shape, order
    assert [(n, t.dtype, tuple(t.shape)) for n, t in sent] == [(m.name, m.dtype, m.shape) for m in meta]
    assert source.implements_iter_full() and not source.implements_iter_local()
    assert source._engine is inner._engine


def test_the_engines_get_the_values_they_cast_themselves_before():
    inner = FakeSource()
    sent = dict(weights.CastingWeightSource(inner, torch.bfloat16).iter_full())
    for name, tensor in inner.params:
        if tensor.is_floating_point():
            assert torch.equal(sent[name], tensor.detach().to(torch.bfloat16))
            # what an engine made of the fp32 tensor before: load_weights copies it into a bf16 parameter
            loaded = torch.empty(tensor.shape, dtype=torch.bfloat16).copy_(tensor.detach())
            assert torch.equal(sent[name].view(torch.int16), loaded.view(torch.int16))  # bit for bit
            assert not sent[name].requires_grad
        else:
            assert sent[name] is tensor  # untouched, not copied
    assert sum(t.numel() * t.element_size() for t in sent.values() if t.is_floating_point()) == (12 + 7) * 2


def test_a_source_already_in_the_wire_dtype_is_passed_through():
    inner = FakeSource()
    inner.params = [(n, t.detach().to(torch.bfloat16) if t.is_floating_point() else t) for n, t in inner.params]
    sent = list(weights.CastingWeightSource(inner, torch.bfloat16).iter_full())
    assert all(a is b for (_, a), (_, b) in zip(sent, inner.params))


def test_engine_is_registered_and_keeps_one_source_per_training_engine():
    cls = CheckpointEngineRegistry.get(weights.BACKEND)
    assert cls is weights.XRLHFNCCLCheckpointEngine
    assert cls.vllm_backend == "nccl" and cls.is_vllm_native and not cls.is_colocated
    engine = cls(bucket_size=1 << 20, is_master=True)
    assert engine.rollout_dtype == torch.bfloat16
    training_engine = object()
    source = engine.casting_source(training_engine)
    assert isinstance(source, weights.CastingWeightSource) and source._engine is training_engine
    engine._weight_source = source
    assert engine.casting_source(training_engine) is source
    assert engine.casting_source(object()) is not source
    assert cls(bucket_size=1, rollout_dtype="float16").rollout_dtype == torch.float16


def test_the_entry_point_selects_this_engine_for_the_xrlhf_system():
    from xrlhf.train import SYNC_BACKEND

    assert SYNC_BACKEND == weights.BACKEND
