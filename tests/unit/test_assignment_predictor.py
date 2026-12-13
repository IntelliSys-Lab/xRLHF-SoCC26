import itertools

import pytest

from xrlhf.scheduler.assignment import balanced_split, rank_and_split, spread
from xrlhf.scheduler.predictor import LengthPredictor, ewma
from xrlhf.scheduler.types import PromptSpec


def prompts(lengths, n=3):
    return [PromptSpec(uid=f"u{i}", key=f"k{i}", n=n, prompt_len=100, predicted_len=float(x)) for i, x in enumerate(lengths)]


def load(ps, group):
    return sum(ps[i].predicted_len * ps[i].n for i in group)


# ---------------------------------------------------------------------- assignment
def test_rank_and_split_is_sorted_equal_count_and_complete():
    ps = prompts([5, 50, 10, 40, 30, 20, 60])
    groups = rank_and_split(ps, 3)
    assert [len(g) for g in groups] == [3, 2, 2]
    assert sorted(i for g in groups for i in g) == list(range(7))
    assert min(ps[i].predicted_len for i in groups[0]) >= max(ps[i].predicted_len for i in groups[1])
    with pytest.raises(ValueError):
        rank_and_split(ps, 0)


def test_spread_mixes_lengths():
    ps = prompts([1, 2, 3, 4, 5, 6])
    groups = spread(ps, 2)
    assert sorted(i for g in groups for i in g) == list(range(6))
    assert abs(load(ps, groups[0]) - load(ps, groups[1])) <= 9


def test_balanced_split_is_contiguous_and_minimises_the_largest_group():
    ps = prompts([4096, 4000, 3600, 3000, 2500] + [1500] * 5 + [900] * 10)
    order = [i for g in rank_and_split(ps, 1) for i in g]
    for k in (2, 3):
        groups = balanced_split(ps, k, lambda g, slot: load(ps, g), tolerance_s=1e-3)
        assert [i for g in groups for i in g] == order and all(groups)
        best = min(
            max(load(ps, order[b[j] : b[j + 1]]) for j in range(k))
            for cuts in itertools.combinations(range(1, len(ps)), k - 1)
            for b in [[0, *cuts, len(ps)]]
        )
        assert max(load(ps, g) for g in groups) == pytest.approx(best, abs=1e-3)


def test_balanced_split_respects_per_slot_offsets_and_small_batches():
    ps = prompts([100] * 30)
    groups = balanced_split(ps, 2, lambda g, slot: load(ps, g) + (0 if slot == 0 else 1000))
    assert len(groups[0]) > len(groups[1])
    few = prompts([300, 200])
    assert balanced_split(few, 3, lambda g, slot: 1.0) == rank_and_split(few, 3)


# ---------------------------------------------------------------------- prediction
def test_ewma():
    assert ewma([10, 20, 30], 1) == 30
    assert ewma([100, 200], 3) == pytest.approx(150)  # alpha = 0.5


def test_fallback_order():
    p = LengthPredictor(window=1, default_len=512)
    assert p.predict_one("a", ref_len=40) == 40
    assert p.predict_one("a", ref_len=None) == 512
    p.observe({"b": [100, 300]})
    assert p.predict_one("a", ref_len=None) == 200  # mean of history
    assert p.predict_one("b", ref_len=40) == 200  # own history wins


def test_reference_fallback_is_scaled_and_spread_after_observations():
    p = LengthPredictor(window=1, default_len=512)
    assert p.predict_lengths("new", 2, ref_len=50) == [50, 50]
    p.observe({"seen": [100, 300]}, ref_lens={"seen": 50})  # answers 4x the reference, spread 0.5x..1.5x
    assert p.predict_one("new", ref_len=25) == pytest.approx(100)
    assert p.predict_lengths("new", 2, ref_len=25) == pytest.approx([50, 150])


def test_per_response_lengths_and_per_position_ewma():
    p = LengthPredictor(window=1)
    p.observe({"a": [300, 100, 200]})
    assert p.predict_lengths("a", 3) == [100, 200, 300]
    q = LengthPredictor(window=3)
    q.observe({"a": [100, 300]})
    q.observe({"a": [200, 500]})
    assert q.predict_lengths("a", 2) == pytest.approx([150, 400])


def test_observe_reports_error_and_state_roundtrips():
    p = LengthPredictor(window=2)
    err = p.observe({"a": [100], "b": [50]}, predicted={"a": 80, "b": 70})
    assert (err.count, err.mae, err.under_fraction) == (2, pytest.approx(20), pytest.approx(0.5))
    q = LengthPredictor(window=2)
    q.load_state_dict(p.state_dict())
    assert q.predict_one("a") == p.predict_one("a")
    ps = [PromptSpec(uid="u0", key="a", n=1, prompt_len=5)]
    q.predict(ps)
    assert ps[0].predicted_len == 100 and ps[0].predicted_lens == [100]
