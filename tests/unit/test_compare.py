"""scripts/compare.py and scripts/plot.py on small fake runs."""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))

import compare  # noqa: E402
import plot  # noqa: E402


def write_run(path, steps, offset=0.0):
    """A run whose step time is 50 + 0.1 * response length + offset."""
    os.makedirs(path / "trace")
    with open(path / "trace" / "steps.jsonl", "w") as f, open(path / "log.txt", "w") as log:
        for step, length in steps:
            metrics = {"xrlhf/time/step": 50 + 0.1 * length + offset, "xrlhf/time/gen": 10.0, "xrlhf/gpu_s/total": 150.0}
            f.write(json.dumps({"step": step, "metrics": metrics}) + "\n")
            log.write(f"step:{step} - response_length/mean:{length} - response_length/max:{2 * length + step}\n")
    return str(path)


def test_means_cover_the_chosen_steps(tmp_path):
    run = write_run(tmp_path / "a", [(1, 100), (2, 100), (3, 200), (4, 400)])
    (row,) = compare.summarize([run], steps=(3, None))
    assert row["steps"] == 2 and row["step_s"] == pytest.approx(80.0)
    assert set(row) == {"run", "steps", "step_s", "gen_s", "gpu_s"}
    assert compare.summarize([run], steps=(3, 3))[0]["step_s"] == pytest.approx(70.0)


def test_equal_lengths_takes_out_the_response_lengths(tmp_path):
    pytest.importorskip("numpy")
    ref = write_run(tmp_path / "ref", [(s, 100 + 10 * s) for s in range(1, 9)])
    # 20% longer responses and 1 s slower per step at equal lengths
    run = write_run(tmp_path / "run", [(s, 1.2 * (100 + 10 * s)) for s in range(1, 9)], offset=1.0)
    raw, moved = compare.summarize([ref, run]), compare.summarize([ref, run], reference=ref)
    assert raw[1]["step_s"] - raw[0]["step_s"] > 3.0
    assert moved[0]["step_s"] == raw[0]["step_s"] and moved[0]["step_s_se"] is None
    assert moved[1]["step_s"] - moved[0]["step_s"] == pytest.approx(1.0, abs=1e-6)


def test_plot_groups_and_draw(tmp_path):
    assert plot.parse_group(["GSM8K", "a=b=c", "VERL=run"]) == ("GSM8K", [("a=b", "c"), ("VERL", "run")])
    with pytest.raises(ValueError):
        plot.parse_group(["GSM8K"])
    pytest.importorskip("matplotlib")
    runs = [("xRLHF", write_run(tmp_path / "x", [(3, 100), (4, 120)])), ("VERL", write_run(tmp_path / "v", [(3, 100), (4, 110)]))]
    out = tmp_path / "fig.png"
    plot.draw([("GSM8K", runs)], [plot.group_values(runs, (3, None))], str(out), title="t")
    assert out.stat().st_size > 0
