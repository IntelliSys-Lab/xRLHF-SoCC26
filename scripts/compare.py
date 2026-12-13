"""Step time, generation time and GPU-seconds per step of finished runs.

    python scripts/compare.py OUT/gsm8k_xrlhf OUT/gsm8k_verl [--steps 3-20] [--equal-lengths OUT/gsm8k_verl] [--csv out.csv]

Each argument is a run directory written by scripts/run.sh: ``trace/steps.jsonl`` (the plugin's
per-step ledger) and ``log.txt`` (VERL's console lines ``step:N - key:value - ...``, read for
the response lengths). Means are over ``--steps`` (default: from step 3, after the engines'
warm-up).

``--equal-lengths REF`` compares every run with the run REF at REF's response lengths. Two runs
never generate the same tokens, and a run with longer responses is slower whatever its plan.
For each run this fits, over the chosen steps of the run and REF,

    metric = a + b * (mean response length) + c * (longest response) + d * (is the run)

and reports REF's mean + d, with d's standard error (needs numpy).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics

METRICS = {"step_s": "xrlhf/time/step", "gen_s": "xrlhf/time/gen", "gpu_s": "xrlhf/gpu_s/total"}
NAMES = {"step_s": "step time (s)", "gen_s": "generation time (s)", "gpu_s": "GPU-seconds per step"}
STEP_LINE = re.compile(r"step:(\d+) - (.*)$")


def parse_log(path: str) -> dict[int, dict[str, float]]:
    """step -> VERL metrics, from the console logger's lines."""
    steps: dict[int, dict[str, float]] = {}
    if not os.path.exists(path):
        return steps
    with open(path, errors="replace") as f:
        for line in f:
            match = STEP_LINE.search(line.rstrip("\n"))
            if not match:
                continue
            row = steps.setdefault(int(match.group(1)), {})
            for item in match.group(2).split(" - "):
                key, sep, value = item.rpartition(":")
                if not sep:
                    continue
                value = value.strip()
                if value.startswith("np.float") and value.endswith(")"):  # e.g. np.float64(0.83)
                    value = value[value.index("(") + 1 : -1]
                try:
                    row[key.strip()] = float(value)
                except ValueError:
                    pass
    return steps


def per_step(run_dir: str) -> list[dict]:
    """One row per training step: the three metrics and the response lengths."""
    trace = {}
    path = os.path.join(run_dir, "trace", "steps.jsonl")
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    trace[int(rec["step"])] = rec["metrics"]  # a resumed run rewrites a step: keep the last
    log = parse_log(os.path.join(run_dir, "log.txt"))
    rows = []
    for step in sorted(trace):
        row = {"step": step, **{name: trace[step].get(key) for name, key in METRICS.items()}}
        row["resp_len"] = log.get(step, {}).get("response_length/mean")
        row["resp_max"] = log.get(step, {}).get("response_length/max")
        rows.append(row)
    return rows


def select(rows: list[dict], steps: tuple[int, int | None]) -> list[dict]:
    lo, hi = steps
    return [r for r in rows if r["step"] >= lo and (hi is None or r["step"] <= hi)]


def offsets(runs: list[list[dict]], key: str) -> list[dict] | None:
    """Per run: raw mean, and offset against run 0 at equal response lengths (None if no data)."""
    import numpy as np

    data = [
        [(r["resp_len"], r.get("resp_max"), r[key]) for r in rows if r.get("resp_len") is not None and r.get(key) is not None]
        for rows in runs
    ]
    if any(len(d) < 2 for d in data):
        return None
    points = [p for d in data for p in d]
    maxima = [p[1] for p in points]
    # the longest response is a covariate only when it varies (not when every step hits the cap)
    use_max = all(m is not None for m in maxima) and max(maxima) > min(maxima)
    covariates = 2 if use_max else 1
    x = np.zeros((len(points), 1 + covariates + len(data) - 1))
    y = np.array([p[2] for p in points])
    i = 0
    for k, d in enumerate(data):
        for length, longest, _ in d:
            x[i, 0] = 1.0
            x[i, 1] = length
            if use_max:
                x[i, 2] = longest
            if k:
                x[i, covariates + k] = 1.0
            i += 1
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ coef
    dof = len(points) - x.shape[1]
    cov = (resid @ resid / dof) * np.linalg.pinv(x.T @ x) if dof > 0 else np.full((x.shape[1],) * 2, np.nan)
    out = []
    for k, d in enumerate(data):
        j = covariates + k
        out.append(
            {
                "mean": float(np.mean([p[2] for p in d])),
                "offset": 0.0 if k == 0 else float(coef[j]),
                "se": 0.0 if k == 0 else float(max(cov[j, j], 0.0) ** 0.5),
            }
        )
    return out


def summarize(runs: list[str], steps: tuple[int, int | None] = (3, None), reference: str | None = None) -> list[dict]:
    """One row per run: the means of the three metrics, at ``reference``'s response lengths if
    given (with ``<metric>_se`` columns)."""
    rows = [select(per_step(run), steps) for run in runs]
    ref_rows = select(per_step(reference), steps) if reference is not None else None
    table = []
    for run, body in zip(runs, rows):
        row = {"run": os.path.basename(os.path.normpath(run)), "steps": len(body)}
        for name in METRICS:
            values = [r[name] for r in body if r.get(name) is not None]
            row[name] = statistics.fmean(values) if values else None
            if ref_rows is not None:
                fit = None if os.path.samefile(run, reference) else offsets([ref_rows, body], name)
                if fit is not None:
                    row[name] = fit[0]["mean"] + fit[1]["offset"]
                row[f"{name}_se"] = fit[1]["se"] if fit is not None else None
        table.append(row)
    return table


def parse_steps(text: str) -> tuple[int, int | None]:
    first, _, last = text.partition("-")
    return int(first), int(last) if last else None


def _fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.2f}" if abs(value) < 100 else f"{value:.0f}"
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--steps", default="3", help="FIRST or FIRST-LAST (default: 3, to the end)")
    parser.add_argument("--equal-lengths", default=None, metavar="REF_RUN")
    parser.add_argument("--csv", default=None, help="also write the table here")
    args = parser.parse_args()
    table = summarize(args.runs, parse_steps(args.steps), args.equal_lengths)
    cols = list(table[0])
    widths = {c: max(len(c), *(len(_fmt(r[c])) for r in table)) for c in cols}
    print("  ".join(c.ljust(widths[c]) for c in cols))
    for r in table:
        print("  ".join(_fmt(r[c]).ljust(widths[c]) for c in cols))
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cols)
            writer.writeheader()
            writer.writerows(table)


if __name__ == "__main__":
    main()
