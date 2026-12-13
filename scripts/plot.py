"""Bar plots of generation time, step time and GPU-seconds per step for finished runs.

    python scripts/plot.py --out fig.png \\
        --group "GSM8K" xRLHF=OUT/gsm8k_xrlhf VERL=OUT/gsm8k_verl \\
        --group "LiveCodeBench" xRLHF=OUT/lcb_xrlhf VERL=OUT/lcb_verl \\
        [--steps 3-20] [--equal-lengths VERL]

Every ``--group`` is one row of the figure: a title, then ``label=run_dir`` pairs, one bar each.
Values are the means scripts/compare.py reports. ``--equal-lengths LABEL`` shows every run of
a group at the response lengths of the run with that label, with the fit's standard error as a
whisker. Needs matplotlib (``pip install -e '.[plot]'``).
"""

from __future__ import annotations

import argparse
import os

from compare import METRICS, NAMES, parse_steps, summarize

PANELS = ["gen_s", "step_s", "gpu_s"]
ACCENT, MUTED, INK, GRID = "#257de0", "#9c9c9c", "#191919", "#e7e7e7"


def parse_group(tokens: list[str]) -> tuple[str, list[tuple[str, str]]]:
    """``["title", "label=dir", ...]`` -> (title, [(label, dir), ...]). A label may contain "="."""
    runs = []
    for token in tokens[1:]:
        label, sep, path = token.rpartition("=")
        if not sep or not label or not path:
            raise ValueError(f"expected label=run_dir, got {token!r}")
        runs.append((label, path))
    if not runs:
        raise ValueError(f"--group {tokens[0]!r} names no run")
    return tokens[0], runs


def group_values(runs: list[tuple[str, str]], steps, equal_lengths: str | None = None) -> list[dict]:
    """One row of means per run (``compare.summarize``)."""
    reference = None
    if equal_lengths is not None:
        paths = dict(runs)
        if equal_lengths not in paths:
            raise ValueError(f"--equal-lengths {equal_lengths!r} is not a label of this group ({list(paths)})")
        reference = paths[equal_lengths]
    return summarize([path for _, path in runs], steps, reference)


def draw(groups, values, out, title=None, highlight="xRLHF") -> None:
    """One row per group, one panel per metric, horizontal bars with the value at each tip."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    heights = [0.9 + 0.3 * len(runs) for _, runs in groups]
    fig = plt.figure(figsize=(8.0, sum(heights) + (0.4 if title else 0.0)), layout="constrained")
    rows_of_figure = fig.subfigures(len(groups), 1, height_ratios=heights, squeeze=False)[:, 0]
    for sub, (group_title, runs), rows in zip(rows_of_figure, groups, values):
        sub.suptitle(group_title, x=0.01, ha="left", fontsize=9.5, fontweight="bold")
        labels = [label for label, _ in runs]
        for ax, metric in zip(sub.subplots(1, len(PANELS)), PANELS):
            vals = [r[metric] or 0.0 for r in rows]
            ses = [r.get(f"{metric}_se") for r in rows]
            colors = [ACCENT if label.startswith(highlight) else MUTED for label in labels]
            ax.barh(range(len(runs)), vals, height=0.6, color=colors, zorder=3)
            for i, (v, se) in enumerate(zip(vals, ses)):
                if se:
                    ax.plot([v - se, v + se], [i, i], color=INK, linewidth=0.9, zorder=4)
                text = f"{v:.1f}" if v < 100 else f"{v:,.0f}"
                ax.text(v + (se or 0.0), i, f" {text}" + (f" ±{se:.1f}" if se else ""), va="center", fontsize=8, color=INK)
            ax.set_xlim(0, max(v + (se or 0.0) for v, se in zip(vals, ses)) * 1.4 or 1.0)
            ax.set_yticks(range(len(runs)))
            ax.set_yticklabels(labels if metric == PANELS[0] else [""] * len(runs), fontsize=8.5)
            ax.invert_yaxis()
            ax.grid(axis="x", color=GRID, linewidth=0.6, zorder=0)
            ax.tick_params(length=0, labelsize=7.5)
            for side in ("top", "right", "bottom"):
                ax.spines[side].set_visible(False)
            ax.set_title(NAMES[metric], fontsize=8.5, loc="left")
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", nargs="+", action="append", required=True, metavar="TITLE label=run_dir")
    parser.add_argument("--out", required=True, help="image to write (.png, .pdf, .svg)")
    parser.add_argument("--steps", default="3", help="FIRST or FIRST-LAST (default: 3, to the end)")
    parser.add_argument("--equal-lengths", default=None, metavar="LABEL")
    parser.add_argument("--title", default=None)
    args = parser.parse_args()
    try:
        groups = [parse_group(tokens) for tokens in args.group]
        for _, runs in groups:
            for _, path in runs:
                if not os.path.isdir(path):
                    raise ValueError(f"no such run directory: {path}")
        values = [group_values(runs, parse_steps(args.steps), args.equal_lengths) for _, runs in groups]
    except ValueError as error:
        parser.error(str(error))
    draw(groups, values, args.out, args.title)
    print(args.out)


if __name__ == "__main__":
    assert set(PANELS) == set(METRICS)
    main()
