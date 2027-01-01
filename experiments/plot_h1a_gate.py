"""Plot the H1a gate from experiments/results/h1a_gate.csv (issue #54).

Needs matplotlib, which is not a HALO dependency.

Usage
-----
    python experiments/plot_h1a_gate.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

RESULTS = Path(__file__).parent / "results"
BLUE = "#0072B2"
ORANGE = "#D55E00"

# (test name in the CSV, panel title, x label)
PANELS = (
    ("gain", "(a) Gain, 256 input bits", "Input strength (× reference)"),
    ("gain, 1024 bits", "(b) Gain, 1024 input bits", "Input strength (× reference)"),
    ("background", "(c) Background, 256 input bits", "Added background (overlap units)"),
)


def load_sizes(rows: list[dict[str, str]], test: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the levels and the PV sizes with shape (n_seeds, n_levels)."""
    rows = [row for row in rows if row["test"] == test]
    levels = sorted({float(row["level"]) for row in rows})
    seeds = sorted({int(row["seed"]) for row in rows})
    size = {(int(row["seed"]), float(row["level"])): float(row["pv_size"]) for row in rows}
    return np.array(levels), np.array([[size[s, x] for x in levels] for s in seeds])


def plot_control(rows: list[dict[str, str]]) -> None:
    """
    Compare PV with a fixed threshold and with K-WTA, and vary the PV strength.
    """
    panels = (
        ("gain", "(a) Gain", "Input strength (× reference)"),
        ("background", "(b) Background", "Added background (overlap units)"),
        ("PV strength", "(c) PV strength", "λ (× configured value)"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8), sharey=True, layout="constrained")
    for ax, (test, title, xlabel) in zip(axes, panels):
        levels, sizes = load_sizes(rows, test)
        x = np.arange(len(levels))
        curves = [(sizes, BLUE, "o")]
        if test != "PV strength":
            curves.append((load_sizes(rows, f"{test}, PV off")[1], ORANGE, "s"))
        for values, color, marker in curves:
            ax.fill_between(x, values.min(axis=0), values.max(axis=0), color=color, alpha=0.2, lw=0)
            ax.plot(x, values.mean(axis=0), color=color, lw=2, marker=marker, ms=4)
        ax.axhline(40, color="black", lw=1.2, ls="--")
        ax.set_xticks(x, [f"{level:g}" for level in levels])
        ax.set_title(title, loc="left", fontsize=8)
        ax.set_xlabel(xlabel)

    axes[0].set_yscale("symlog", linthresh=10)  # linear up to 10, so 0 can be shown
    axes[0].set_yticks([0, 5, 10, 100, 1000], ["0", "5", "10", "100", "1000"])
    axes[0].set_ylim(-1, 3500)
    axes[0].set_ylabel("Active columns (of 2048)")
    handles = [
        Line2D([], [], color=BLUE, lw=2, marker="o", ms=4, label="PV"),
        Line2D([], [], color=ORANGE, lw=2, marker="s", ms=4, label="Fixed threshold, no PV"),
        Line2D([], [], color="black", lw=1.2, ls="--", label="k-WTA (k = 40)"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(RESULTS / "h1a_control.png", dpi=300)


def main() -> None:
    with (RESULTS / "h1a_gate.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8), sharey=True, layout="constrained")

    for ax, (test, title, xlabel) in zip(axes, PANELS):
        levels, sizes = load_sizes(rows, test)
        x = np.arange(len(levels))  # levels evenly spaced, so 0 can be shown
        ax.plot(x, sizes.T, color=BLUE, lw=0.8, alpha=0.5)
        ax.plot(x, sizes.mean(axis=0), color=BLUE, lw=2, marker="o", ms=4)
        ax.axhline(40, color="black", lw=1.2, ls="--")
        ax.set_xticks(x, [f"{level:g}" for level in levels])
        ax.set_title(title, loc="left", fontsize=8)
        ax.set_xlabel(xlabel)

    axes[0].set_ylabel("Active columns (of 2048)")
    axes[0].set_ylim(-4, 140)
    handles = [
        Line2D([], [], color=BLUE, lw=2, marker="o", ms=4, label="PV, mean of 10 seeds"),
        Line2D([], [], color=BLUE, lw=0.8, alpha=0.5, label="PV, single seeds"),
        Line2D([], [], color="black", lw=1.2, ls="--", label="k-WTA (k = 40)"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(RESULTS / "h1a_gate.png", dpi=300)
    plot_control(rows)


if __name__ == "__main__":
    main()
