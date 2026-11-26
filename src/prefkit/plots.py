"""One summary figure with three panels: length bias, a ranking with intervals, aggregation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES = ("#2a78d6", "#eb6834")  # two categorical slots, validated for colour-vision deficiency
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def summary_figure(metrics: dict[str, Any], path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=110)
    fig.patch.set_facecolor(SURFACE)
    for ax in axes:
        _style(ax)
    _length_panel(axes[0], metrics["datasets"])
    _ranking_panel(axes[1], metrics["datasets"])
    _aggregation_panel(axes[2], metrics.get("synthetic"))
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def _style(ax: plt.Axes) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _length_panel(ax: plt.Axes, datasets: dict[str, Any]) -> None:
    for color, (name, d) in zip(SERIES, datasets.items(), strict=False):
        buckets = d["length_bias"]["buckets"]
        x = [b["median_log2_ratio"] for b in buckets]
        y = [b["a_wins"]["rate"] for b in buckets]
        lo = [b["a_wins"]["rate"] - b["a_wins"]["ci95"][0] for b in buckets]
        hi = [b["a_wins"]["ci95"][1] - b["a_wins"]["rate"] for b in buckets]
        ax.errorbar(
            x,
            y,
            yerr=[lo, hi],
            color=color,
            linewidth=2,
            marker="o",
            markersize=5,
            capsize=2,
            label=name,
        )
        ax.annotate(
            name,
            (x[-1], y[-1]),
            xytext=(4, 0),
            textcoords="offset points",
            fontsize=8,
            color=INK,
            va="center",
        )
    ax.axhline(0.5, color=MUTED, linewidth=1, linestyle="--")
    ax.set_ylim(0, 1)
    ax.set_xlabel("log2(length A / length B), bucket median", fontsize=8, color=INK)
    ax.set_ylabel("share of decisive judgments won by A", fontsize=8, color=INK)
    ax.set_title("Longer responses win more often", fontsize=10, color=INK, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="upper left")


def _ranking_panel(ax: plt.Axes, datasets: dict[str, Any]) -> None:
    ranked = [(n, d["ranking"]) for n, d in datasets.items() if "ranking" in d]
    if not ranked:
        ax.set_axis_off()
        return
    name, ranking = ranked[0]
    rows = list(reversed(ranking["table"]))
    y = range(len(rows))
    bt = [r["bt"] for r in rows]
    err = [[r["bt"] - r["bt_ci95"][0] for r in rows], [r["bt_ci95"][1] - r["bt"] for r in rows]]
    ax.errorbar(bt, y, xerr=err, fmt="o", color=SERIES[0], markersize=6, capsize=3, linewidth=2)
    ax.set_yticks(list(y), [r["source"] for r in rows], fontsize=8, color=INK)
    ax.set_xlabel("Bradley-Terry rating (Elo scale), 95 % bootstrap CI", fontsize=8, color=INK)
    ax.set_title(f"Ranking of {name} sources", fontsize=10, color=INK, loc="left")


def _aggregation_panel(ax: plt.Axes, synthetic: dict[str, Any] | None) -> None:
    if not synthetic:
        ax.set_axis_off()
        return
    per_seed = synthetic["aggregation"]["planted_bad_raters"]["per_seed"]
    mv, ds = per_seed["majority"], per_seed["dawid_skene"]
    for a, b in zip(mv, ds, strict=True):
        ax.plot([0, 1], [a, b], color=GRID, linewidth=1, zorder=1)
    ax.scatter([0] * len(mv), mv, color=SERIES[0], s=24, zorder=2, label="majority vote")
    ax.scatter([1] * len(ds), ds, color=SERIES[1], s=24, zorder=2, label="Dawid-Skene")
    ax.set_xticks([0, 1], ["majority vote", "Dawid-Skene"], fontsize=8, color=INK)
    ax.set_xlim(-0.4, 1.4)
    ax.set_ylabel("accuracy against planted labels", fontsize=8, color=INK)
    ax.set_title(
        f"Synthetic raters, {synthetic['seeds']} seeds", fontsize=10, color=INK, loc="left"
    )
