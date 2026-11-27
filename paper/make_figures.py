"""Make the paper's figures (vector PDF, column width) from the result CSVs.

Usage (from the repository root):
    python3 paper/make_figures.py

Reads experiments/results/all_agents.csv, td_learning_curve.csv and
td6_learning_curve.csv; writes paper/figures/*.pdf.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "experiments", "results")
OUT = os.path.join(ROOT, "paper", "figures")

AGENTS = ["random", "greedy", "minimax", "expectimax", "td", "td6"]
LABEL = {"random": "Random", "greedy": "Greedy", "minimax": "Minimax", "expectimax": "Expectimax",
         "td": "Tuplet-4", "td6": "Tuplet-6"}
SPAWNER = {"villain": ("Villain", "#c0392b", "v"), "random": ("Random tiles", "#222222", "o"),
           "helper": ("Helper", "#2c6fbb", "^")}
COLUMN = 3.25  # ICML column width, inches

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "lines.linewidth": 1.2, "pdf.fonttype": 42, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False,
})


def fig_spawners():
    """Average score of every agent under each spawner (log scale)."""
    df = pd.read_csv(os.path.join(RESULTS, "all_agents.csv"))
    avg = df.groupby(["agent", "spawner"]).score.mean().unstack()
    fig, ax = plt.subplots(figsize=(COLUMN, 1.95))
    rows = list(reversed(AGENTS))
    for y, a in enumerate(rows):
        vals = [avg.loc[a, s] for s in SPAWNER]
        ax.plot([min(vals), max(vals)], [y, y], color="#cccccc", linewidth=2.2, zorder=1, solid_capstyle="round")
        for s, (name, color, marker) in SPAWNER.items():
            ax.scatter(avg.loc[a, s], y, s=18, color=color, marker=marker, zorder=3, linewidths=0,
                       label=name if y == 0 else None)
    ax.set_xscale("log")
    ax.set_xlim(200, 4e5)
    ax.set_yticks(range(len(rows)), [LABEL[a] for a in rows])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", which="major", color="#e5e5e5", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel("Average score (log scale)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, handletextpad=0.2, columnspacing=1.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, "spawners.pdf"))
    plt.close(fig)


def fig_learning():
    """Average score per training checkpoint for both networks, random tiles vs. the villain."""
    curves = []
    for agent, name in [("td", "td_learning_curve.csv"), ("td6", "td6_learning_curve.csv")]:
        curves.append(pd.read_csv(os.path.join(RESULTS, name)).assign(agent=agent))
    df = pd.concat(curves)
    df = df[df.games_trained > 0]
    mean = df.groupby(["agent", "spawner", "games_trained"]).score.mean()
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 1.55))
    style = {"td": dict(color="#7f7f7f", marker="o", linestyle="--"), "td6": dict(color="#111111", marker="s", linestyle="-")}
    for ax, (s, title) in zip(axes, [("random", "Random tiles"), ("villain", "Villain")]):
        for a in ["td", "td6"]:
            series = mean.loc[(a, s)]
            ax.plot(series.index, series.values, markersize=2.6, label=LABEL[a], **style[a])
        ax.set_xscale("log")
        ax.set_xticks([1e2, 1e4, 1e6], ["$10^2$", "$10^4$", "$10^6$"])
        ax.set_title(title, fontsize=8, pad=3)
        ax.set_xlabel("Training games")
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
    axes[0].set_ylabel("Average score")
    axes[0].legend(loc="upper left", handlelength=1.8)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(os.path.join(OUT, "learning.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_spawners()
    fig_learning()
    print("Wrote", ", ".join(sorted(os.listdir(OUT))))
