"""Recreate both README figures from the benchmark summaries."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
DEST = HERE.parent / "docs"
INK, GREY, GRID = "#132e46", "#41586c", "#dae3eb"
BLUE, RED, GREEN = "#165eab", "#b3451b", "#007764"
mpl.rcParams.update({
    "font.size": 11, "font.family": "DejaVu Sans", "axes.labelcolor": INK, "axes.edgecolor": GREY,
    "text.color": INK, "xtick.color": GREY, "ytick.color": GREY, "axes.spines.right": False,
    "axes.spines.top": False, "axes.axisbelow": True, "savefig.facecolor": "white",
})


def save(fig, name):
    DEST.mkdir(exist_ok=True)
    fig.savefig(DEST / f"{name}.png", dpi=180, metadata={"Software": None})
    plt.close(fig)


def canvas(height):
    fig, ax = plt.subplots(figsize=(11, height / 100))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set(xlim=(0, 1100), ylim=(height, 0))
    ax.axis("off")
    return fig, ax


def block(ax, x, y, w, title, label, color=BLUE, h=71):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=6",
        edgecolor=color, facecolor=mpl.colors.to_rgba(color, .055), linewidth=1.2,
    ))
    ax.text(x + w / 2, y + h / 2 - 12, title, ha="center", va="center", weight="bold", color=color)
    ax.text(x + w / 2, y + h / 2 + 12, label, ha="center", va="center", fontsize=10.5)


def arrow(ax, start, end, color=GREY):
    ax.annotate("", end, start, arrowprops=dict(
        arrowstyle="-|>", color=color, shrinkA=1, shrinkB=1, lw=1.3, mutation_scale=14,
    ))


def model():
    fig, ax = canvas(304)
    block(ax, 22, 18, 213, "Time-stamped log", "Wheel steps, fixes, poses", GREY)
    block(ax, 277, 18, 208, "White pass", "Robust pose estimate")
    block(ax, 527, 18, 231, "GNSS screen", "Residual at antenna", RED)
    block(ax, 800, 18, 276, "Joint solve", "Track, offset, covariance", GREEN)
    for a, b in ((235, 277), (485, 527), (758, 800)):
        arrow(ax, (a, 53), (b, 53))
    ax.plot([22, 1076], [113, 113], lw=1, color=GRID)
    ax.text(26, 151, "Node variables", weight="bold", color=GREEN)
    ax.text(26, 176, "Pose and GNSS offset", color=GREY, fontsize=10.5)
    ax.text(26, 266, "Shared variables", weight="bold")
    centers = [363, 667, 971]
    for x, sub in zip(centers, ("k-1", "k", "k+1")):
        block(ax, x - 80, 135, 160, "Node  $" + sub + "$", rf"$p_{{{sub}}},\ \theta_{{{sub}}},\ c_{{{sub}}}$", GREEN)
        ax.plot([x, x], [206, 242], color=GREY, lw=1.2)
    for x in centers[:2]:
        ax.plot([x + 80, x + 224], [171, 171], color=GREY, lw=1.2)
        ax.text(x + 152, 162, "Odometry", ha="center", fontsize=10)
        ax.text(x + 152, 190, "Drift prior", ha="center", fontsize=10)
    ax.add_patch(FancyBboxPatch((283, 242), 768, 41, boxstyle="round,pad=0,rounding_size=5",
                               facecolor="#eef4fb", edgecolor=BLUE))
    ax.text(667, 263, r"Wheel scale $s$    /    Yaw-rate bias $b$", color=BLUE, ha="center", va="center")
    save(fig, "model")


def sessions():
    table = json.loads((HERE / "results/nclt.json").read_text())
    cov = json.loads((HERE / "results/covariance.json").read_text())["sessions"]
    dates = list(table["sessions"])
    labels = [date + (" *" if date in table["development"] else "") for date in dates]
    y = np.arange(len(dates))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.9))
    fig.subplots_adjust(left=.143, right=.965, wspace=.105, top=.812, bottom=.127)
    errors = [[table["sessions"][d][m]["aligned"]["median"] for d in dates] for m in ("tuned_smoothed", "smoother")]
    coverage = [[100 * cov[d][i] for d in dates] for i in (1, 3)]
    for ax, (a, b), title, keys in zip(
        axes, [errors, coverage], ["A    Median position error", "B    Coverage of 95% ellipse"],
        [("Tuned EKF + RTS", "NavFuse"), ("White", "Correlated")],
    ):
        ax.set_title(title, loc="left", pad=45, fontsize=13, weight="bold", color=INK)
        ax.grid(axis="x", color=GRID, lw=.7)
        ax.hlines(y, a, b, color="#a3b3c1", lw=1.8)
        ax.scatter(a, y, marker="s", facecolor="white", s=44, lw=1.7, edgecolor=RED, zorder=3, label=keys[0])
        ax.scatter(b, y, s=54, color=BLUE, ec="white", lw=.7, zorder=4, label=keys[1])
        ax.legend(loc="lower left", bbox_to_anchor=(-.03, 1.005), frameon=False, ncol=2, handletextpad=.3)
        ax.set_yticks(y, labels if ax is axes[0] else [])
        ax.set_ylim(-.55, len(dates) - .45)
        ax.tick_params(axis="y", length=0, pad=9)
    axes[0].set(xlim=(0, 6.45), xticks=np.arange(7), xlabel="Aligned error (m)")
    axes[1].axvline(95, color=GREY, lw=1, ls="--")
    axes[1].set(xlim=(0, 103), xticks=np.arange(0, 101, 20), xlabel="Reference positions inside ellipse (%)")
    save(fig, "sessions")


if __name__ == "__main__":
    model()
    sessions()
