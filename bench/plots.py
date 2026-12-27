"""Draw the simulated drive, estimator and NCLT comparison."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle
from matplotlib.ticker import AutoMinorLocator

import navfuse as nf

HERE = Path(__file__).resolve().parent
DEST = HERE.parent / "docs"
INK, GREY, BLUE = "#111111", "#535353", "#154598"
mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "STIXGeneral"],
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "stix",
        "font.size": 13,
        "axes.labelsize": 14,
        "axes.linewidth": 1.12,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 5,
        "ytick.major.size": 5,
        "xtick.minor.size": 2.6,
        "ytick.minor.size": 2.6,
        "legend.fancybox": False,
        "savefig.facecolor": "white",
    }
)


def save(fig, name):
    DEST.mkdir(exist_ok=True)
    fig.savefig(DEST / f"{name}.png", dpi=200, metadata={"Software": None})
    plt.close(fig)


def canvas(height):
    fig, ax = plt.subplots(figsize=(11, height / 100))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set(xlim=(0, 1100), ylim=(height, 0))
    ax.axis("off")
    return fig, ax


def label(ax, x, y, text, size=12, color=INK):
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        family="sans-serif",
        fontsize=size,
        color=color,
    )


def route(ax, *points, color=INK):
    ax.plot(
        *zip(*points[:-1], strict=True),
        color=color,
        lw=1.1,
        solid_capstyle="projecting",
    )
    ax.annotate(
        "",
        points[-1],
        points[-2],
        arrowprops={
            "arrowstyle": "-|>",
            "color": color,
            "shrinkA": 0,
            "shrinkB": 0,
            "lw": 1.1,
            "mutation_scale": 14,
        },
    )


def drive():
    log, truth = nf.sim.drive(
        seed=1, duration=900, blackouts=[(300, 420)],
        wrong_clusters=[(420, 480, 40.0, 0.0, 2.0)],
    )
    fixes = log.arrays()
    track = nf.smooth(log)
    rejected = track.gnss_weight == 0
    fig, (path, error) = plt.subplots(1, 2, figsize=(11, 4.7), width_ratios=[1.08, 1])
    fig.subplots_adjust(left=0.08, right=0.97, bottom=0.16, top=0.81, wspace=0.23)
    for ax, panel in zip((path, error), ("(a)", "(b)"), strict=True):
        ax.text(0.03, 0.95, panel, transform=ax.transAxes, va="top", weight="bold")
        ax.tick_params(axis="y", pad=7)
        ax.tick_params(axis="x", pad=5)
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    path.scatter(*fixes.z_g[~rejected].T, s=5, c="#909090", lw=0, label="Kept")
    path.scatter(*fixes.z_g[rejected].T, s=9, edgecolors="#ad3028", lw=0.6,
                 facecolors="none", label="Rejected")
    path.plot(*track.at(truth.t).T, color=BLUE, lw=1.6, label="Smoother")
    path.set(xlabel="East (m)", ylabel="North (m)", xlim=(-40, 290), ylim=(-20, 210),
             xticks=np.arange(0, 251, 50), aspect="equal")
    path.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False,
                ncol=3, columnspacing=1, handletextpad=0.3, markerscale=2)
    error.axvspan(300, 420, color="#eaeaea")
    error.axvspan(420, 480, color="#ffebe6")
    error.text(360, 31, "No GNSS", ha="center")
    error.text(450, 25, "Offset", rotation=90, va="center", ha="center")
    for result, name, color, style in (
        (nf.filter(log), "Forward filter", INK, "--"),
        (track, "Smoother", BLUE, "-"),
    ):
        distance = nf.metrics.errors(result.at(truth.t), truth.xy, align=False)
        error.plot(truth.t, distance, color=color, ls=style, lw=1.6, label=name)
    error.set(xlabel="Time (s)", ylabel="Position error (m)", xlim=(240, 600),
              ylim=(-1, 50), xticks=np.arange(240, 601, 60))
    error.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)
    save(fig, "drive")


def model():
    fig, ax = canvas(396)
    tint = "#eaf2fb"
    ax.add_patch(
        Polygon([(34, 47), (188, 47), (170, 117), (16, 117)], fc="white", ec=INK)
    )
    label(ax, 102, 82, "Wheel steps,\nfixes and poses")
    ax.add_patch(Rectangle((226, 47), 172, 70, fc="white", ec=INK))
    label(ax, 312, 82, "White model\nPose estimate")
    ax.add_patch(
        Polygon([(453, 82), (555, 21), (657, 82), (555, 143)], fc="white", ec=INK)
    )
    label(ax, 555, 82, "GNSS fix\nwithin gate?")
    ax.add_patch(Rectangle((713, 47), 152, 70, fc=tint, ec=INK))
    label(ax, 789, 82, "Correlated\njoint solve")
    ax.add_patch(
        Polygon([(934, 47), (1082, 47), (1064, 117), (916, 117)], fc="white", ec=INK)
    )
    label(ax, 999, 82, "Track and\ncovariance")
    for start, end in ((179, 226), (398, 453), (657, 713), (865, 925)):
        route(ax, (start, 82), (end, 82))
    label(ax, 685, 67, "Yes", 10.5)
    route(ax, (555, 143), (555, 176), (789, 176), (789, 117))
    label(ax, 587, 162, "No", 10.5)
    label(ax, 688, 160, "Omit this fix", 11)
    ax.plot([18, 1082], [213, 213], color="#888888", lw=0.7)
    label(ax, 126, 270, "Pose and offset")
    label(ax, 126, 359, "Shared parameters")
    for x, sub in zip([334, 659, 984], ("k-1", "k", "k+1"), strict=True):
        ax.add_patch(Rectangle((x - 94, 244), 188, 52, fc=tint, ec=INK))
        label(ax, x, 270, rf"$p_{{{sub}}},\ \theta_{{{sub}}},\ c_{{{sub}}}$", 14)
        ax.plot([x, x], [296, 338], color=INK, lw=1.1)
        if x < 984:
            ax.plot([x + 94, x + 231], [270, 270], color=INK, lw=1.1)
            label(ax, x + 162, 255, "Odometry", 11)
            label(ax, x + 162, 286, "Drift prior", 11)
    ax.add_patch(Rectangle((254, 338), 810, 42, fc="white", ec=INK))
    label(ax, 659, 359, r"Wheel scale $s$         Yaw-rate bias $b$")
    save(fig, "model")


def sessions():
    table = json.loads((HERE / "results/nclt.json").read_text())
    cov = json.loads((HERE / "results/covariance.json").read_text())["sessions"]
    dates = list(table["sessions"])
    labels = [date + (" *" if date in table["development"] else "") for date in dates]
    y = np.arange(len(dates))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.25))
    fig.subplots_adjust(left=0.153, right=0.965, wspace=0.105, top=0.812, bottom=0.185)
    errors = [
        [table["sessions"][d][m]["aligned"]["median"] for d in dates]
        for m in ("tuned_smoothed", "smoother")
    ]
    coverage = [[100 * cov[d][i] for d in dates] for i in (1, 3)]
    for ax, (a, b), title, keys in zip(
        axes,
        [errors, coverage],
        ["(a)   Median position error", "(b)   Coverage of 95% ellipse"],
        [("Tuned EKF + RTS", "NavFuse"), ("White", "Correlated")],
        strict=True,
    ):
        ax.set_title(title, loc="left", pad=42, fontsize=13, weight="bold", color=INK)
        ax.xaxis.set_minor_locator(AutoMinorLocator(4))
        ax.hlines(y, a, b, color="#696969", lw=1.05)
        ax.scatter(
            a,
            y,
            marker="s",
            facecolor="white",
            s=44,
            lw=1.2,
            edgecolor=INK,
            zorder=3,
            label=keys[0],
        )
        ax.scatter(b, y, s=54, color=BLUE, ec="white", lw=0.7, zorder=4, label=keys[1])
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(-0.03, 1.002),
            frameon=False,
            ncol=2,
            handletextpad=0.3,
        )
        ax.set_yticks(y, labels if ax is axes[0] else [])
        ax.set_ylim(-0.55, len(dates) - 0.45)
        ax.tick_params(axis="y", length=4, pad=9)
    axes[0].set(xlim=(0, 6.45), xticks=np.arange(7), xlabel="Aligned error (m)")
    axes[1].axvline(95, color=GREY, lw=1.05, ls="--")
    axes[1].set(
        xlim=(0, 103),
        xticks=np.arange(0, 101, 20),
        xlabel="Positions inside ellipse (%)",
    )
    fig.text(0.152, 0.032, "* Used to tune the EKF + RTS baseline.", size=12)
    save(fig, "sessions")


if __name__ == "__main__":
    drive()
    model()
    sessions()
