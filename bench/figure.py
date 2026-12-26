"""One session as a picture: the map with fixes, truth and both smoothed tracks, and under it their errors over time.

    python bench/figure.py [DATE] OUT.png

Needs matplotlib. Both tracks are drawn after the rigid alignment of the scores, the fixes as they were measured.
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from baselines import rl  # noqa: E402
from common import at, blackouts, nf, sessions, tuned_file  # noqa: E402

MARGIN = 40.0


def figure(log, truth, tuned):
    fixes = log.arrays()
    start = fixes.t_o[0]
    base = rl.run(log, tuned["smoothed"]["settings"])
    ours = nf.smooth(log)
    tracks = {
        "robot_localization, tuned + RTS": ("C1", base["t"], base["smoothed"]),
        "navfuse smoother": ("C0", ours.t, np.c_[ours.x, ours.y]),
    }

    low, high = truth.xy.min(axis=0) - MARGIN, truth.xy.max(axis=0) + MARGIN
    width, height = high - low
    tall = 7.2 * height / width
    fig, (plan, error) = plt.subplots(2, 1, figsize=(8, tall + 3.1), height_ratios=(tall, 2), layout="constrained")
    plan.plot(*fixes.z_g.T, ".", color="0.75", ms=2, mew=0, label="GNSS fixes", rasterized=True)
    for name, (color, t, xy) in tracks.items():
        there = at(truth.t, t, xy)
        R, shift = nf.metrics.align(there, truth.xy)
        moved = xy @ R.T + shift
        plan.plot(*moved.T, color, lw=1, label=name)
        e = nf.metrics.errors(there, truth.xy)
        error.plot((truth.t - start) / 60, e, color, lw=1, label=f"{name}, median {np.median(e):.1f} m")
    plan.plot(truth.east, truth.north, "k.", ms=2.5, label="ground truth")

    for i, (t0, t1) in enumerate(blackouts(log)):
        dark = (t >= t0) & (t <= t1)
        label = "no fix for 10 s or more" if i == 0 else None  # one legend entry for all
        plan.plot(*moved[dark].T, color="C3", alpha=0.25, lw=7, solid_capstyle="butt", zorder=1, label=label)
        error.axvspan((t0 - start) / 60, (t1 - start) / 60, color="C3", alpha=0.25, lw=0)
    error.axhline(5, color="0.4", lw=0.8, ls="--")
    error.annotate("5 m", (1, 5), (3, 0), ("axes fraction", "data"), "offset points", va="center", fontsize=8)

    plan.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), aspect="equal", xlabel="east (m)", ylabel="north (m)")
    error.set(xlim=(0, np.ptp(fixes.t_o) / 60), ylim=(0, None), xlabel="time (min)", ylabel="error (m)")
    plan.legend(fontsize=8, markerscale=3)
    error.legend(fontsize=8)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("date", nargs="?", default="2012-09-28", metavar="DATE")
    p.add_argument("out", metavar="OUT.png")
    args = p.parse_args()
    [(_, log, truth)] = sessions([args.date])
    figure(log, truth, json.loads(tuned_file().read_text())).savefig(args.out, dpi=150)


if __name__ == "__main__":
    main()
