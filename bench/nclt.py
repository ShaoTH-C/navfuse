"""The NCLT table: raw fixes, the robot_localization baseline and navfuse on twelve sessions.

    python bench/nclt.py [--core planar]

Needs bench/baselines/tuned_original.json from tune_baseline.py. Writes bench/results/nclt.json and nclt.md.
With --core planar the baseline is our rewrite and the files are tuned_planar.json, nclt_planar.json, nclt_planar.md.
"""

import argparse
import json
import time

import numpy as np

from baselines import rl
from common import (
    DEVELOPMENT,
    HERE,
    coverage,
    evaluate,
    evaluate_fixes,
    nf,
    run_filter,
    sessions,
    short,
    tuned_file,
)

METHODS = dict(
    gps="raw GPS",
    published_filtered="rl published",
    published_smoothed="rl published + RTS",
    tuned_filtered="rl tuned",
    tuned_smoothed="rl tuned + RTS",
    filter_plain="navfuse filter, no recovery",
    filter="navfuse filter",
    smoother="navfuse smoother",
)
METRICS = dict(median="Median error (m)", rmse="RMSE (m)", above_5m="Samples above 5 m (%)")

CORES = dict(
    original="the EKF of robot_localization 3.8.4, its own source files",
    planar="our planar rewrite of the EKF of robot_localization",
)

HEAD = """# NCLT, {n} sessions

Planar distance to the ground truth after one rigid alignment per method and session.
"rl" is {core} (`bench/baselines`), once with its published settings and once tuned on
the sessions marked *.
Raw GPS counts only where a fix lies within 0.3 s of a truth sample, so that column does not compare with the others.
"""


def baseline(log, tuned, core="original"):
    """The four baseline columns: name, run, track."""
    published = rl.run(log, rl.PUBLISHED, core=core)
    for kind in ("filtered", "smoothed"):
        yield f"published_{kind}", published, published[kind]
    for kind in ("filtered", "smoothed"):
        out = rl.run(log, tuned[kind]["settings"], core=core)
        yield f"tuned_{kind}", out, out[kind]


def measure(log, truth, tuned, core="original"):
    """One session: scores of all methods, their tracks as name -> (t, xy), the smoothed Track, the filter output."""
    row, tracks, online = dict(gps=evaluate_fixes(log, truth)), {}, None

    def add(name, t, xy, **more):
        tracks[name] = t, xy
        row[name] = evaluate(t, xy, truth) | more

    for name, out, xy in baseline(log, tuned, core):
        add(name, out["t"], xy, rejected=out["rejected"])

    for name, recover in (("filter_plain", False), ("filter", True)):
        online = run_filter(log, recover)
        if online:
            add(name, online["t"], online["x"][:, :2], events=len(online["events"]))

    began = time.perf_counter()
    track = nf.smooth(log)
    add(
        "smoother",
        track.t,
        np.c_[track.x, track.y],
        seconds=time.perf_counter() - began,
        coverage=coverage(track, truth),
        scale=track.scale,
        yaw_bias=track.yaw_bias,
        iters=track.iters,
    )
    return row, tracks, track, online


def gain(rows):
    """Median over the sessions of 1 - smoother / tuned and smoothed baseline."""
    pairs = [(r["smoother"]["aligned"], r["tuned_smoothed"]["aligned"]) for r in rows]
    return {m: 1 - float(np.median([ours[m] / base[m] for ours, base in pairs])) for m in ("median", "rmse")}


def summarize(rows, tuned, core="original"):
    """The content of nclt.json from the rows, name -> row."""
    first = next(iter(rows.values()))
    medians = {}
    for name in first:
        medians[name] = {
            frame: {k: float(np.median([r[name][frame][k] for r in rows.values()])) for k in first[name][frame]}
            for frame in ("aligned", "unaligned")
        }
    medians["smoother"]["coverage"] = float(np.median([r["smoother"]["coverage"] for r in rows.values()]))
    settings = dict(core=core, published=rl.PUBLISHED, navfuse=f"defaults of {nf.__version__}")
    settings |= {f"tuned_{kind}": tuned[kind]["settings"] for kind in ("filtered", "smoothed")}
    others = [r for name, r in rows.items() if name not in DEVELOPMENT]
    return dict(
        settings=settings,
        development=[name for name in rows if name in DEVELOPMENT],
        sessions=rows,
        median=medians,
        gain=dict(all=gain(rows.values()), outside_development=gain(others)),
    )


def cells(row, metric, methods):
    values = [row[m]["aligned"][metric] for m in methods]
    if metric == "above_5m":
        return [f"{100 * v:.1f}" for v in (*values, row["smoother"]["coverage"])]
    return [f"{v:.2f}" for v in values]


def markdown(result):
    rows, medians = result["sessions"], result["median"]
    methods = [m for m in METHODS if m in medians]
    lines = {name + " *" * (name in DEVELOPMENT): row for name, row in rows.items()} | {"median over sessions": medians}
    parts = [HEAD.format(n=len(rows), core=CORES[result["settings"]["core"]])]
    for metric, title in METRICS.items():
        columns = [METHODS[m] for m in methods]
        if metric == "above_5m":
            columns.append("smoother: inside its 95 % ellipse")
        parts += [f"## {title}\n", "| session | " + " | ".join(columns) + " |", "|---|" + "--:|" * len(columns)]
        parts += [" | ".join([f"| {name}", *cells(row, metric, methods)]) + " |" for name, row in lines.items()]
        parts.append("")

    counts = dict(all=len(rows), outside_development=len(rows) - len(result["development"]))
    parts.append("Median gain of the navfuse smoother over the tuned and smoothed baseline:\n")
    for which, text in (("all", "all {} sessions"), ("outside_development", "the {} sessions it was not tuned on")):
        g = result["gain"][which]
        parts.append(f"- {text.format(counts[which])}: {g['median']:.1%} by median error, {g['rmse']:.1%} by RMSE")
    return "\n".join(parts) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--core", choices=CORES, default="original", help="robot_localization's sources or our rewrite")
    core = p.parse_args().core

    tuned = json.loads(tuned_file(core).read_text())
    rows = {name: measure(log, truth, tuned, core)[0] for name, log, truth in sessions()}
    result = summarize(rows, tuned, core)
    out = HERE / "results" / ("nclt" if core == "original" else f"nclt_{core}")
    out.parent.mkdir(exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(short(result), indent=1) + "\n")
    out.with_suffix(".md").write_text(markdown(result))
    print(markdown(result))


if __name__ == "__main__":
    main()
