"""robot_localization's own EKF next to our rewrite of its planar part, on the benchmark sessions.

    python bench/compare_cores.py [DATE ...]

Both cores get the same events and settings: the published ones and those of bench/baselines/tuned_original.json.
Needs bench/baselines/fetch_rl.py once. Without dates it takes all twelve and writes bench/results/cores.md.
"""

import argparse
import json

import numpy as np

from baselines import rl
from common import HERE, SESSIONS, evaluate, sessions, tuned_file
from nclt import METHODS, METRICS, baseline

HEAD = """# Two cores of the baseline

`original` is `ekf.cpp` and `filter_base.cpp` of robot_localization 3.8.4, unchanged, behind the interface of
`bench/baselines/rl_original.cpp`. `planar` is `bench/baselines/rl_planar.cpp`, our rewrite of what they do in
`two_d_mode`. Same events, same settings, the same smoothing pass over the moments of each.
With the published settings a single fix can turn the heading by more than half a turn. The smoothing pass takes that
turn as the filter made it, before the core folds the angle; with the folded one the tracks part by up to 190 m.
"""


def compare(log, truth, tuned):
    """Baseline column -> distance between the two tracks, rejected fixes and errors of both."""
    row = {}
    for (name, ours, a), (_, theirs, b) in zip(baseline(log, tuned, "planar"), baseline(log, tuned)):
        apart = np.linalg.norm(a - b, axis=1)
        errors = [evaluate(out["t"], xy, truth)["aligned"] for out, xy in ((ours, a), (theirs, b))]
        row[name] = dict(
            max=float(apart.max()),
            rms=float(np.sqrt(np.mean(apart**2))),
            rejected=[ours["rejected"], theirs["rejected"]],
            **{m: [e[m] for e in errors] for m in METRICS},
        )
    return row


def table(title, rows, cell):
    columns = list(next(iter(rows.values())))
    lines = [f"## {title}\n", "| session | " + " | ".join(METHODS[c] for c in columns) + " |"]
    lines.append("|---|" + "--:|" * len(columns))
    lines += [" | ".join([f"| {name}", *(cell(row[c]) for c in columns)]) + " |" for name, row in rows.items()]
    return "\n".join(lines) + "\n"


def markdown(rows):
    def pair(metric, scale=1.0):
        return lambda c: " / ".join(f"{scale * v:.{1 if scale > 1 else 2}f}" for v in c[metric])

    parts = [
        HEAD,
        table("Distance between the two tracks (m), largest / RMS", rows, lambda c: f"{c['max']:.1e} / {c['rms']:.1e}"),
        table("Fixes rejected, planar / original", rows, lambda c: "{} / {}".format(*c["rejected"])),
    ]
    for metric, title in METRICS.items():
        parts.append(table(f"{title}, planar / original", rows, pair(metric, 100.0 if metric == "above_5m" else 1.0)))
    return "\n".join(parts)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dates", nargs="*", metavar="DATE")
    dates = p.parse_args().dates
    rl.library()
    tuned, rows = json.loads(tuned_file().read_text()), {}
    for name, log, truth in sessions(dates or SESSIONS):
        rows[name] = compare(log, truth, tuned)
        print(name, " ".join(f"{c['max']:.1e}" for c in rows[name].values()), flush=True)
    text = markdown(rows)
    if not dates:
        (HERE / "results/cores.md").write_text(text)
    print("\n" + text)


if __name__ == "__main__":
    main()
