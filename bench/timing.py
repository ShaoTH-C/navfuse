"""Run time of the smoother and the online filter on the benchmark sessions, smallest of 7 runs each.

    python bench/timing.py [DATE ...]

Without dates it takes all twelve and writes bench/results/timing.md. Only an idle machine gives useful numbers.
"""

import argparse
import time

import numpy as np

from common import HERE, SESSIONS, _core, sessions

REPEATS = 7


def best_ms(run):
    took = []
    for _ in range(REPEATS):
        began = time.perf_counter()
        run()
        took.append(time.perf_counter() - began)
    return 1e3 * min(took)


def measure(log):
    """Minutes, nodes, odometry samples, fixes, smoother ms, filter ms."""
    a, lever = log.arrays(), dict(lever=log.lever)
    nodes = len(_core.smooth(*a, None, lever)["t"])
    smoother, online = best_ms(lambda: _core.smooth(*a, None, lever)), best_ms(lambda: _core.filter(*a, lever))
    return np.ptp(a.t_o) / 60, nodes, len(a.t_o), len(a.t_g), smoother, online


def markdown(rows):
    lines = [
        "| session | minutes | nodes | odometry samples | fixes | smoother (ms) | filter (ms) |",
        "|---|" + "--:|" * 6,
    ]
    for name, row in (rows | {"median": np.median(list(rows.values()), axis=0)}).items():
        lines.append("| {} | {:.0f} | {:.0f} | {:.0f} | {:.0f} | {:.1f} | {:.1f} |".format(name, *row))
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dates", nargs="*", metavar="DATE")
    dates = p.parse_args().dates
    table = markdown({name: measure(log) for name, log, _ in sessions(dates or SESSIONS)})
    if not dates:
        (HERE / "results/timing.md").write_text(table)
    print(table)


if __name__ == "__main__":
    main()
