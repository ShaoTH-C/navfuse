"""Pick the settings of the robot_localization baseline on the five development sessions.

    python bench/tune_baseline.py [--core planar]

Once for the filtered and once for the smoothed output, by the lowest geometric mean of the median error.
Writes bench/baselines/tuned_original.json, or tuned_planar.json for our rewrite. The original takes about ten minutes;
finished settings are kept next to the compiled core, so a run that was stopped goes on where it was.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from baselines import rl
from common import DEVELOPMENT, evaluate, sessions, tuned_file

KINDS = "filtered", "smoothed"


def errors_of(settings, sessions, core):
    errors = {kind: {} for kind in KINDS}
    for name, log, truth in sessions:
        out = rl.run(log, settings, core=core)
        for kind in KINDS:
            errors[kind][name] = evaluate(out["t"], out[kind], truth)
    return errors


def tune(sessions, grid, core="original", notes=None):
    """notes: a file with one line per finished setting, [settings, errors]."""
    sessions = list(sessions)
    lines = notes.read_text().splitlines() if notes and notes.exists() else []
    done = {json.dumps(settings): errors for settings, errors in map(json.loads, lines)}
    runs = {kind: [] for kind in KINDS}
    for settings in grid:
        key = json.dumps(settings)
        if key not in done:
            done[key] = errors_of(settings, sessions, core)
            if notes:
                with open(notes, "a") as f:
                    f.write(json.dumps([settings, done[key]]) + "\n")
        errors = done[key]
        for kind in KINDS:
            medians = [e["aligned"]["median"] for e in errors[kind].values()]
            score = float(np.exp(np.log(medians).mean()))
            runs[kind].append(dict(score=score, settings=settings, sessions=errors[kind]))

    out = {}
    for kind in KINDS:
        ranked = sorted(runs[kind], key=lambda r: r["score"])
        best = [dict(score=r["score"]) | {k: r["settings"][k] for k in ("Rg", "Q", "gate_gps")} for r in ranked[:5]]
        out[kind] = ranked[0] | dict(best=best)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--core", choices=rl.CORES, default="original", help="robot_localization's sources or our rewrite")
    core = p.parse_args().core

    library = Path(rl.library(core)._name)
    notes = library.with_name(f"tune_{core}_{library.stat().st_mtime:.0f}.jsonl")
    tuned = tune(sessions(DEVELOPMENT), rl.grid(), core, notes)
    tuned_file(core).write_text(json.dumps(tuned, indent=1) + "\n")
    for kind in KINDS:
        print(f"{kind}: geometric mean of the median error over {len(DEVELOPMENT)} sessions")
        for b in tuned[kind]["best"]:
            q_xy, _, q_yaw = b["Q"][:3]
            print(f"  {b['score']:.3f} m  Rg {b['Rg']:g}  Q yaw {q_yaw:g}  Q xy {q_xy:g}  gate {b['gate_gps']:g}")


if __name__ == "__main__":
    main()
