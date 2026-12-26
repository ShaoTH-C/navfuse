"""Smooth one NCLT session fetched with bench/download_nclt.py.

    python examples/nclt_session.py data/nclt/2012-06-15
"""

import sys

import navfuse as nf

log, truth = nf.datasets.nclt.load(sys.argv[1])
track = nf.smooth(log)

s = nf.metrics.summary(nf.metrics.errors(track.at(truth.t), truth.xy))
print(f"{len(track.t)} nodes, {track.iters} iterations, wheel scale {track.scale:.4f}")
print(f"rmse {s['rmse']:.2f} m, median {s['median']:.2f} m, max {s['max']:.1f} m, above 5 m {s['above_5m']:.1%}")
for t0, t1 in nf.metrics.blackouts(log.arrays().t_g):
    print(f"no fix from {t0 - track.t[0]:.0f} s to {t1 - track.t[0]:.0f} s")
