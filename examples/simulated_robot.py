"""Fifteen minutes of a simulated robot: two minutes without GNSS, then a minute of fixes that are 40 m off."""

import numpy as np

import navfuse as nf

log, truth = nf.sim.drive(seed=1, duration=900, blackouts=[(300, 420)], wrong_clusters=[(420, 480, 40.0, 0.0, 2.0)])
track = nf.smooth(log)

fixes = log.arrays()
at_fix = np.column_stack([np.interp(fixes.t_g, truth.t, truth.east), np.interp(fixes.t_g, truth.t, truth.north)])
for name, e in [
    ("fixes", nf.metrics.errors(fixes.z_g, at_fix, align=False)),
    ("track", nf.metrics.errors(track.at(truth.t), truth.xy, align=False)),
]:
    s = nf.metrics.summary(e)
    print(f"{name}: rmse {s['rmse']:.2f} m, median {s['median']:.2f} m, max {s['max']:.2f} m")
print(f"wheel scale {track.scale:.4f}, yaw bias {track.yaw_bias:.1e} rad/s")
print(f"{(track.gnss_weight < 0.1).sum()} of {len(fixes.t_g)} fixes ignored")
