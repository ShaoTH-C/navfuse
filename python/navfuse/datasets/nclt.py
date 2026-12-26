"""NCLT sessions: gps.csv, odometry_mu.csv and gt_sparse.csv (rows sampled from groundtruth_DATE.csv)."""

from pathlib import Path

import numpy as np

from ..log import Log
from ..track import Truth

# local frame and radii of the dataset's own tools
LAT0, LON0 = np.radians([42.293227, -83.709657])
RE, RP = 6378135.0, 6356750.0
_D = (RE * np.cos(LAT0)) ** 2 + (RP * np.sin(LAT0)) ** 2
R_NS, R_EW = (RE * RP) ** 2 / _D**1.5, RE**2 / np.sqrt(_D)


def _parse(folder):
    t, mode, lat, lon = np.loadtxt(folder / "gps.csv", delimiter=",", usecols=(0, 1, 3, 4), unpack=True)
    ok = mode == 3
    fix = np.c_[t / 1e6, np.sin(lon - LON0) * R_EW * np.cos(LAT0), np.sin(lat - LAT0) * R_NS][ok]
    odo = np.loadtxt(folder / "odometry_mu.csv", delimiter=",", usecols=(0, 1, 2, 6)) / [1e6, 1, -1, -1]
    gt = np.loadtxt(folder / "gt_sparse.csv", delimiter=",", usecols=(0, 2, 1)) / [1e6, 1, 1]
    gt = gt[np.isfinite(gt).all(axis=1)]
    gt = gt[np.argsort(gt[:, 0])]
    gt = gt[(gt[:, 0] > odo[0, 0]) & (gt[:, 0] < odo[-1, 0])]
    return dict(fix=fix, odo=odo, gt=gt)


def load(folder):
    """Read one session. Returns (Log, Truth), the truth cut to the time span of the odometry."""
    folder = Path(folder)
    cache = folder / "cache_v1.npz"
    if not cache.exists():
        np.savez(cache, **_parse(folder))
    with np.load(cache) as z:
        fix, odo, gt = z["fix"], z["odo"], z["gt"]
    log = Log()
    log.add_odometry(*odo.T)
    log.add_gnss(*fix.T)
    return log, Truth(*gt.T)
