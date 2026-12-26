"""Sessions and scores of the NCLT benchmark."""

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
if importlib.util.find_spec("navfuse") is None:
    sys.path.insert(0, str(HERE.parent / "python"))

import navfuse as nf  # noqa: E402
from navfuse import _core  # noqa: E402

SESSIONS = (
    "2012-01-08",
    "2012-02-04",
    "2012-03-31",
    "2012-05-11",
    "2012-06-15",
    "2012-08-20",
    "2012-09-28",
    "2012-10-28",
    "2012-11-04",
    "2012-12-01",
    "2013-02-23",
    "2013-04-05",
)
DEVELOPMENT = "2012-02-04", "2012-06-15", "2012-08-20", "2012-09-28", "2013-04-05"

CHI2_95 = 5.991


def tuned_file(core="original"):
    return HERE / "baselines" / f"tuned_{core}.json"


def sessions(names=SESSIONS):
    """Yields (name, Log, Truth); the data folder is $NAVFUSE_DATA, as in download_nclt.py."""
    folder = Path(os.environ.get("NAVFUSE_DATA", "data")) / "nclt"
    for name in names:
        yield name, *nf.datasets.nclt.load(folder / name)


def run_filter(log, recover=True):
    """Output of the online filter, None with a core that has no filter."""
    if hasattr(_core, "filter"):
        return _core.filter(*log.arrays(), dict(lever=log.lever, recover=recover))


def at(times, t, xy):
    return np.column_stack([np.interp(times, t, c) for c in np.asarray(xy).T])


def score(est_xy, true_xy):
    """Error summary after one rigid alignment and without."""
    return {
        frame: nf.metrics.summary(nf.metrics.errors(est_xy, true_xy, align=frame == "aligned"))
        for frame in ("aligned", "unaligned")
    }


def evaluate(t, xy, truth):
    return score(at(truth.t, t, xy), truth.xy)


def evaluate_fixes(log, truth, within=0.3):
    """The nearest fix of every truth sample that has one."""
    a = log.arrays()
    i = np.clip(np.searchsorted(a.t_g, truth.t), 1, len(a.t_g) - 1)
    i -= truth.t - a.t_g[i - 1] < a.t_g[i] - truth.t
    near = np.abs(a.t_g[i] - truth.t) <= within
    return score(a.z_g[i[near]], truth.xy[near]) | dict(samples=int(near.sum()))


def nis(track, truth):
    """Squared distance to the truth in units of the covariance, after the alignment of the scores."""
    there = track.at(truth.t)
    C = at(truth.t, track.t, track.cov[:, :2, :2].reshape(-1, 4)).reshape(-1, 2, 2)
    R, shift = nf.metrics.align(there, truth.xy)
    d = there @ R.T + shift - truth.xy
    return np.einsum("ni,nij,nj->n", d, np.linalg.inv(R @ C @ R.T), d)


def coverage(track, truth):
    """Share of the truth samples inside the 95 % ellipse of the track."""
    return float((nis(track, truth) <= CHI2_95).mean())


def blackouts(log):
    a = log.arrays()
    return nf.metrics.blackouts(a.t_g[(a.t_g >= a.t_o[0]) & (a.t_g <= a.t_o[-1])])


def short(v):
    """Six significant digits are enough for a results file."""
    if isinstance(v, dict):
        return {k: short(x) for k, x in v.items()}
    return float(f"{v:.6g}") if isinstance(v, float) else v
