import numpy as np


def align(est_xy, true_xy):
    """Rotation R and shift t (no scale) that bring est_xy closest to true_xy: est_xy @ R.T + t."""
    est_xy, true_xy = np.asarray(est_xy, float), np.asarray(true_xy, float)
    ma, mb = est_xy.mean(axis=0), true_xy.mean(axis=0)
    a, b = est_xy - ma, true_xy - mb
    th = np.arctan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum())
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, -s], [s, c]])
    return R, mb - R @ ma


_align = align


def errors(est_xy, true_xy, align=True):
    """Horizontal distance to the truth per sample, by default after one rigid alignment."""
    est_xy, true_xy = np.asarray(est_xy, float), np.asarray(true_xy, float)
    if align:
        R, t = _align(est_xy, true_xy)
        est_xy = est_xy @ R.T + t
    return np.linalg.norm(est_xy - true_xy, axis=1)


def summary(e):
    """RMSE, median, 95th percentile and maximum in m, and the share of samples above 5 m."""
    e = np.asarray(e, float)
    return dict(
        rmse=float(np.sqrt((e**2).mean())),
        median=float(np.median(e)),
        p95=float(np.percentile(e, 95)),
        max=float(e.max()),
        above_5m=float((e > 5).mean()),
    )


def blackouts(t_fix, min_gap=10.0):
    """Stretches of at least min_gap seconds between two consecutive fixes, as (last before, first after)."""
    t = np.asarray(t_fix, float)
    i = np.flatnonzero(np.diff(t) >= min_gap)
    return list(zip(t[i].tolist(), t[i + 1].tolist()))
