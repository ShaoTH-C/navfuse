import numpy as np

from .log import Log
from .track import Truth

FINE_HZ = 50.0
Q_XY, Q_TH, EPS_P, EPS_TH = 0.02, 0.002, 1e-6, 1e-9


def _smooth_steps(rng, t, draw, hold, width):
    """A new target every hold[0]..hold[1] seconds, blended over `width` seconds."""
    y, start = np.empty(len(t)), 0.0
    while start <= t[-1]:
        y[t >= start] = draw()
        start += rng.uniform(*hold)
    half = int(width * FINE_HZ / 2)
    h = np.hanning(2 * half + 3)[1:-1]
    return np.convolve(np.pad(y, half, mode="edge"), h / h.sum(), mode="valid")


def _integral(y):
    return np.r_[0.0, np.cumsum((y[1:] + y[:-1]) / 2)] / FINE_HZ


def _gauss_markov(rng, t, sigma, tau):
    n = rng.standard_normal((len(t), 2)) * sigma
    a = np.exp(-np.diff(t) / tau)
    for i in range(1, len(t)):
        n[i] = a[i - 1] * n[i - 1] + np.sqrt(1 - a[i - 1] ** 2) * n[i]
    return n


def drive(
    seed=0,
    duration=600.0,
    odo_hz=5.0,
    gnss_hz=5.0,
    scale=1.02,
    yaw_bias=2e-4,
    gnss_sigma=3.0,
    gnss_corr_sigma=0.0,
    gnss_tau=60.0,
    blackouts=(),
    wrong_clusters=(),
):
    """Planar robot on a random smooth path with stops. Returns (Log, Truth), the truth at the odometry times.

    `blackouts` are (t0, t1) without fixes, `wrong_clusters` are (t0, t1, offset_east, offset_north, wander_sigma).
    """
    rng = np.random.default_rng(seed)
    cluster_rng = np.random.default_rng([seed, 1])

    fine = np.arange(int(duration * FINE_HZ) + 1) / FINE_HZ
    v = _smooth_steps(rng, fine, lambda: rng.uniform(0.5, 1.5) * (rng.random() > 0.15), (8, 30), 4.0)
    curvature = _smooth_steps(rng, fine, lambda: rng.normal(0.0, 0.05), (8, 25), 4.0)
    yaw = rng.uniform(-np.pi, np.pi) + _integral(v * curvature)
    path = np.c_[_integral(v * np.cos(yaw)), _integral(v * np.sin(yaw)), yaw]

    def true_pose(t):
        return np.column_stack([np.interp(t, fine, c) for c in path.T])

    t = np.arange(int(duration * odo_hz) + 1) / odo_hz
    pose = true_pose(t)
    step = np.diff(pose, axis=0)
    c, s = np.cos(pose[:-1, 2]), np.sin(pose[:-1, 2])
    d = np.c_[c * step[:, 0] + s * step[:, 1], c * step[:, 1] - s * step[:, 0]]
    dist, turn = np.hypot(*d.T), step[:, 2]
    d += rng.standard_normal(d.shape) * np.sqrt(Q_XY**2 * dist + EPS_P)[:, None]
    turn = turn + yaw_bias / odo_hz + rng.standard_normal(len(turn)) * np.sqrt(Q_TH**2 * (dist + abs(turn)) + EPS_TH)

    tg = np.arange(int(duration * gnss_hz) + 1) / gnss_hz
    fix = true_pose(tg)[:, :2] + rng.standard_normal((len(tg), 2)) * gnss_sigma
    fix += _gauss_markov(rng, tg, gnss_corr_sigma, gnss_tau)
    for t0, t1, east, north, wander in wrong_clusters:
        hit = (tg >= t0) & (tg < t1)
        fix[hit] += [east, north] + _gauss_markov(cluster_rng, tg[hit], wander, gnss_tau)
    keep = np.ones(len(tg), bool)
    for t0, t1 in blackouts:
        keep &= (tg < t0) | (tg >= t1)

    log = Log()
    log.add_odometry(t, *np.vstack([np.zeros(3), np.c_[d / scale, turn]]).T)
    log.add_gnss(tg[keep], *fix[keep].T, sigma=gnss_sigma)
    return log, Truth(t, pose[:, 0], pose[:, 1])
