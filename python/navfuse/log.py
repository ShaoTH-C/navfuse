from typing import NamedTuple

import numpy as np


class Arrays(NamedTuple):
    t_o: np.ndarray
    u: np.ndarray
    t_g: np.ndarray
    z_g: np.ndarray
    s_g: np.ndarray
    t_p: np.ndarray
    z_p: np.ndarray
    s_p: np.ndarray


def _stack(stream, t, **cols):
    t = np.array(t, dtype=float)
    if t.ndim != 1:
        raise ValueError(f"{stream}: t must be one-dimensional")
    table = np.empty((len(t), len(cols)))
    for i, (name, col) in enumerate(cols.items()):
        col = np.asarray(col, dtype=float)
        if col.shape not in ((), t.shape):
            raise ValueError(f"{stream}: {name} has shape {col.shape}, t has {t.shape}")
        table[:, i] = col
    return t, table


def _check(stream, t, table, strict=False):
    bad = ~(np.isfinite(t) & np.isfinite(table).all(axis=1))
    if bad.any():
        raise ValueError(f"{stream}: not finite at index {bad.argmax()}")
    back = np.diff(t) <= 0 if strict else np.diff(t) < 0
    if back.any():
        raise ValueError(f"{stream}: time does not increase at index {back.argmax() + 1}")


def _merge(parts, width):
    rows = np.concatenate(parts) if parts else np.empty((0, width))
    return rows[np.argsort(rows[:, 0], kind="stable")]


def speed_steps(t, vx, vy, yaw):
    """Body-frame increments from speeds and integrated yaw at the times t, midpoint rule."""
    dt, dyaw = np.diff(t), np.diff(yaw)
    fwd, left = (vx[1:] + vx[:-1]) / 2 * dt, (vy[1:] + vy[:-1]) / 2 * dt
    c, s = np.cos(dyaw / 2), np.sin(dyaw / 2)
    return np.r_[0.0, c * fwd - s * left], np.r_[0.0, s * fwd + c * left], np.r_[0.0, dyaw]


class Log:
    """Sensor streams of one drive, all on one clock (seconds) and in one east-north frame."""

    def __init__(self, lever=(0.0, 0.0)):
        self.lever = (float(lever[0]), float(lever[1]))
        self._odo = None
        self._gnss = []
        self._poses = []

    def add_odometry(self, t, dx, dy, dyaw):
        """Body-frame increments since the previous sample (forward, left, counter-clockwise); row 0 is ignored."""
        if self._odo is not None:
            raise ValueError("odometry: the log already has an odometry stream")
        t, u = _stack("odometry", t, dx=dx, dy=dy, dyaw=dyaw)
        u[:1] = 0.0
        _check("odometry", t, u, strict=True)
        self._odo = t, u

    def add_wheel_gyro(self, t, vx, vy, gyro_z):
        """Body speeds in m/s and yaw rate in rad/s at the times t, integrated to increments."""
        t, v = _stack("wheel_gyro", t, vx=vx, vy=vy, gyro_z=gyro_z)
        _check("wheel_gyro", t, v, strict=True)
        yaw = np.r_[0.0, np.cumsum((v[1:, 2] + v[:-1, 2]) / 2 * np.diff(t))]
        self.add_odometry(t, *speed_steps(t, v[:, 0], v[:, 1], yaw))

    def add_gnss(self, t, east, north, sigma=None):
        """Position fixes in m; sigma per axis as a number or one per fix, None takes `gnss_sigma` of the estimator."""
        t, z = _stack("gnss", t, east=east, north=north, sigma=0.0 if sigma is None else sigma)
        _check("gnss", t, z)
        self._gnss.append(np.c_[t, z])

    def add_pose(self, t, x, y, yaw, sigma_xy, sigma_yaw):
        """Absolute poses from another source, in the frame of the fixes."""
        t, z = _stack("pose", t, x=x, y=y, yaw=yaw, sigma_xy=sigma_xy, sigma_yaw=sigma_yaw)
        _check("pose", t, z)
        flat = (z[:, 3:] <= 0).any(axis=1)
        if flat.any():
            raise ValueError(f"pose: sigma must be positive at index {flat.argmax()}")
        self._poses.append(np.c_[t, z])

    def arrays(self):
        """The input arrays of the core, sorted by time."""
        if self._odo is None:
            raise ValueError("odometry: the log has no odometry")
        g, p = _merge(self._gnss, 4), _merge(self._poses, 6)
        parts = g[:, 0], g[:, 1:3], g[:, 3], p[:, 0], p[:, 1:4], p[:, 4:]
        return Arrays(*self._odo, *(np.ascontiguousarray(a) for a in parts))
