"""i2Nav-Robot sequences, read from the published text files (IMU increments, wheel speeds and angles, fixes, truth)."""

from pathlib import Path

import numpy as np

from ..log import Log, speed_steps
from ..track import Truth

WGS84_A, WGS84_E2 = 6378137.0, 6.69437999014e-3


def _read(path):
    with open(path) as f:
        delimiter = "," if "," in f.readline() else None
    return np.loadtxt(path, delimiter=delimiter, ndmin=2)


def _east_north(lat, lon, alt):
    lat, lon = np.radians(lat), np.radians(lon)
    w = 1 - WGS84_E2 * np.sin(lat[0]) ** 2
    meridian, normal = WGS84_A * (1 - WGS84_E2) / w**1.5, WGS84_A / np.sqrt(w)
    return (lon - lon[0]) * (normal + alt[0]) * np.cos(lat[0]), (lat - lat[0]) * (meridian + alt[0])


def load(folder, sequence, gnss="f9p", imu="adis16465", steer_sign=1.0, lever=(0.0, 0.0)):
    """Read one sequence. Returns (Log, Truth), the truth cut to the time span of the odometry.

    `steer_sign` is +1 when a positive wheel angle points to the left, `lever` the antenna in the body frame.
    """
    base = f"{Path(folder) / sequence}_"
    gyro = _read(f"{base}{imu.upper()}_IMU.txt")
    wheel = _read(f"{base}RANGER_ODO.txt")
    fix = _read(f"{base}{gnss.upper()}_GNSS.pos")
    gt = _read(f"{base}groundtruth.nav")

    wheel = wheel[(wheel[:, 0] >= gyro[0, 0]) & (wheel[:, 0] <= gyro[-1, 0])]
    t, speed, angle = wheel[:, 0], wheel[:, 1:5], steer_sign * wheel[:, 5:9]
    vx, vy = (speed * np.cos(angle)).mean(axis=1), (speed * np.sin(angle)).mean(axis=1)
    yaw = np.interp(t, gyro[:, 0], -np.cumsum(gyro[:, 3]))

    log = Log(lever=lever)
    log.add_odometry(t, *speed_steps(t, vx, vy, yaw))
    log.add_gnss(fix[:, 0], *_east_north(*fix[:, 1:4].T), sigma=fix[:, 4:6].mean(axis=1))
    gt = gt[(gt[:, 0] > t[0]) & (gt[:, 0] < t[-1])]
    return log, Truth(gt[:, 0], gt[:, 2], gt[:, 1])
