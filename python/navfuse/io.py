"""Logs and tracks as CSV files. The first line names the columns, their order is free.

odometry.csv: t, dx, dy, dyaw
gnss.csv: t, east, north and, if the receiver gives one, sigma
poses.csv: t, x, y, yaw, sigma_xy, sigma_yaw
"""

from pathlib import Path

import numpy as np

from .log import Log


def _columns(path, needed, optional=()):
    with open(path, encoding="utf-8-sig") as f:
        names = [name.strip() for name in f.readline().split(",")]
        for name in needed:
            if name not in names:
                raise ValueError(f"{path.name}: no column {name} in the first line")
        try:
            table = np.loadtxt(f, delimiter=",", ndmin=2)
        except ValueError as e:
            raise ValueError(f"{path.name}: {e}") from None
    if table.size and table.shape[1] != len(names):
        raise ValueError(f"{path.name}: {len(names)} names in the first line, {table.shape[1]} columns below")
    table = table.reshape(-1, len(names))
    return [table[:, names.index(name)] for name in (*needed, *optional) if name in names]


def read_log(folder, lever=(0.0, 0.0)):
    """Read odometry.csv and gnss.csv, poses.csv or both from a folder."""
    folder = Path(folder)
    log = Log(lever)
    log.add_odometry(*_columns(folder / "odometry.csv", ("t", "dx", "dy", "dyaw")))
    gnss, poses = folder / "gnss.csv", folder / "poses.csv"
    if not gnss.exists() and not poses.exists():
        raise ValueError(f"{folder}: neither gnss.csv nor poses.csv")
    if gnss.exists():
        log.add_gnss(*_columns(gnss, ("t", "east", "north"), ("sigma",)))
    if poses.exists():
        log.add_pose(*_columns(poses, ("t", "x", "y", "yaw", "sigma_xy", "sigma_yaw")))
    return log


def write_track(path, track):
    """Write one row per node: t,x,y,yaw,sigma_x,sigma_y."""
    sigma = np.sqrt(track.cov[:, [0, 1], [0, 1]])
    rows = np.column_stack([track.t, track.x, track.y, track.yaw, sigma])
    fmt = ["%.6f", "%.4f", "%.4f", "%.6f", "%.4f", "%.4f"]
    np.savetxt(path, rows, fmt=fmt, delimiter=",", header="t,x,y,yaw,sigma_x,sigma_y", comments="")
