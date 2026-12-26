"""The EKF of robot_localization with an RTS pass over its own moments, compiled on first use.

core="original" is its own source files (rl_original.cpp around what fetch_rl.py loads), core="planar" our rewrite of
what they do in two_d_mode (rl_planar.cpp).
"""

import ctypes
import functools
import itertools
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.append(str(HERE.parents[1] / "tests"))

from reference_smoother import start_pose  # noqa: E402

FETCHED = "build/robot_localization"
CORES = dict(
    planar=["rl_planar.cpp"],
    original=["rl_original.cpp", *(f"{FETCHED}/src/{name}.cpp" for name in ("ekf", "filter_base", "filter_utilities"))],
)
FLAGS = dict(
    planar=["-O2"],
    original=["-std=c++17", "-O2", "-DNDEBUG", "-Ishim", f"-I{FETCHED}/include", "-Ibuild/eigen"],
)

PUBLISHED = dict(
    Q=[0.05, 0.05, 0.06, 0.025, 0.025, 0.02, 0.01, 0.01],
    Rt=[0.04, 0.01, 0.001],
    wz_var=9e-6,
    Rg=9.0,
    gate_gps=3.72,
    gate_twist=4.03,
    P0=[9.0, 9.0, 0.05, 0.04, 0.01, 0.001, 1e-9, 1e-9],
)


def grid():
    """The 96 settings of the tuning."""
    fix_var = 9.0, 100.0, 400.0, 900.0, 3600.0, 14400.0
    q_yaw = 0.06, 1e-3, 1e-5, 1e-7
    q_xy = 0.05, 1e-3
    gate = 3.72, 1e9
    for r, yaw, xy, g in itertools.product(fix_var, q_yaw, q_xy, gate):
        yield PUBLISHED | dict(Q=[xy, xy, yaw, *PUBLISHED["Q"][3:]], Rg=r, gate_gps=g)


@functools.cache
def library(core="original"):
    if core == "original" and not (HERE / "build/eigen").exists():
        raise FileNotFoundError("robot_localization's own sources are not here, run bench/baselines/fetch_rl.py first")
    windows = sys.platform == "win32"
    target = HERE / "build" / f"rl_{core}{'.dll' if windows else '.so'}"
    sources = [HERE / name for name in CORES[core]] + list(HERE.glob("shim/**/*.h*"))
    if not target.exists() or target.stat().st_mtime < max(f.stat().st_mtime for f in sources):
        target.parent.mkdir(exist_ok=True)
        shared = ["-shared", "-static" if windows else "-fPIC"]
        command = ["g++", *FLAGS[core], *shared, *CORES[core], "-o", f"build/{target.name}"]
        subprocess.run(command, cwd=HERE, check=True)
    lib = ctypes.CDLL(str(target))
    vec = np.ctypeslib.ndpointer(float, flags="C_CONTIGUOUS")
    lib.run.argtypes = [vec, ctypes.c_int, vec, vec, vec, vec] + [ctypes.c_double] * 4 + [vec, vec]
    lib.run.restype = ctypes.c_int
    return lib


def events(log):
    """Rows (t, kind, a, b, c) by time: kind 0 a twist per odometry step of at most 0.5 s, kind 1 a fix."""
    a = log.arrays()
    dt = np.diff(a.t_o)
    twist = np.c_[a.t_o[1:], np.zeros(len(dt)), a.u[1:] / dt[:, None]][dt <= 0.5]
    inside = (a.t_g > a.t_o[0]) & (a.t_g < a.t_o[-1])
    fix = np.c_[a.t_g, np.ones(len(a.t_g)), a.z_g, np.zeros(len(a.t_g))][inside]
    rows = np.concatenate([twist, fix])
    return rows[np.argsort(rows[:, 0], kind="stable")]


def first_pose(log):
    a = log.arrays()
    inside = (a.t_g >= a.t_o[0]) & (a.t_g <= a.t_o[-1])
    return start_pose(a.t_o, a.u, a.t_g[inside], a.z_g[inside])


def run(log, settings, start=None, core="original"):
    """Positions per event, filtered and smoothed, and the number of fixes the gate refused."""
    ev = events(log)
    x0 = np.r_[first_pose(log) if start is None else start, np.zeros(5)]
    P0, Q, Rt = (np.array(settings[k], dtype=float) for k in ("P0", "Q", "Rt"))
    scalars = (settings[k] for k in ("wz_var", "Rg", "gate_gps", "gate_twist"))
    filtered, smoothed = np.empty((2, len(ev), 2))
    rejected = library(core).run(ev, len(ev), x0, P0, Q, Rt, *scalars, filtered, smoothed)
    if rejected < 0:
        raise ArithmeticError("the smoothing pass met a singular covariance")
    return dict(t=ev[:, 0], filtered=filtered, smoothed=smoothed, rejected=rejected)
