from dataclasses import dataclass
from typing import NamedTuple

import numpy as np


class Truth(NamedTuple):
    t: np.ndarray
    east: np.ndarray
    north: np.ndarray

    @property
    def xy(self):
        return np.column_stack([self.east, self.north])


def _poses(out):
    x, y, th = out["x"].T
    return out["t"], x, y, np.pi - (np.pi - th) % (2 * np.pi), out["cov"].reshape(-1, 3, 3)


class _At:
    def at(self, times):
        """East and north at the given times, linear between poses, held before the first and after the last one."""
        return np.column_stack([np.interp(times, self.t, self.x), np.interp(times, self.t, self.y)])


@dataclass(frozen=True)
class Track(_At):
    """Smoothed track, one pose per node.

    `gnss_weight` is how much each fix was believed, 0 to 1. `gnss_error` is the slow part of the error of the fixes,
    east and north per node; it has no rows with `gnss_model="white"`.
    """

    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray
    cov: np.ndarray
    scale: float
    yaw_bias: float
    gnss_weight: np.ndarray
    gnss_error: np.ndarray
    iters: int

    @classmethod
    def from_core(cls, out):
        return cls(*_poses(out), *(out[k] for k in ("scale", "bias", "gnss_weight", "gnss_error", "iters")))


@dataclass(frozen=True)
class FilterTrack(_At):
    """Track of the online filter, one pose per odometry sample.

    `mode` is 0 with one filter, 1 forked and without the new fixes, 2 forked and with them; `score` is the log-odds
    that they are right. `events` has rows of time, kind and score: kind 1 fork, 2 fixes trusted, 3 fixes dropped.
    `noise_scale` is the factor on the variance of the fixes, None with a core that does not adapt it.
    """

    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray
    cov: np.ndarray
    scale: np.ndarray
    yaw_bias: np.ndarray
    mode: np.ndarray
    score: np.ndarray
    events: np.ndarray
    noise_scale: np.ndarray | None = None

    @classmethod
    def from_core(cls, out):
        rest = (out[k] for k in ("scale", "bias", "mode", "score", "events"))
        return cls(*_poses(out), *rest, out.get("noise_scale"))
