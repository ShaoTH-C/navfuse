"""White-noise smoother in NumPy and SciPy: same call and same result as navfuse._core.smooth."""

from collections import deque

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

DEFAULTS = dict(
    stride=5,
    q_xy=0.02,
    q_th=0.002,
    gnss_sigma=3.0,
    inflate=5.0,
    kernel_c=2.5,
    mu0=64.0,
    max_iters=25,
    tol=1e-3,
    scale_prior=0.02,
    bias_prior=1e-3,
    lever=(0.0, 0.0),
    fit_scale=True,
    fit_bias=True,
)


def wrap(a):
    return np.pi - (np.pi - a) % (2 * np.pi)


def dead_reckon(u, start=(0.0, 0.0, 0.0)):
    d = np.vstack([np.zeros(3), u[1:]])
    th = start[2] + np.cumsum(d[:, 2])
    before = np.r_[start[2], th[:-1]]
    c, s = np.cos(before), np.sin(before)
    x = start[0] + np.cumsum(c * d[:, 0] - s * d[:, 1])
    y = start[1] + np.cumsum(s * d[:, 0] + c * d[:, 1])
    return np.c_[x, y, th]


def compound(u, stride, n):
    first = np.arange(n - 1) * stride
    x, y, a, length = np.zeros((4, n - 1))
    for i in range(1, stride + 1):
        dx, dy, dth = u[first + i].T
        c, s = np.cos(a), np.sin(a)
        x, y, a = x + c * dx - s * dy, y + s * dx + c * dy, a + dth
        length = length + np.abs(dx)
    return np.c_[x, y, a], length


def start_pose(t_o, u, t_g, z_g):
    p0 = np.median(z_g[:25], axis=0)
    path = dead_reckon(u)
    dist = np.hypot(path[:, 0], path[:, 1])
    i = np.argmax(dist > 40) if dist.max() > 40 else np.argmax(dist)
    j = np.searchsorted(t_g, t_o[i])
    d = np.median(z_g[max(j - 5, 0) : j + 5], axis=0) - p0
    return np.array([p0[0], p0[1], wrap(np.arctan2(d[1], d[0]) - np.arctan2(path[i, 1], path[i, 0]))])


def seed_filter(t_o, u, t_g, z_g, cfg):
    x = start_pose(t_o, u, t_g, z_g)
    P = np.diag([25.0, 25.0, 0.05])
    R = np.eye(2) * (cfg["gnss_sigma"] * cfg["inflate"]) ** 2
    out = np.zeros((len(t_o), 3))
    pairs = deque(maxlen=50)
    rejected = j = 0
    for i in range(len(t_o)):
        if i:
            dx, dy, dth = u[i]
            c, s = np.cos(x[2]), np.sin(x[2])
            gx, gy = c * dx - s * dy, s * dx + c * dy
            d = np.hypot(dx, dy)
            q = cfg["q_xy"] ** 2 * d + 1e-6
            F = np.array([[1.0, 0.0, -gy], [0.0, 1.0, gx], [0.0, 0.0, 1.0]])
            x = x + [gx, gy, dth]
            P = F @ P @ F.T + np.diag([q, q, cfg["q_th"] ** 2 * (d + abs(dth)) + 1e-9])
        while j < len(t_g) and t_g[j] <= t_o[i]:
            z = z_g[j]
            j += 1
            r = z - x[:2]
            S = P[:2, :2] + R
            pairs.append(r)
            if r @ np.linalg.solve(S, r) > 3.72**2:
                rejected += 1
                if rejected >= 50:
                    shift = np.median(pairs, axis=0)
                    if np.median(np.linalg.norm(np.array(pairs) - shift, axis=1)) < 4.0:
                        x = x + [*shift, 0.0]
                        P = np.diag([25.0, 25.0, max(P[2, 2], 0.02)])
                        rejected = 0
                        pairs.clear()
                continue
            rejected = 0
            K = P[:, :2] @ np.linalg.inv(S)
            x = x + K @ r
            A = np.eye(3)
            A[:, :2] -= K
            P = A @ P @ A.T + K @ R @ K.T
        out[i] = x
    return out


def first_guess(t_o, u, t_g, z_g, t_p, z_p, cfg):
    if len(t_g):
        return seed_filter(t_o, u, t_g, z_g, cfg)
    path = dead_reckon(u)
    if len(t_p):
        i = np.searchsorted(t_o, t_p[0])
        turn = z_p[0, 2] - path[i, 2]
        path = dead_reckon(u, (0.0, 0.0, turn))
        path[:, :2] += z_p[0, :2] - path[i, :2]
    return path


def assemble(blocks, width):
    res, rows, cols, vals, m = [], [], [], [], 0
    for r, parts in blocks:
        row = np.arange(m, m + len(r))
        for col, val in parts:
            rows.append(row)
            cols.append(np.broadcast_to(col, row.shape))
            vals.append(np.broadcast_to(val, row.shape))
        res.append(r)
        m += len(r)
    J = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(m, width))
    return np.concatenate(res), J


class Problem:
    def __init__(self, t_o, u, t_g, z_g, s_g, t_p, z_p, s_p, cfg):
        self.cfg = cfg
        self.n = len(t_o) // cfg["stride"]
        self.t = t_o[: self.n * cfg["stride"] : cfg["stride"]]
        self.dt = np.diff(self.t)
        self.u, length = compound(u, cfg["stride"], self.n)
        self.w_xy = 1 / np.sqrt(cfg["q_xy"] ** 2 * length + 1e-4)
        self.w_th = 1 / np.sqrt(cfg["q_th"] ** 2 * (length + np.abs(self.u[:, 2])) + 1e-8)
        self.fix = (t_g >= self.t[0]) & (t_g <= self.t[-1])
        self.gnss = self.between(t_g[self.fix])
        self.z_g = z_g[self.fix]
        self.s_g = np.where(s_g > 0, s_g, cfg["gnss_sigma"])[self.fix]
        pose = (t_p >= self.t[0]) & (t_p <= self.t[-1])
        self.pose = self.between(t_p[pose])
        self.z_p, self.s_p = z_p[pose], s_p[pose]

    def between(self, times):
        k = np.clip(np.searchsorted(self.t, times) - 1, 0, self.n - 2)
        return k, (times - self.t[k]) / self.dt[k]

    def linearize(self, X, scale, bias, c2):
        """Residuals, Jacobian and fix weights; c2 = c^2 mu."""
        n, cfg = self.n, self.cfg
        S, B = 3 * n, 3 * n + 1
        i = 3 * np.arange(n - 1)
        c, s = np.cos(X[:-1, 2]), np.sin(X[:-1, 2])
        gx, gy = c * self.u[:, 0] - s * self.u[:, 1], s * self.u[:, 0] + c * self.u[:, 1]
        step = np.diff(X, axis=0)
        w, v = self.w_xy, self.w_th
        blocks = [
            (w * (step[:, 0] - scale * gx), [(i, -w), (i + 3, w), (i + 2, w * scale * gy), (S, -w * gx)]),
            (w * (step[:, 1] - scale * gy), [(i + 1, -w), (i + 4, w), (i + 2, -w * scale * gx), (S, -w * gy)]),
            (v * (step[:, 2] - self.u[:, 2] + bias * self.dt), [(i + 2, -v), (i + 5, v), (B, v * self.dt)]),
        ]

        k, a = self.gnss
        p = (1 - a)[:, None] * X[k] + a[:, None] * X[k + 1]
        k = 3 * k
        c, s = np.cos(p[:, 2]), np.sin(p[:, 2])
        lx, ly = cfg["lever"]
        ax, ay = c * lx - s * ly, s * lx + c * ly
        g = p[:, :2] + np.c_[ax, ay] - self.z_g
        weight = c2 / (c2 + (g**2).sum(axis=1) / self.s_g**2)
        w = weight / (self.s_g * cfg["inflate"])
        near, far = w * (1 - a), w * a
        blocks += [
            (w * g[:, 0], [(k, near), (k + 3, far), (k + 2, -near * ay), (k + 5, -far * ay)]),
            (w * g[:, 1], [(k + 1, near), (k + 4, far), (k + 2, near * ax), (k + 5, far * ax)]),
        ]

        k, a = self.pose
        p = (1 - a)[:, None] * X[k] + a[:, None] * X[k + 1]
        k = 3 * k
        g = p[:, :2] - self.z_p[:, :2]
        w = c2 / (c2 + (g**2).sum(axis=1) / self.s_p[:, 0] ** 2) / self.s_p[:, 0]
        v = 1 / self.s_p[:, 1]
        blocks += [
            (w * g[:, 0], [(k, w * (1 - a)), (k + 3, w * a)]),
            (w * g[:, 1], [(k + 1, w * (1 - a)), (k + 4, w * a)]),
            (v * wrap(p[:, 2] - self.z_p[:, 2]), [(k + 2, v * (1 - a)), (k + 5, v * a)]),
        ]

        blocks += [
            (np.array([(scale - 1) / cfg["scale_prior"]]), [(S, 1 / cfg["scale_prior"])]),
            (np.array([bias / cfg["bias_prior"]]), [(B, 1 / cfg["bias_prior"])]),
        ]
        r, J = assemble(blocks, 3 * n + 2)
        free = np.ones(3 * n + 2)
        free[S], free[B] = cfg["fit_scale"], cfg["fit_bias"]
        return r, J @ sp.diags(free), weight


def smooth(t_o, u, t_g, z_g, s_g, t_p, z_p, s_p, init=None, cfg=None):
    cfg = DEFAULTS | (cfg or {})
    prob = Problem(t_o, u, t_g, z_g, s_g, t_p, z_p, s_p, cfg)
    n = prob.n
    if init is None:
        g = (t_g >= t_o[0]) & (t_g <= t_o[-1])
        p = (t_p >= t_o[0]) & (t_p <= t_o[-1])
        init = first_guess(t_o, u, t_g[g], z_g[g], t_p[p], z_p[p], cfg)[: n * cfg["stride"] : cfg["stride"]]
    X = np.array(init, dtype=float)
    scale, bias, cost = 1.0, 0.0, []
    weights = np.full(len(t_g), np.nan)
    out = dict(t=prob.t, x=X, scale=scale, bias=bias, gnss_weight=weights, iters=0, cost=np.array(cost))
    if not len(prob.z_g) and not len(prob.z_p):
        return out

    for it in range(cfg["max_iters"]):
        r, J, weight = prob.linearize(X, scale, bias, cfg["kernel_c"] ** 2 * max(1.0, cfg["mu0"] * 0.5**it))
        H = (J.T @ J + 1e-9 * sp.eye(3 * n + 2)).tocsc()
        lu = splu(H, permc_spec="NATURAL", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        d = lu.solve(-(J.T @ r))
        X += d[: 3 * n].reshape(n, 3)
        scale += d[3 * n]
        bias += d[3 * n + 1]
        cost.append(r @ r)
        if it > 8 and np.abs(d[: 3 * n]).max() < cfg["tol"]:
            break

    weights[prob.fix] = weight
    out.update(scale=scale, bias=bias, iters=len(cost), cost=np.array(cost))
    if n <= 400:
        C = np.linalg.inv(H.toarray())
        out["cov"] = np.array([C[3 * k : 3 * k + 3, 3 * k : 3 * k + 3] for k in range(n)])
    return out
