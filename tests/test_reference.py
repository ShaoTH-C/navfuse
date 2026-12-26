import numpy as np
import pytest

import reference_smoother as ref
from navfuse import sim


def rms(out, gt):
    n = len(out["t"])
    return np.sqrt(((out["x"][:, :2] - gt.xy[::5][:n]) ** 2).sum(axis=1).mean())


def with_poses(log):
    """External poses on the track with a lever arm: turns every residual on."""
    a = log.arrays()
    t = np.arange(3.05, a.t_o[-1], 7.0)
    z = np.c_[np.interp(t, a.t_g, a.z_g[:, 0]), np.interp(t, a.t_g, a.z_g[:, 1]), np.linspace(-3, 3, len(t))]
    return a._replace(t_p=t, z_p=z, s_p=np.tile([0.5, 0.05], (len(t), 1)))


@pytest.mark.parametrize("seed", [0, 3])
def test_simulated_log(seed):
    log, gt = sim.drive(seed, 300)
    out = ref.smooth(*log.arrays())
    assert rms(out, gt) < 2.0
    assert abs(out["scale"] - 1.02) < 0.01
    assert out["iters"] == len(out["cost"]) < 25


def test_wrong_cluster_is_ignored():
    log, gt = sim.drive(0, 300, wrong_clusters=[(120, 180, 40.0, 0.0, 0.0)])
    out = ref.smooth(*log.arrays())
    assert rms(out, gt) < 2.5
    t_g = log.arrays().t_g
    bad = (t_g >= 120) & (t_g < 180)
    assert np.nanmax(out["gnss_weight"][bad]) < 0.1 < np.nanmedian(out["gnss_weight"][~bad])


def test_jacobian_against_central_differences():
    a = with_poses(sim.drive(4, 30)[0])
    cfg = ref.DEFAULTS | dict(lever=(0.4, -0.3))
    prob = ref.Problem(*a, cfg)
    X = ref.dead_reckon(a.u, (1.0, 2.0, 0.7))[::5][: prob.n]
    c2 = 1e30  # weights stay 1, the kernel is not part of the Jacobian
    _, J, _ = prob.linearize(X, 1.01, 3e-4, c2)
    v0 = np.r_[X.ravel(), 1.01, 3e-4]
    num = np.empty(J.shape)
    for i in range(len(v0)):
        r = []
        for h in (1e-6, -1e-6):
            v = v0.copy()
            v[i] += h
            r.append(prob.linearize(v[:-2].reshape(-1, 3), v[-2], v[-1], c2)[0])
        num[:, i] = (r[0] - r[1]) / 2e-6
    scale = np.abs(J.toarray()).max(axis=1, keepdims=True)
    assert (np.abs(num - J.toarray()) / scale).max() < 1e-6


def test_exact_log_is_reproduced():
    """Noise-free measurements with scale, bias and lever arm: the truth is the optimum of everything but the priors."""
    n, lever = 601, np.array([0.8, -0.5])
    t = np.arange(n) / 5
    true = ref.dead_reckon(np.c_[np.full(n, 0.2), np.full(n, 0.01), 0.03 * np.sin(t / 9)], (30.0, -20.0, 2.0))
    c, s = np.cos(true[:, 2]), np.sin(true[:, 2])
    d = np.diff(true, axis=0)
    u = np.zeros((n, 3))
    u[1:, 0] = (c[:-1] * d[:, 0] + s[:-1] * d[:, 1]) / 1.03
    u[1:, 1] = (c[:-1] * d[:, 1] - s[:-1] * d[:, 0]) / 1.03
    u[1:, 2] = d[:, 2] + 5e-4 / 5
    fix = true[::5, :2] + np.c_[c * lever[0] - s * lever[1], s * lever[0] + c * lever[1]][::5]
    empty = np.empty(0), np.empty((0, 3)), np.empty((0, 2))
    cfg = dict(lever=lever, scale_prior=1e3, bias_prior=1e3, tol=1e-9, gnss_sigma=0.1)
    out = ref.smooth(t, u, t[::5], fix, np.zeros(121), *empty, None, cfg)
    assert np.abs(out["x"] - true[::5][:120]).max() < 1e-3
    assert out["scale"] == pytest.approx(1.03, abs=1e-5)
    assert out["bias"] == pytest.approx(5e-4, abs=1e-7)


def test_no_fixes_is_dead_reckoning():
    a = sim.drive(1, 60)[0].arrays()
    none = np.empty(0), np.empty((0, 2)), np.empty(0), np.empty(0), np.empty((0, 3)), np.empty((0, 2))
    out = ref.smooth(a.t_o, a.u, *none)
    np.testing.assert_allclose(out["x"], ref.dead_reckon(a.u)[::5][:60])
    assert (out["scale"], out["bias"]) == (1.0, 0.0)


def test_poses_alone_fix_the_track():
    log, gt = sim.drive(1, 120)
    a = log.arrays()
    i = np.array([50, 300, 500])
    ahead = gt.xy[i + 1] - gt.xy[i]
    z = np.c_[gt.xy[i], np.arctan2(ahead[:, 1], ahead[:, 0])]
    none = np.empty(0), np.empty((0, 2)), np.empty(0)
    out = ref.smooth(a.t_o, a.u, *none, gt.t[i], z, np.tile([0.1, 0.1], (3, 1)))
    assert rms(out, gt) < 2.0


def test_pinned_parameters():
    a = sim.drive(1, 60)[0].arrays()
    out = ref.smooth(*a, None, dict(fit_scale=False, fit_bias=False))
    assert (out["scale"], out["bias"]) == (1.0, 0.0)
