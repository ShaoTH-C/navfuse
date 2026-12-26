"""The Rust smoother against the numpy one: same steps, so the same numbers."""

import numpy as np
import pytest

import navfuse as nf
import reference_smoother as ref

core = pytest.importorskip("navfuse._core")
# the reference knows no other model
WHITE = dict(gnss_model="white")


def same(got, want):
    np.testing.assert_array_equal(got["t"], want["t"])
    assert np.abs(got["x"][:, :2] - want["x"][:, :2]).max() < 1e-6
    assert np.abs(ref.wrap(got["x"][:, 2] - want["x"][:, 2])).max() < 1e-7
    assert got["scale"] == pytest.approx(want["scale"], abs=1e-8)
    assert got["bias"] == pytest.approx(want["bias"], abs=1e-10)
    np.testing.assert_allclose(got["gnss_weight"], want["gnss_weight"], atol=1e-3)
    assert got["iters"] == want["iters"] == len(got["cost"])


@pytest.mark.parametrize(
    "seed, extra",
    [
        (0, {}),
        (1, dict(wrong_clusters=[(120, 180, 40.0, 0.0, 0.0)])),
        (2, dict(blackouts=[(100, 170)], wrong_clusters=[(170, 185, -25.0, 15.0, 3.0)], gnss_corr_sigma=2.0)),
    ],
)
def test_default_settings(seed, extra):
    a = nf.sim.drive(seed, 300, **extra)[0].arrays()
    got, want = core.smooth(*a, None, WHITE), ref.smooth(*a)
    same(got, want)
    cov = got["cov"].reshape(-1, 3, 3)
    np.testing.assert_allclose(cov, want["cov"], rtol=1e-5, atol=1e-10)


def test_every_residual_from_a_given_start():
    log, gt = nf.sim.drive(3, 200)
    a = log.arrays()
    rng = np.random.default_rng(0)
    path = ref.smooth(*a)["x"]
    k = np.arange(4, len(path) - 1, 9)
    log.add_pose(a.t_o[5 * k] + 0.3, *(path[k] + rng.normal(size=(len(k), 3)) * [0.3, 0.3, 0.02]).T, 0.3, 0.02)
    log.add_gnss(gt.t[3::10], gt.east[3::10], gt.north[3::10], sigma=0.5)
    cfg = dict(lever=(0.6, -0.2), stride=4, q_xy=0.03, kernel_c=3.0, inflate=2.0, tol=1e-6)
    init = ref.dead_reckon(a.u, path[0])[::4][: len(a.t_o) // 4]
    same(core.smooth(*log.arrays(), init, cfg | WHITE), ref.smooth(*log.arrays(), init, cfg))


def test_first_quarter_hour_of_a_real_session(nclt_session):
    a = nf.datasets.nclt.load(nclt_session)[0].arrays()
    a = a._replace(t_o=a.t_o[:4500], u=a.u[:4500])
    same(core.smooth(*a, None, WHITE), ref.smooth(*a))


def test_pinned_parameters():
    a = nf.sim.drive(1, 100)[0].arrays()
    cfg = dict(fit_scale=False, fit_bias=False)
    same(core.smooth(*a, None, cfg | WHITE), ref.smooth(*a, None, cfg))


def test_dead_reckoning_without_fixes():
    a = nf.sim.drive(1, 60)[0].arrays()
    none = np.empty(0), np.empty((0, 2)), np.empty(0), np.empty(0), np.empty((0, 3)), np.empty((0, 2))
    got = core.smooth(a.t_o, a.u, *none, None, WHITE)
    np.testing.assert_allclose(got["x"], ref.smooth(a.t_o, a.u, *none)["x"], atol=1e-9)
    assert got["scale"] == pytest.approx(1.0, abs=1e-12) and abs(got["bias"]) < 1e-12


def test_the_default_estimates_the_error_of_the_fixes():
    log = nf.sim.drive(2, 300, gnss_corr_sigma=4.0)[0]
    track = nf.smooth(log)
    assert track.gnss_error.shape == (len(track.t), 2) and np.abs(track.gnss_error).max() > 1.0
    named = nf.smooth(log, gnss_model="correlated")
    np.testing.assert_array_equal(track.gnss_error, named.gnss_error)
    np.testing.assert_array_equal(track.x, named.x)
    white = nf.smooth(log, gnss_model="white")
    assert white.gnss_error.shape == (0, 2) and np.abs(white.x - track.x).max() > 0.01
    with pytest.raises(ValueError, match="gnss_model"):
        nf.smooth(log, gnss_model="pink")


def test_smooth_returns_a_track():
    log, gt = nf.sim.drive(0, 120)
    track = nf.smooth(log, stride=10)
    assert len(track.t) == 60 and track.cov.shape == (60, 3, 3)
    assert np.sqrt((nf.metrics.errors(track.at(gt.t), gt.xy, align=False) ** 2).mean()) < 2.0


def test_unknown_setting():
    log = nf.sim.drive(0, 20)[0]
    with pytest.raises(ValueError):
        nf.smooth(log, no_such_setting=1)
