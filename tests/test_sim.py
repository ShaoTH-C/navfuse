import numpy as np

from navfuse import sim


def test_same_seed_same_log():
    a, ta = sim.drive(5, 60, gnss_corr_sigma=2.0)
    b, tb = sim.drive(5, 60, gnss_corr_sigma=2.0)
    c, _ = sim.drive(6, 60, gnss_corr_sigma=2.0)
    assert all(np.array_equal(x, y) for x, y in zip(a.arrays(), b.arrays()))
    np.testing.assert_array_equal(ta.xy, tb.xy)
    assert not np.array_equal(a.arrays().z_g, c.arrays().z_g)


def test_speeds_and_stops():
    _, gt = sim.drive(0, 600)
    v = np.hypot(np.diff(gt.east), np.diff(gt.north)) / np.diff(gt.t)
    assert v.max() < 1.51
    assert 0.02 < (v < 0.01).mean() < 0.5


def test_odometry_follows_the_model():
    log, gt = sim.drive(1, 300, scale=1.02, yaw_bias=1e-3)
    t, u = log.arrays()[:2]
    turned = np.r_[0, np.cumsum(u[1:, 2] - 1e-3 * np.diff(t))]
    th = np.arctan2(gt.north[1] - gt.north[0], gt.east[1] - gt.east[0]) + turned
    c, s = np.cos(th[:-1]), np.sin(th[:-1])
    x = gt.east[0] + 1.02 * np.cumsum(c * u[1:, 0] - s * u[1:, 1])
    y = gt.north[0] + 1.02 * np.cumsum(s * u[1:, 0] + c * u[1:, 1])
    assert np.hypot(x - gt.east[1:], y - gt.north[1:]).max() < 10
    length = np.hypot(np.diff(gt.east), np.diff(gt.north)).sum()
    assert abs(length / u[:, 0].sum() - 1.02) < 0.005


def test_fix_noise():
    log, gt = sim.drive(2, 600, gnss_sigma=3.0)
    a = log.arrays()
    e = a.z_g - gt.xy
    assert abs(e.std() - 3.0) < 0.15
    np.testing.assert_array_equal(a.s_g, 3.0)


def test_correlated_fix_error():
    log, gt = sim.drive(2, 3000, gnss_sigma=0.0, gnss_corr_sigma=4.0, gnss_tau=30.0)
    e = log.arrays().z_g - gt.xy
    assert 3.0 < e.std() < 5.0
    lag = 150
    assert 0.15 < (e[lag:] * e[:-lag]).mean() / (e**2).mean() < 0.6


def test_blackouts_and_wrong_clusters():
    clean = sim.drive(3, 200)[0].arrays()
    wrong = [(80, 120, 40.0, -10.0, 0.0), (150, 160, 0.0, 0.0, 2.0)]
    a = sim.drive(3, 200, blackouts=[(50, 80)], wrong_clusters=wrong)[0].arrays()
    assert not ((a.t_g >= 50) & (a.t_g < 80)).any()
    d = a.z_g - clean.z_g[np.isin(clean.t_g, a.t_g)]
    shifted = (a.t_g >= 80) & (a.t_g < 120)
    wander = (a.t_g >= 150) & (a.t_g < 160)
    np.testing.assert_allclose(d[shifted], np.tile([40, -10], (shifted.sum(), 1)))
    np.testing.assert_array_equal(d[~shifted & ~wander], 0)
    assert np.abs(d[wander]).max() > 0
    np.testing.assert_array_equal(a.u, clean.u)
