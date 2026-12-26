import numpy as np
import pytest

from navfuse import metrics


@pytest.fixture
def moved():
    rng = np.random.default_rng(3)
    true = rng.normal(size=(50, 2)) * [100, 30] + [400, -200]
    c, s = np.cos(2.5), np.sin(2.5)
    R, t = np.array([[c, -s], [s, c]]), np.array([12.0, -7.0])
    return true, (true - t) @ R, R, t


def test_align_recovers_rotation_and_shift(moved):
    true, est, R, t = moved
    got_R, got_t = metrics.align(est, true)
    np.testing.assert_allclose(got_R, R, atol=1e-12)
    np.testing.assert_allclose(got_t, t, atol=1e-9)


def test_align_beats_nearby_transforms(moved):
    true, est, _, _ = moved
    est = est + np.random.default_rng(4).normal(size=est.shape)
    best = (metrics.errors(est, true) ** 2).sum()
    R, t = metrics.align(est, true)
    for turn, shift in [(1e-3, 0), (-1e-3, 0), (0, 0.05), (0, -0.05)]:
        c, s = np.cos(turn), np.sin(turn)
        moved_xy = (est @ R.T + t - true.mean(axis=0)) @ np.array([[c, s], [-s, c]]) + true.mean(axis=0) + shift
        assert ((moved_xy - true) ** 2).sum() > best


def test_errors(moved):
    true, est, _, _ = moved
    assert metrics.errors(est, true).max() < 1e-9
    np.testing.assert_allclose(metrics.errors(true + [3, 4], true, align=False), 5)


def test_summary():
    s = metrics.summary([0.0, 1.0, 2.0, 10.0])
    assert s["rmse"] == pytest.approx(np.sqrt(105 / 4))
    assert (s["median"], s["max"], s["above_5m"]) == (1.5, 10.0, 0.25)
    assert s["p95"] == pytest.approx(8.8)


def test_blackouts():
    t = np.r_[np.arange(0, 10, 0.2), np.arange(30, 40, 0.2), np.arange(45, 50, 0.2)]
    assert metrics.blackouts(t) == [pytest.approx((9.8, 30.0))]
    assert len(metrics.blackouts(t, min_gap=5.0)) == 2
    assert metrics.blackouts([]) == []
