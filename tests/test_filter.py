"""The binding of the online filter."""

import numpy as np
import pytest

import navfuse as nf

core = pytest.importorskip("navfuse._core")
pytestmark = pytest.mark.skipif(not hasattr(core, "filter"), reason="this core has no filter")


def drive(seed, **extra):
    """Fix errors as the filter models them, part white and part drifting, without a sigma from the receiver."""
    log, truth = nf.sim.drive(seed, 600, gnss_sigma=1.5, gnss_corr_sigma=4.0, **extra)
    a = log.arrays()
    return a._replace(s_g=np.zeros(len(a.t_g))), truth


def test_one_row_per_odometry_sample():
    a, truth = drive(1)
    out = core.filter(*a, {})
    n = len(a.t_o)
    np.testing.assert_array_equal(out["t"], a.t_o)
    assert out["x"].shape == (n, 3) and out["cov"].size == 9 * n
    assert all(len(out[k]) == n for k in ("scale", "bias", "mode", "score"))
    assert out["events"].shape == (0, 3) and not out["mode"].any()
    track, fixes = (nf.metrics.errors(xy, truth.xy, align=False) for xy in (out["x"][:, :2], a.z_g))
    assert np.sqrt((track**2).mean()) < 0.8 * np.sqrt((fixes**2).mean())


def test_fork_after_a_blackout():
    a, _ = drive(1, blackouts=[(200, 320)])
    out = core.filter(*a, dict(recover=True, lever=(0.0, 0.0)))
    assert out["events"][:, 1].tolist() == [1, 2]
    fork, trust = out["events"][:, 0]
    assert fork == 320 < trust < 360
    np.testing.assert_array_equal(out["mode"] > 0, (out["t"] >= fork) & (out["t"] < trust))

    plain = core.filter(*a, dict(recover=False))
    assert plain["events"].shape == (0, 3) and not plain["mode"].any()


def test_filter_of_a_log():
    log, truth = nf.sim.drive(1, 600, blackouts=[(200, 320)])
    log.lever = 0.4, 0.0
    track, out = nf.filter(log, gate=20.0), core.filter(*log.arrays(), dict(lever=(0.4, 0.0), gate=20.0))
    np.testing.assert_array_equal(np.c_[track.x, track.y], out["x"][:, :2])
    np.testing.assert_allclose(np.exp(1j * track.yaw), np.exp(1j * out["x"][:, 2]), atol=1e-12)
    assert np.abs(track.yaw).max() <= np.pi and track.cov.shape == (len(track.t), 3, 3)
    for name in ("t", "scale", "mode", "score", "events"):
        np.testing.assert_array_equal(getattr(track, name), out[name])
    np.testing.assert_array_equal(track.yaw_bias, out["bias"])
    np.testing.assert_array_equal(track.at(track.t[[7, 900]])[:, 0], track.x[[7, 900]])
    assert not nf.filter(log, recover=False).mode.any()


def test_noise_scale_when_the_core_has_it():
    log, _ = nf.sim.drive(2, 60)
    out = core.filter(*log.arrays(), {})
    noise = out.pop("noise_scale", None)
    assert nf.FilterTrack.from_core(out).noise_scale is None
    if noise is not None:
        np.testing.assert_array_equal(nf.filter(log).noise_scale, noise)
        assert noise.min() >= 1


def test_unknown_setting():
    with pytest.raises(ValueError):
        core.filter(*drive(0)[0], dict(no_such_setting=1))
