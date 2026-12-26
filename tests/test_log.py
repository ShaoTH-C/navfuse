import numpy as np
import pytest

import navfuse as nf


def straight(n=11):
    log = nf.Log()
    log.add_odometry(np.arange(n) / 5, dx=0.2, dy=0.0, dyaw=0.0)
    return log


def test_arrays_have_the_layout_of_the_core():
    log = straight()
    log.add_gnss([0.0, 1.0], [5.0, 6.0], [7.0, 8.0])
    log.add_pose([0.5], [1.0], [2.0], [3.0], 0.1, 0.01)
    a = log.arrays()
    assert [x.shape for x in a] == [(11,), (11, 3), (2,), (2, 2), (2,), (1,), (1, 3), (1, 2)]
    assert all(x.dtype == np.float64 and x.flags.c_contiguous for x in a)
    np.testing.assert_array_equal(a.u[0], 0)
    np.testing.assert_array_equal(a.z_g, [[5, 7], [6, 8]])
    np.testing.assert_array_equal(a.s_g, 0)
    np.testing.assert_array_equal(a.z_p, [[1, 2, 3]])
    np.testing.assert_array_equal(a.s_p, [[0.1, 0.01]])


def test_empty_streams_keep_their_width():
    a = straight().arrays()
    assert a.z_g.shape == (0, 2) and a.z_p.shape == (0, 3) and a.s_p.shape == (0, 2)


def test_two_receivers_are_merged_by_time():
    log = straight()
    log.add_gnss([0.0, 1.0], [1.0, 1.0], [0.0, 0.0], sigma=2.0)
    log.add_gnss([0.5, 1.0], [2.0, 2.0], [0.0, 0.0], sigma=[0.1, 0.2])
    a = log.arrays()
    np.testing.assert_array_equal(a.t_g, [0, 0.5, 1, 1])
    np.testing.assert_array_equal(a.z_g[:, 0], [1, 2, 1, 2])
    np.testing.assert_array_equal(a.s_g, [2, 0.1, 2, 0.2])


def test_wheel_gyro_follows_an_arc():
    t = np.linspace(0, 20, 201)
    log = nf.Log()
    log.add_wheel_gyro(t, np.full(201, 1.0), np.zeros(201), np.full(201, 0.3))
    x = y = th = 0.0
    for dx, dy, dth in log.arrays().u[1:]:
        x, y, th = x + np.cos(th) * dx - np.sin(th) * dy, y + np.sin(th) * dx + np.cos(th) * dy, th + dth
    assert th == pytest.approx(6.0)
    assert (x, y) == pytest.approx((np.sin(6) / 0.3, (1 - np.cos(6)) / 0.3), abs=1e-3)


def test_wheel_gyro_uses_the_mean_of_both_ends():
    log = nf.Log()
    log.add_wheel_gyro([0.0, 2.0], [0.0, 1.0], [2.0, 4.0], [0.0, 0.0])
    np.testing.assert_allclose(log.arrays().u[1], [1.0, 6.0, 0.0])


def test_input_is_copied():
    t, dx = np.arange(5.0), np.ones(5)
    log = nf.Log()
    log.add_odometry(t, dx, 0.0, 0.0)
    t[:], dx[:] = -1, -1
    np.testing.assert_array_equal(log.arrays().t_o, np.arange(5))
    np.testing.assert_array_equal(log.arrays().u[1:, 0], 1)


def test_first_increment_may_be_nan():
    log = nf.Log()
    log.add_odometry([0.0, 1.0], [np.nan, 1.0], [np.nan, 0.0], [np.nan, 0.0])
    np.testing.assert_array_equal(log.arrays().u, [[0, 0, 0], [1, 0, 0]])


@pytest.mark.parametrize(
    "method, args, message",
    [
        ("add_odometry", ([0, 1, 1], 0, 0, 0), "odometry: time does not increase at index 2"),
        ("add_odometry", ([0, 1, 2], [0, 0, np.nan], 0, 0), "odometry: not finite at index 2"),
        ("add_odometry", ([0, 1], [0, 0, 0], 0, 0), "odometry: dx has shape"),
        ("add_wheel_gyro", ([0, 1], [np.inf, 0], 0, 0), "wheel_gyro: not finite at index 0"),
        ("add_gnss", ([1, 0.5], 0, 0), "gnss: time does not increase at index 1"),
        ("add_gnss", ([1, np.nan], 0, 0), "gnss: not finite at index 1"),
        ("add_pose", ([0, 1], 0, 0, 0, [0.1, 0], 0.1), "pose: sigma must be positive at index 1"),
    ],
)
def test_bad_input_names_stream_and_index(method, args, message):
    with pytest.raises(ValueError, match=message):
        getattr(nf.Log(), method)(*args)


def test_one_odometry_stream():
    with pytest.raises(ValueError, match="already"):
        straight().add_odometry([0.0, 1.0], 0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="no odometry"):
        nf.Log().arrays()


def test_track():
    th = np.array([0.0, 4.0, np.pi, -np.pi])
    out = dict(t=np.arange(4.0), x=np.c_[[0, 1, 2, 3], [0, 0, 2, 2], th], cov=np.arange(36.0).reshape(4, 9))
    rest = dict(scale=1.01, bias=1e-4, gnss_weight=np.ones(3), gnss_error=np.ones((4, 2)), iters=7)
    track = nf.Track.from_core(out | rest)
    np.testing.assert_allclose(track.yaw, [0, 4 - 2 * np.pi, np.pi, np.pi])
    assert track.cov.shape == (4, 3, 3) and track.cov[1, 0, 1] == 10
    np.testing.assert_allclose(track.at([0.5, 1.5, 9.0]), [[0.5, 0], [1.5, 1], [3, 2]])
