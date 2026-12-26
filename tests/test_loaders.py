import numpy as np
import pytest

from navfuse.datasets import i2nav, nclt


@pytest.fixture
def session(tmp_path):
    lat, lon = nclt.LAT0, nclt.LON0
    gps = [
        [1000000, 3, 0, lat, lon, 270.0, 10.0, 0.1],
        [1200000, 2, 0, lat + 1e-5, lon, "nan", 10.0, 0.1],
        [1400000, 3, 0, lat + 1e-5, lon, 270.0, 10.0, 0.1],
        [1600000, 3, 0, lat, lon + 1e-5, 270.0, 10.0, 0.1],
    ]
    odo = [[1000000 + 200000 * i, 0.3, 0.01, 0.0, 0.0, 0.0, 0.02] for i in range(6)]
    gt = [
        [1500000, 20.0, 5.0, 0.0, 0.0, 0.0, 0.1],
        [1300000, 10.0, 3.0, 0.0, 0.0, 0.0, 0.1],
        [1700000, "nan", 5.0, 0.0, 0.0, 0.0, 0.1],
        [9900000, 10.0, 3.0, 0.0, 0.0, 0.0, 0.1],
    ]
    for name, rows in [("gps", gps), ("odometry_mu", odo), ("gt_sparse", gt)]:
        (tmp_path / f"{name}.csv").write_text("".join(", ".join(map(str, r)) + "\n" for r in rows))
    return tmp_path


def test_nclt_frames(session):
    log, gt = nclt.load(session)
    a = log.arrays()
    np.testing.assert_allclose(a.t_g, [1.0, 1.4, 1.6])
    np.testing.assert_allclose(a.z_g, [[0, 0], [0, 63.7], [47.2, 0]], atol=0.1)
    np.testing.assert_allclose(a.t_o, 1 + 0.2 * np.arange(6))
    np.testing.assert_allclose(a.u[1:], np.tile([0.3, -0.01, -0.02], (5, 1)))
    np.testing.assert_allclose(gt.t, [1.3, 1.5])
    np.testing.assert_allclose(gt.xy, [[3, 10], [5, 20]])


def test_nclt_cache_gives_the_same(session):
    first, gt = nclt.load(session)
    (session / "gps.csv").unlink()
    again, gt2 = nclt.load(session)
    assert all(np.array_equal(x, y) for x, y in zip(first.arrays(), again.arrays()))
    np.testing.assert_array_equal(gt.xy, gt2.xy)


def test_nclt_real_session(nclt_session):
    log, gt = nclt.load(nclt_session)
    a = log.arrays()
    assert len(a.t_o) == 16545 and len(a.t_g) == 12399
    fixes = np.c_[np.interp(gt.t, a.t_g, a.z_g[:, 0]), np.interp(gt.t, a.t_g, a.z_g[:, 1])]
    assert np.median(np.linalg.norm(fixes - gt.xy, axis=1)) < 8


def circle(tmp_path, sep, seconds=30, speed=1.2, rate=0.1):
    """Counter-clockwise circle in the published layout, all four wheels at the same speed."""
    t0 = 200000.0
    ti = t0 + np.arange(1, seconds * 200 + 1) / 200
    imu = np.zeros((len(ti), 7))
    imu[:, 0], imu[:, 3], imu[:, 6] = ti, -rate / 200, -9.8 / 200
    to = t0 + np.arange(seconds * 50) / 50
    odo = np.c_[to, np.full((len(to), 4), speed), np.zeros((len(to), 4))]
    tg = t0 + np.arange(seconds)
    yaw = rate * (tg - t0)
    east, north = speed / rate * np.sin(yaw), speed / rate * (1 - np.cos(yaw))
    lat0, lon0 = 30.5, 114.3
    lat, lon = lat0 + np.degrees(north / 6352000), lon0 + np.degrees(east / (6383700 * np.cos(np.radians(lat0))))
    fix = np.c_[tg, lat, lon, np.full(len(tg), 25.0), np.tile([1.5, 2.5, 4.0], (len(tg), 1))]
    nav = np.c_[tg, north, east, np.zeros((len(tg), 6)), 90 - np.degrees(yaw)]
    files = dict(ADIS16465_IMU=imu, MID360_IMU=imu, RANGER_ODO=odo, F9P_GNSS=fix, OEM7_GNSS=fix, groundtruth=nav)
    for name, rows in files.items():
        end = dict(F9P_GNSS="pos", OEM7_GNSS="pos", groundtruth="nav").get(name, "txt")
        np.savetxt(tmp_path / f"building00_{name}.{end}", rows, fmt="%.10f", delimiter=sep)
    return east, north


@pytest.mark.parametrize("sep", [" ", ", "])
def test_i2nav_circle(tmp_path, sep):
    east, north = circle(tmp_path, sep)
    log, gt = i2nav.load(tmp_path, "building00", lever=(0.2, -0.1))
    a = log.arrays()
    assert log.lever == (0.2, -0.1)
    np.testing.assert_allclose(a.z_g, np.c_[east, north], atol=0.05)
    np.testing.assert_allclose(a.s_g, 2.0)
    np.testing.assert_allclose(np.median(a.u[1:, 2]), 0.1 / 50, atol=1e-6)
    np.testing.assert_allclose(gt.xy, np.c_[east, north][1 : len(gt.t) + 1], atol=1e-6)
    th = np.cumsum(a.u[:, 2])
    before = np.r_[0, th[:-1]]
    x = np.cumsum(np.cos(before) * a.u[:, 0] - np.sin(before) * a.u[:, 1])
    y = np.cumsum(np.sin(before) * a.u[:, 0] + np.cos(before) * a.u[:, 1])
    e = np.c_[np.interp(gt.t, a.t_o, x), np.interp(gt.t, a.t_o, y)] - gt.xy
    assert np.abs(e).max() < 0.05


def test_i2nav_wheel_angles(tmp_path):
    circle(tmp_path, " ")
    t = 200001 + np.arange(100) / 50
    np.savetxt(tmp_path / "building00_RANGER_ODO.txt", np.c_[t, np.tile([1, 1, 2, 2, 0.5, 0.5, 0.5, 0.5], (100, 1))])
    left = i2nav.load(tmp_path, "building00")[0].arrays().u[1:]
    right = i2nav.load(tmp_path, "building00", steer_sign=-1.0)[0].arrays().u[1:]
    # half of the 0.002 rad turned per step on top of the steering angle
    want = 1.5 / 50 * np.array([np.cos(0.501), np.sin(0.501)])
    np.testing.assert_allclose(left[:, :2], np.tile(want, (99, 1)), atol=1e-6)
    np.testing.assert_allclose(right[:, 1], -1.5 / 50 * np.sin(0.499), atol=1e-6)


def test_i2nav_receiver_and_imu_choice(tmp_path):
    circle(tmp_path, " ")
    fix = np.loadtxt(tmp_path / "building00_F9P_GNSS.pos")
    fix[:, 4:6] = 0.02
    np.savetxt(tmp_path / "building00_OEM7_GNSS.pos", fix, fmt="%.10f")
    log, _ = i2nav.load(tmp_path, "building00", gnss="oem7", imu="mid360")
    np.testing.assert_allclose(log.arrays().s_g, 0.02)
