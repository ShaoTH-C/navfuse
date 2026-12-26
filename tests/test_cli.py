import numpy as np
import pytest

import navfuse as nf
from navfuse.cli import main

pytest.importorskip("navfuse._core")


def write(path, header, *columns):
    np.savetxt(path, np.column_stack(columns), fmt="%.17g", delimiter=",", header=header, comments="")


@pytest.fixture
def folder(tmp_path):
    log = nf.sim.drive(0, 60)[0]
    a = log.arrays()
    write(tmp_path / "odometry.csv", "t,dx,dy,dyaw", a.t_o, a.u)
    write(tmp_path / "gnss.csv", "t,east,north,sigma", a.t_g, a.z_g, a.s_g)
    return tmp_path


def test_track_file(folder, capsys):
    out = folder / "track.csv"
    assert main(["smooth", str(folder), "-o", str(out)]) == 0
    assert "60 poses" in capsys.readouterr().out
    assert out.read_text().splitlines()[0] == "t,x,y,yaw,sigma_x,sigma_y"
    got = np.loadtxt(out, delimiter=",", skiprows=1)
    want = nf.smooth(nf.sim.drive(0, 60)[0])
    np.testing.assert_allclose(got[:, :4], np.c_[want.t, want.x, want.y, want.yaw], atol=6e-5)
    np.testing.assert_allclose(got[:, 4:] ** 2, np.c_[want.cov[:, 0, 0], want.cov[:, 1, 1]], rtol=1e-3)


def test_columns_go_by_name(folder):
    a = nf.sim.drive(0, 60)[0].arrays()
    write(folder / "gnss.csv", "north, t, satellites, east", a.z_g[:, 1], a.t_g, 0 * a.t_g, a.z_g[:, 0])
    b = nf.io.read_log(folder).arrays()
    np.testing.assert_array_equal(b.z_g, a.z_g)
    np.testing.assert_array_equal(b.s_g, 0)
    np.testing.assert_array_equal(b.u, a.u)


def test_poses_and_lever(folder):
    row = [30.0], [1.0], [2.0], [0.5], [0.2], [0.01]
    write(folder / "poses.csv", "t,x,y,yaw,sigma_xy,sigma_yaw", *row)
    log = nf.io.read_log(folder, lever=(0.4, 0.1))
    assert log.lever == (0.4, 0.1)
    np.testing.assert_array_equal(np.r_[log.arrays().z_p[0], log.arrays().s_p[0]], [1, 2, 0.5, 0.2, 0.01])
    (folder / "gnss.csv").unlink()
    assert len(nf.io.read_log(folder).arrays().t_g) == 0


@pytest.mark.parametrize(
    "name, text, message",
    [
        ("gnss.csv", None, "neither gnss.csv nor poses.csv"),
        ("odometry.csv", None, "odometry.csv"),
        ("odometry.csv", "0,1,0,0\n1,1,0,0\n", "odometry.csv: no column t"),
        ("gnss.csv", "t,east\n0,1\n", "gnss.csv: no column north"),
        ("gnss.csv", "t,east,north\n0,1,x\n", "gnss.csv: could not convert"),
        ("gnss.csv", "t,east,north,sigma\n0,1,2\n", "gnss.csv: 4 names in the first line, 3 columns below"),
        ("odometry.csv", "t,dx,dy,dyaw\n0,1,0,0\n0,1,0,0\n", "odometry: time does not increase at index 1"),
        ("odometry.csv", "t,dx,dy,dyaw\n0,1,0,0\n1,1,0,0\n", "2 odometry samples"),
    ],
)
def test_bad_files_end_with_a_message(folder, capsys, name, text, message):
    (folder / name).unlink()
    if text:
        (folder / name).write_text(text)
    assert main(["smooth", str(folder), "-o", str(folder / "out.csv")]) == 1
    assert message in capsys.readouterr().err
    assert not (folder / "out.csv").exists()
