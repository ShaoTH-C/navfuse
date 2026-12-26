"""The benchmark scripts on two short simulated drives that stand in for NCLT sessions."""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

import navfuse as nf
import reference_smoother as ref

pytest.importorskip("navfuse._core")
sys.path.insert(0, str(Path(__file__).parents[1] / "bench"))

import common  # noqa: E402
import compare_cores  # noqa: E402
import nclt  # noqa: E402
import tune_baseline  # noqa: E402
from baselines import fetch_rl, rl  # noqa: E402

needs_compiler = pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not here")
fetched = shutil.which("g++") is not None and (rl.HERE / "build/eigen").exists()
needs_original = pytest.mark.skipif(not fetched, reason="g++ or robot_localization's sources not here")
both_cores = pytest.mark.parametrize(
    "core", [pytest.param("original", marks=needs_original), pytest.param("planar", marks=needs_compiler)]
)
WIDE = rl.PUBLISHED | dict(Q=[1e-3, 1e-3, 1e-7, *rl.PUBLISHED["Q"][3:]], Rg=400.0)
FILTER = {"filter", "filter_plain"}


def drive(seed, **extra):
    log, truth = nf.sim.drive(seed, 300, gnss_corr_sigma=2.0, **extra)
    return log, nf.track.Truth(*(c[7::15] for c in truth))


@pytest.fixture(scope="module")
def fake():
    dark = dict(blackouts=[(100, 140)], wrong_clusters=[(140, 160, 30.0, 0.0, 2.0)])
    return [("2012-01-08", *drive(1, **dark)), ("2012-02-04", *drive(2))]


@pytest.fixture(scope="module")
def tuned(fake):
    return json.loads(json.dumps(tune_baseline.tune(fake[1:], list(rl.grid())[::12])))


@pytest.fixture
def with_filter(monkeypatch):
    """Dead reckoning in the layout of the online filter."""

    def stand_in(t_o, u, t_g, z_g, s_g, t_p, z_p, s_p, cfg):
        assert set(cfg) == {"lever", "recover"}
        events = np.array([[t_o[700], 1, -3.25], [t_o[800], 2, 8.5]]) if cfg["recover"] else np.empty((0, 3))
        score = np.where((t_o >= t_o[700]) & (t_o < t_o[800]), -3.25, 0.0)
        return dict(t=t_o, x=ref.dead_reckon(u, ref.start_pose(t_o, u, t_g, z_g)), events=events, score=score)

    monkeypatch.setattr(common._core, "filter", stand_in, raising=False)


def test_sessions_follow_the_data_folder(tmp_path, monkeypatch):
    folder = tmp_path / "nclt" / "2012-02-04"
    folder.mkdir(parents=True)
    odo = np.c_[np.arange(5.0), np.ones(5), np.zeros((5, 2))]
    np.savez(folder / "cache_v1.npz", odo=odo, fix=np.ones((2, 3)), gt=np.array([[1.5, 3.0, 4.0]]))
    monkeypatch.setenv("NAVFUSE_DATA", str(tmp_path))
    [(name, log, truth)] = common.sessions(["2012-02-04"])
    assert name == "2012-02-04" and len(log.arrays().t_o) == 5 and truth.xy.tolist() == [[3.0, 4.0]]
    assert len(common.SESSIONS) == 12 and set(common.DEVELOPMENT) < set(common.SESSIONS)


def test_evaluate_with_and_without_alignment():
    truth = nf.track.Truth(np.arange(1.0, 9.0), np.arange(8.0), np.arange(8.0) ** 2)
    t = np.arange(10.0)
    xy = np.c_[np.interp(t, truth.t, truth.east) + 6, np.interp(t, truth.t, truth.north)]
    out = common.evaluate(t, xy, truth)
    assert out["aligned"]["max"] < 1e-9
    assert out["unaligned"]["median"] == pytest.approx(6) and out["unaligned"]["above_5m"] == 1


def test_only_fixes_close_to_a_truth_sample_count():
    log = nf.Log()
    log.add_odometry(np.arange(101) / 5, 0.2, 0.0, 0.0)
    log.add_gnss([1.0, 1.25, 5.0, 9.0], [1.0, 2.0, 3.0, 4.0], 0.0)
    truth = nf.track.Truth(np.array([0.8, 1.2, 4.0, 5.29, 9.31]), np.array([1.0, 2.0, 0.0, 3.0, 0.0]), np.zeros(5))
    out = common.evaluate_fixes(log, truth)
    assert out["samples"] == 3 and out["unaligned"]["max"] == 0


def test_coverage_of_a_track_with_the_right_covariance():
    rng = np.random.default_rng(0)
    n = 4000
    c = np.array([[4.0, 1.5, 0.0], [1.5, 1.0, 0.0], [0.0, 0.0, 0.1]])
    x, y = rng.multivariate_normal([0, 0], c[:2, :2], n).T
    t = np.arange(float(n))
    truth = nf.track.Truth(t, np.zeros(n), np.zeros(n))
    for grow, low, high in ((1.0, 0.94, 0.96), (0.25, 0.45, 0.6)):
        track = nf.Track(t, x, y, 0 * t, np.tile(grow * c, (n, 1, 1)), 1.0, 0.0, np.ones(1), np.zeros((n, 2)), 1)
        assert low < common.coverage(track, truth) < high


def test_coverage_turns_the_covariance_with_the_track():
    """A straight drive with 3 m of error across and 0.1 m along, in a frame that is a quarter turn off."""
    rng = np.random.default_rng(1)
    n = 4000
    t = np.arange(float(n))
    truth = nf.track.Truth(t, t, np.zeros(n))
    cov = np.tile(np.diag([9.0, 0.01, 0.1]), (n, 1, 1))
    x, y = rng.normal(0, 3, n), t + rng.normal(0, 0.1, n)
    track = nf.Track(t, x, y, 0 * t, cov, 1.0, 0.0, np.ones(1), np.zeros((n, 2)), 1)
    assert 0.94 < common.coverage(track, truth) < 0.96


def test_baseline_events():
    log = nf.Log()
    t = np.r_[np.arange(5) / 5, 3 + np.arange(5) / 5]
    log.add_odometry(t, 0.1, 0.02, 0.01)
    log.add_gnss([0.0, 0.1, 0.4, 2.0, 3.9, 9.0], np.arange(6), 7.0)
    ev = rl.events(log)
    assert ev[:, 1].tolist() == [1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0]
    assert (np.diff(ev[:, 0]) >= 0).all()
    twist, fix = ev[ev[:, 1] == 0], ev[ev[:, 1] == 1]
    np.testing.assert_allclose(twist[:, 2:], np.tile([0.5, 0.1, 0.05], (8, 1)))
    np.testing.assert_allclose(fix[:, [0, 2, 3]], [[0.1, 1, 7], [0.4, 2, 7], [2.0, 3, 7]])


def test_grid():
    settings = list(rl.grid())
    assert len(settings) == 96 == len({json.dumps(s) for s in settings})
    assert rl.PUBLISHED in settings


@both_cores
def test_baseline_run(fake, core):
    _, log, truth = fake[0]
    out = rl.run(log, WIDE, core=core)
    assert out["filtered"].shape == out["smoothed"].shape == (len(out["t"]), 2)
    np.testing.assert_array_equal(out["filtered"][-1], out["smoothed"][-1])
    filtered, smoothed = (common.evaluate(out["t"], out[k], truth)["unaligned"]["rmse"] for k in tune_baseline.KINDS)
    assert smoothed < filtered < 12
    assert rl.run(log, WIDE | dict(gate_gps=1e9), core=core)["rejected"] == 0
    assert rl.run(log, rl.PUBLISHED, core=core)["rejected"] > 0
    again = rl.run(log, WIDE, start=rl.first_pose(log), core=core)
    np.testing.assert_array_equal(again["smoothed"], out["smoothed"])


@both_cores
def test_the_first_fix_sets_the_position(core):
    log = nf.Log()
    log.add_odometry(np.arange(40) / 5, 0.2, 0.0, 0.0)
    log.add_gnss(np.arange(39) / 5 + 0.1, 7.0 + 0.2 * np.arange(39), -3.0)
    out = rl.run(log, rl.PUBLISHED, start=[500.0, 500.0, 0.0], core=core)
    assert out["filtered"][0].tolist() == [7.0, -3.0] and out["rejected"] == 0
    np.testing.assert_allclose(out["smoothed"][-1], [14.6, -3.0], atol=0.2)


@needs_original
def test_both_cores_give_the_same_tracks(fake, tuned):
    for _, log, _ in fake:
        for settings in (rl.PUBLISHED, WIDE):
            ours, theirs = (rl.run(log, settings, core=core) for core in ("planar", "original"))
            assert ours["rejected"] == theirs["rejected"]
            for kind in tune_baseline.KINDS:
                np.testing.assert_allclose(ours[kind], theirs[kind], atol=1e-5)
    rows = {name: compare_cores.compare(log, truth, tuned) for name, log, truth in fake}
    assert max(c["max"] for row in rows.values() for c in row.values()) < 1e-5
    lines = [line for line in compare_cores.markdown(rows).splitlines() if line.startswith("|")]
    assert len(lines) == 5 * 4 and {line.count("|") for line in lines} == {6}


@needs_original
def test_a_fix_that_turns_the_heading_by_more_than_half_a_turn():
    t = np.r_[np.arange(0.1, 5, 0.2), np.arange(155.1, 165, 0.2)]
    log = nf.Log()
    log.add_odometry(np.arange(850) / 5, 0.02, 0.0, 0.0)
    log.add_gnss(t, 0.1 * t, np.where(t > 100, 60.0, 0.0))
    ours, theirs = (rl.run(log, rl.PUBLISHED, start=np.zeros(3), core=core) for core in ("planar", "original"))
    for kind in tune_baseline.KINDS:
        np.testing.assert_allclose(ours[kind], theirs[kind], atol=1e-6)


@needs_original
def test_the_table_names_its_core(fake, tuned):
    for core, words in (("original", "its own source files"), ("planar", "our planar rewrite")):
        rows = {name: nclt.measure(log, truth, tuned, core)[0] for name, log, truth in fake}
        text = nclt.markdown(nclt.summarize(rows, tuned, core))
        assert words in text and "| rl tuned + RTS |" in text


def test_original_core_without_its_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(rl, "HERE", tmp_path)
    with pytest.raises(FileNotFoundError, match="fetch_rl.py"):
        rl.library.__wrapped__("original")


def test_fetch_checks_what_it_loads(tmp_path):
    there, here = tmp_path / "there", tmp_path / "new/here"
    there.write_bytes(b"abc")
    checksum = fetch_rl.sha256(there)
    assert fetch_rl.fetch([there.as_uri()], here, checksum) == 3 and here.read_bytes() == b"abc"
    assert fetch_rl.fetch([], here, checksum) == 0
    with pytest.raises(SystemExit, match="wrong checksum"):
        fetch_rl.fetch([there.as_uri()], tmp_path / "bad", "0" * 64)
    assert not list(tmp_path.glob("bad*"))


@needs_compiler
def test_tuning_takes_the_lowest_geometric_mean(fake):
    grid = list(rl.grid())[::12]
    tuned = tune_baseline.tune(fake, grid, "planar")
    for kind in tune_baseline.KINDS:
        want = []
        for settings in grid:
            runs = [(rl.run(log, settings, core="planar"), truth) for _, log, truth in fake]
            a, b = (common.evaluate(r["t"], r[kind], truth)["aligned"]["median"] for r, truth in runs)
            want.append(np.sqrt(a * b))
        got = tuned[kind]
        assert got["settings"] == grid[np.argmin(want)]
        np.testing.assert_allclose([b["score"] for b in got["best"]], np.sort(want)[:5])
        assert set(got["sessions"]) == {"2012-01-08", "2012-02-04"}


@needs_compiler
def test_tuning_goes_on_where_it_stopped(fake, tmp_path, monkeypatch):
    grid, notes, fresh = list(rl.grid())[::24], tmp_path / "notes.jsonl", []
    whole = tune_baseline.tune(fake, grid, "planar")
    tune_baseline.tune(fake, grid[:3], "planar", notes)
    errors_of = tune_baseline.errors_of
    monkeypatch.setattr(tune_baseline, "errors_of", lambda *a: fresh.append(a) or errors_of(*a))
    assert tune_baseline.tune(fake, grid, "planar", notes) == whole
    assert len(fresh) == 1 and len(notes.read_text().splitlines()) == 4


@needs_original
def test_figure(fake, tuned):
    pytest.importorskip("matplotlib")
    from figure import figure

    _, log, truth = fake[0]
    fig = figure(log, truth, tuned)
    plan, error = fig.axes
    assert fig.get_size_inches()[0] == 8 and error.get_xlim() == (0, 5)
    assert [t.get_text() for t in plan.get_legend().get_texts()][-1] == "no fix for 10 s or more"
    assert len(error.get_legend().get_texts()) == 2


def table(fake, tuned):
    return nclt.summarize({name: nclt.measure(log, truth, tuned)[0] for name, log, truth in fake}, tuned)


@needs_original
def test_table(fake, tuned):
    result = json.loads(json.dumps(common.short(table(fake, tuned))))
    rows = result["sessions"]
    here = set(nclt.METHODS) - (set() if hasattr(common._core, "filter") else FILTER)
    assert set(rows["2012-01-08"]) == here == set(result["median"])
    assert result["development"] == ["2012-02-04"]
    for m in ("median", "rmse"):
        a, b = (1 - r["smoother"]["aligned"][m] / r["tuned_smoothed"]["aligned"][m] for r in rows.values())
        assert result["gain"]["all"][m] == pytest.approx((a + b) / 2, abs=1e-4)
        assert result["gain"]["outside_development"][m] == pytest.approx(a, abs=1e-4)
    assert 0 <= rows["2012-02-04"]["smoother"]["coverage"] <= 1
    assert rows["2012-02-04"]["smoother"]["unaligned"]["rmse"] < 4


@needs_original
def test_markdown(fake, tuned, with_filter):
    text = nclt.markdown(table(fake, tuned))
    lines = [line for line in text.splitlines() if line.startswith("|")]
    assert len(lines) == 3 * 5
    for i, columns in enumerate((9, 9, 10)):
        assert {line.count("|") - 1 for line in lines[5 * i : 5 * i + 5]} == {columns}
    assert lines[3].startswith("| 2012-02-04 * |") and lines[4].startswith("| median over sessions |")
    assert "the 1 sessions it was not tuned on" in text
