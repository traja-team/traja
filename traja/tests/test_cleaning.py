import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

import traja


def line(x, **columns):
    x = np.array(x, dtype=float)
    return traja.TrajaDataFrame({"x": x, "y": 2 * x, **columns})


def test_fill_gaps():
    trj = line([np.nan, 0, np.nan, 2, np.nan, np.nan, 5, np.nan])
    filled = traja.fill_gaps(trj)
    npt.assert_allclose(filled["x"], [np.nan, 0, 1, 2, 3, 4, 5, np.nan])
    npt.assert_allclose(filled["y"], 2 * filled["x"])
    assert trj["x"].isna().sum() == 5
    # Longer gaps stay empty as a whole
    short = traja.fill_gaps(trj, max_gap=1)
    npt.assert_allclose(short["x"], [np.nan, 0, 1, 2, np.nan, np.nan, 5, np.nan])
    npt.assert_allclose(traja.fill_gaps(trj, max_gap=2)["x"], filled["x"])
    with pytest.raises(ValueError, match="max_gap"):
        traja.fill_gaps(trj, max_gap=0)


@pytest.mark.parametrize("kind", ["float", "datetime", "index"])
def test_fill_gaps_uses_time(kind):
    seconds = np.array([0, 1, 4])
    times = pd.Timestamp("2020-01-01") + pd.to_timedelta(seconds, unit="s")
    trj = line([0, np.nan, 4])
    if kind == "index":
        trj = trj.set_index(times)
    else:
        trj["time"] = seconds if kind == "float" else times
    npt.assert_allclose(traja.fill_gaps(trj)["x"], [0, 1, 4])


def test_fill_gaps_partly_missing_and_3d():
    trj = line([0, 9, 2], z=[0.0, 5, 10])
    trj.loc[1, "y"] = np.nan
    filled = traja.fill_gaps(trj)
    npt.assert_allclose(filled[["x", "y", "z"]], [[0, 0, 0], [1, 2, 5], [2, 4, 10]])


@pytest.mark.parametrize("x", [[], [np.nan, np.nan], [np.nan, 1, np.nan]])
def test_fill_gaps_nothing_to_fill(x):
    npt.assert_allclose(traja.fill_gaps(line(x))["x"], x)


def test_fill_gaps_unsorted_times():
    with pytest.raises(ValueError, match="sorted"):
        traja.fill_gaps(line([0, np.nan, 2], time=[0, 2, 1]))


def test_fill_in_traj_and_smoothing():
    trj = line([0, np.nan, 2])
    npt.assert_allclose(traja.fill_in_traj(trj)["x"], [0, 1, 2])
    trj = traja.generate(n=50, seed=0)
    assert not traja.smooth_sg(trj, w=5).equals(trj)


def test_remove_jumps():
    trj = traja.TrajaDataFrame({"x": [0.0, 1, 90, 91, 4, 5], "y": 0.0})
    cleaned = traja.remove_jumps(trj, max_speed=1)
    npt.assert_allclose(cleaned["x"], [0, 1, np.nan, np.nan, 4, 5])
    assert cleaned["y"].isna().tolist() == [False, False, True, True, False, False]
    assert trj["x"].notna().all()
    npt.assert_allclose(traja.fill_gaps(cleaned)["x"], np.arange(6))
    # The same path in half the time is too fast
    trj["time"] = np.arange(6) / 2
    assert traja.remove_jumps(trj, max_speed=1)["x"].notna().sum() == 1
    assert traja.remove_jumps(trj, max_speed=2)["x"].notna().sum() == 4
    with pytest.raises(ValueError, match="max_speed"):
        traja.remove_jumps(trj, max_speed=0)


def test_find_stops():
    x = [0, 5, 5.1, np.nan, 5, 10, 15, 20, 20, 20]
    seconds = np.arange(10) * 2
    times = pd.Timestamp("2020-01-01") + pd.to_timedelta(seconds, unit="s")
    trj = traja.TrajaDataFrame({"x": x, "y": 0.0}).set_index(times)
    stops = traja.find_stops(trj, radius=0.5, min_duration=4)
    assert stops["start"].tolist() == [times[1], times[7]]
    assert stops["stop"].tolist() == [times[4], times[9]]
    npt.assert_allclose(stops["duration"], [6, 4])
    assert stops["n_points"].tolist() == [3, 3]
    npt.assert_allclose(stops["x"], [15.1 / 3, 20])
    assert len(traja.find_stops(trj, radius=0.5, min_duration=5)) == 1
    none = traja.find_stops(trj, radius=0.5, min_duration=100)
    assert none.empty and "duration" in none
    with pytest.raises(ValueError):
        traja.find_stops(trj, radius=-1, min_duration=1)


def test_find_stops_long():
    # Longer than the first chunks that are compared
    x = np.r_[np.zeros(1000), np.arange(1, 50) * 10]
    stops = traja.find_stops(traja.TrajaDataFrame({"x": x, "y": 0.0}), 1, 10)
    assert stops[["start", "stop"]].to_numpy().tolist() == [[0, 999]]
