import matplotlib.pyplot as plt
import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

import traja

ZONES = {"left": traja.rectangle(0, 0, 1, 1), "right": [(2, 0), (3, 0), (3, 1), (2, 1)]}


def walk(**columns):
    """Return a path that starts left, goes right, and returns."""
    x = [0.5, 0.7, 1.5, 2.5, 2.6, 1.5, 0.5, 0.5]
    return traja.TrajaDataFrame({"x": x, "y": 0.5, **columns})


def test_in_zone():
    trj = walk()
    assert traja.in_zone(trj, ZONES["left"]).tolist() == [True] * 2 + [False] * 4 + [True] * 2
    trj.loc[0, "x"] = np.nan
    assert not traja.in_zone(trj, ZONES["left"])[0]
    ring = traja.circle(0, 0, 2).difference(traja.circle(0, 0, 1))
    points = traja.TrajaDataFrame({"x": [0, 1.5, 2.5, 2.0], "y": [0.0] * 4})
    assert traja.in_zone(points, ring).tolist() == [False, True, False, True]


@pytest.mark.parametrize("kind", ["float", "datetime", "timezone", "index"])
def test_zone_metrics(kind):
    seconds = np.array([0, 1, 2, 4, 5, 7, 8, 10])
    times = pd.Timestamp("2020-01-01", tz="UTC" if kind == "timezone" else None)
    times = times + pd.to_timedelta(seconds, unit="s")
    if kind == "index":
        trj = walk().set_index(times)
    else:
        trj = walk(time=seconds if kind == "float" else times)
    result = traja.zone_metrics(trj, ZONES)
    assert result.index.tolist() == ["left", "right"]
    npt.assert_allclose(result["time"], [4, 3])
    npt.assert_allclose(result["fraction"], [0.4, 0.3])
    assert result["entries"].tolist() == [1, 1]
    npt.assert_allclose(result["latency"], [0, 4])
    npt.assert_allclose(result["distance"], [0.2, 0.1])


def test_zone_metrics_missing_points():
    # A gap within a visit is not a new entry, and its time does not count
    x = [1.5, 0.5, np.nan, 0.5, 1.5]
    trj = traja.TrajaDataFrame({"x": x, "y": 0.5, "time": np.arange(5)})
    row = traja.zone_metrics(trj, {"left": ZONES["left"]}).loc["left"]
    npt.assert_allclose(row, [2, 2 / 3, 1, 1, 0])


def test_zone_metrics_never_visited_and_empty():
    away = traja.rectangle(10, 10, 11, 11)
    row = traja.zone_metrics(walk(), {"away": away}).loc["away"]
    npt.assert_allclose(row, [0, 0, 0, np.nan, 0])
    row = traja.zone_metrics(walk().iloc[:0], ZONES).loc["left"]
    npt.assert_allclose(row, [0, np.nan, 0, np.nan, 0])


def test_zone_metrics_by_id():
    both = pd.concat([walk(animal="b"), walk(animal="a").iloc[:3]])
    result = traja.zone_metrics(both, ZONES, id_col="animal")
    assert result.index.names == ["animal", "zone"]
    npt.assert_allclose(result.loc["b"], traja.zone_metrics(walk(), ZONES))
    npt.assert_allclose(result.loc["a"], traja.zone_metrics(walk().iloc[:3], ZONES))
    with pytest.raises(ValueError, match="No column"):
        traja.zone_metrics(both, ZONES, id_col="missing")


def test_invalid_zones():
    with pytest.raises(ValueError, match="crosses itself"):
        traja.in_zone(walk(), [(0, 0), (1, 1), (1, 0), (0, 1)])
    with pytest.raises(ValueError, match="polygon"):
        traja.in_zone(walk(), traja.to_shapely(walk()))
    with pytest.raises(ValueError):
        traja.rectangle(1, 0, 0, 1)
    with pytest.raises(ValueError):
        traja.circle(0, 0, 0)


def test_plot_zones():
    fig, ax = plt.subplots()
    ring = traja.circle(0, 0, 2).difference(traja.circle(0, 0, 1))
    assert traja.plot_zones({**ZONES, "ring": ring}, colors={"left": "red"}) is ax
    assert [t.get_text() for t in ax.texts] == ["left", "right", "ring"]
    assert len(ax.patches) == 6
    assert ax.get_xlim()[1] >= 3
    plt.close(fig)
