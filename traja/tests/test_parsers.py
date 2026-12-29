import os

import numpy as np
import pandas as pd
import pytest

import traja

df = traja.generate(n=20)


def test_from_df():
    df = pd.DataFrame({"x": [1, 2, 3], "y": [2, 3, 4]})
    trj = traja.parsers.from_df(df)
    np.testing.assert_allclose(df, trj)
    assert isinstance(trj, traja.TrajaDataFrame)


def test_read_file():
    datapath = os.path.join(traja.__path__[0], "tests", "data", "3527.csv")
    trj = traja.parsers.read_file(datapath)
    assert isinstance(trj, traja.TrajaDataFrame)
    assert "Frame" in trj
    assert "time" in trj  # Time column is renamed to lowercase 'time'
    assert "TrackId" in trj
    assert "x" in trj
    assert "y" in trj
    assert "ValueChanged" in trj


@pytest.mark.parametrize("sep", [":", "."])
@pytest.mark.parametrize("parse_dates", [True, ["Time"]])
def test_read_file_parse_dates(tmp_path, sep, parse_dates):
    path = tmp_path / "trj.csv"
    path.write_text(
        f"x,y,Time\n1.0,2.0,2020-01-01 00:00:00{sep}500000\n"
        f"2.0,3.0,2020-01-01 00:00:01{sep}500000\n"
    )
    trj = traja.read_file(str(path), parse_dates=parse_dates)
    expected = pd.to_datetime(["2020-01-01 00:00:00.5", "2020-01-01 00:00:01.5"])
    assert list(trj.time) == list(expected)


@pytest.mark.parametrize(
    "columns", [["x", "y"], ["x", "y", "time"], ["x", "y", "z", "time"]]
)
def test_read_file_npy(tmp_path, columns):
    data = np.arange(3.0 * len(columns)).reshape(3, -1)
    path = tmp_path / "trj.npy"
    np.save(path, data)
    trj = traja.read_file(str(path))
    assert isinstance(trj, traja.TrajaDataFrame)
    assert list(trj.columns) == columns
    np.testing.assert_allclose(trj.values, data)


def test_read_file_hdf5(tmp_path):
    pytest.importorskip("tables")
    path = tmp_path / "trj.h5"
    data = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0], "Time": [0.0, 0.5]})
    data.to_hdf(path, key="trj")
    trj = traja.read_file(str(path), xcol="a", ycol="b")
    assert isinstance(trj, traja.TrajaDataFrame)
    assert list(trj.columns) == ["x", "y", "time"]
    np.testing.assert_allclose(trj.values, data.values)


@pytest.mark.parametrize("suffix", ["csv", "npy"])
def test_read_file_missing_column(tmp_path, suffix):
    path = tmp_path / f"trj.{suffix}"
    if suffix == "csv":
        path.write_text("x,y\n1.0,2.0\n")
    else:
        np.save(path, np.zeros((2, 2)))
    with pytest.raises(ValueError, match="not found as headers"):
        traja.read_file(str(path), xcol="a", ycol="b")


def test_read_file_date_parser(tmp_path):
    path = tmp_path / "trj.csv"
    path.write_text("x,y,time\n1.0,2.0,01/02/2020\n2.0,3.0,02/02/2020\n")
    trj = traja.read_file(
        str(path), date_parser=lambda x: pd.to_datetime(x, format="%d/%m/%Y")
    )
    assert list(trj.time) == list(pd.to_datetime(["2020-02-01", "2020-02-02"]))
