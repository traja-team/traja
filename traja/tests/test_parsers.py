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


def test_read_file_date_parser(tmp_path):
    path = tmp_path / "trj.csv"
    path.write_text("x,y,time\n1.0,2.0,01/02/2020\n2.0,3.0,02/02/2020\n")
    trj = traja.read_file(
        str(path), date_parser=lambda x: pd.to_datetime(x, format="%d/%m/%Y")
    )
    assert list(trj.time) == list(pd.to_datetime(["2020-02-01", "2020-02-02"]))
