import json

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

import traja

SINGLE = """scorer,net,net,net,net,net,net
bodyparts,nose,nose,nose,tail,tail,tail
coords,x,y,likelihood,x,y,likelihood
0,1.0,2.0,0.9,3.0,4.0,0.9
1,2.0,3.0,0.9,4.0,5.0,0.1
2,3.0,4.0,0.2,5.0,6.0,0.1
"""

MULTI = """scorer,net,net,net,net,net,net,net,net,net
individuals,mouse1,mouse1,mouse1,mouse2,mouse2,mouse2,single,single,single
bodyparts,nose,nose,nose,nose,nose,nose,corner,corner,corner
coords,x,y,likelihood,x,y,likelihood,x,y,likelihood
0,1.0,2.0,0.9,5.0,6.0,0.8,0.0,0.0,1.0
1,2.0,3.0,0.9,,,,0.0,0.0,1.0
"""


@pytest.fixture
def single(tmp_path):
    path = tmp_path / "single.csv"
    path.write_text(SINGLE)
    return path


@pytest.fixture
def multi(tmp_path):
    path = tmp_path / "multi.csv"
    path.write_text(MULTI)
    return path


def test_read_dlc(single):
    trj = traja.read_dlc(single, bodypart="nose", fps=2, spatial_units="px")
    assert isinstance(trj, traja.TrajaDataFrame)
    assert list(trj.columns) == ["x", "y", "likelihood", "frame", "time"]
    npt.assert_allclose(trj.traja.xy, [[1, 2], [2, 3], [3, 4]])
    npt.assert_allclose(trj["time"], [0, 0.5, 1])
    assert trj.spatial_units == "px" and trj.fps == 2
    npt.assert_allclose(trj.traja.get_derivatives()["speed"][1:], 8**0.5)


def test_read_dlc_min_likelihood_and_average(single):
    trj = traja.read_dlc(single, bodypart=["nose", "tail"], min_likelihood=0.5)
    # Average of both, only the nose, and none
    npt.assert_allclose(trj[["x", "y"]], [[2, 3], [2, 3], [np.nan, np.nan]])
    npt.assert_allclose(trj["likelihood"], [0.9, 0.9, np.nan])


def test_read_dlc_multi_animal(multi):
    trjs = traja.read_dlc(multi, bodypart="nose")
    assert isinstance(trjs, traja.TrajaCollection)
    assert trjs["id"].tolist() == ["mouse1", "mouse1", "mouse2", "mouse2"]
    npt.assert_allclose(trjs["x"], [1, 2, 5, np.nan])
    assert trjs["frame"].tolist() == [0, 1, 0, 1]
    assert len(trjs.plot()) == 2


@pytest.mark.parametrize("text", [SINGLE, MULTI])
def test_read_dlc_hdf5(tmp_path, text):
    pytest.importorskip("tables")
    path = tmp_path / "track.csv"
    path.write_text(text)
    header = list(range(4 if text == MULTI else 3))
    df = pd.read_csv(path, header=header, index_col=0)
    df.to_hdf(tmp_path / "track.h5", key="df_with_missing", format="table")
    expected = traja.read_dlc(path, bodypart="nose")
    actual = traja.read_dlc(tmp_path / "track.h5", bodypart="nose")
    npt.assert_allclose(actual[["x", "y", "likelihood"]], expected[["x", "y", "likelihood"]])


def test_read_dlc_errors(single, tmp_path):
    with pytest.raises(ValueError, match="nose.*tail"):
        traja.read_dlc(single)
    with pytest.raises(ValueError, match="paw"):
        traja.read_dlc(single, bodypart="paw")
    other = tmp_path / "other.csv"
    other.write_text("x,y\n1,2\n")
    with pytest.raises(ValueError, match="DeepLabCut"):
        traja.read_dlc(other)
    other.write_text(SINGLE.replace("\n0,", "\nimg000.png,"))
    with pytest.raises(ValueError, match="training data"):
        traja.read_dlc(other, bodypart="nose")


@pytest.mark.parametrize("preset", ["original", "matlab", "standard"])
def test_read_sleap(tmp_path, preset):
    h5py = pytest.importorskip("h5py")
    # Two tracks, two nodes and four frames
    points = np.arange(32.0).reshape(2, 2, 2, 4)
    scores = np.ones((2, 2, 4))
    points[1, :, 0, 2] = np.nan
    scores[0, 0, 3] = 0.1
    axes = {"tracks": "track xy node frame", "point_scores": "track node frame"}
    order = {"tracks": (3, 0, 2, 1), "point_scores": (2, 0, 1)}
    with h5py.File(tmp_path / "a.h5", "w") as file:
        for name, values in (("tracks", points), ("point_scores", scores)):
            dims = axes[name].split()
            if preset == "standard":
                values = values.transpose(order[name])
                dims = [dims[i] for i in order[name]]
            file[name] = values
            if preset != "original":
                file[name].attrs["dims"] = json.dumps(dims)
        file["node_names"] = [b"nose", b"tail"]
        file["track_names"] = [b"a", b"b"]
        if preset != "original":
            file["first_frame"] = 10
    trjs = traja.read_sleap(tmp_path / "a.h5", bodypart="nose", min_likelihood=0.5, fps=10)
    first = 0 if preset == "original" else 10
    assert trjs["id"].tolist() == ["a"] * 4 + ["b"] * 4
    assert trjs["frame"].tolist() == list(range(first, first + 4)) * 2
    npt.assert_allclose(trjs["time"], trjs["frame"] / 10)
    npt.assert_allclose(trjs["x"], [0, 1, 2, np.nan, 16, 17, np.nan, 19])
    npt.assert_allclose(trjs["y"], [8, 9, 10, np.nan, 24, 25, np.nan, 27])
    with pytest.raises(ValueError, match="nose.*tail"):
        traja.read_sleap(tmp_path / "a.h5")


def test_read_sleap_other_file(tmp_path):
    h5py = pytest.importorskip("h5py")
    with h5py.File(tmp_path / "a.h5", "w") as file:
        file["x"] = [1]
    with pytest.raises(ValueError, match="SLEAP"):
        traja.read_sleap(tmp_path / "a.h5")
