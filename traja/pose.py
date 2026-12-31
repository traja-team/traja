"""Readers for pose estimation software."""
from typing import List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from traja.frame import TrajaCollection, TrajaDataFrame

__all__ = ["read_dlc", "read_sleap"]


def read_dlc(
    filepath: str,
    bodypart: Union[str, Sequence[str], None] = None,
    min_likelihood: Optional[float] = None,
    fps: Optional[float] = None,
    **metadata,
) -> Union[TrajaDataFrame, TrajaCollection]:
    """Read tracks from a DeepLabCut CSV or HDF5 file, with one or several animals.

    Args:
      filepath (str): Path to .csv or .h5 file. HDF5 files need the optional ``tables``
        package, and should be from a source you trust, since they can contain pickled
        objects.
      bodypart (str or list): Body part to follow, or several to average, for example to
        get the center of the animal. Can be left out if the file has only one.
      min_likelihood (float): Points with a lower likelihood become NaN
      fps (float): Frames per second, to add a ``time`` column in seconds
      **metadata: Metadata for plotting, such as ``spatial_units``

    Returns:
      trj (:class:`~traja.frame.TrajaDataFrame`): Trajectory with columns ``x``, ``y``,
      ``likelihood`` and ``frame``. For files with several animals, a
      :class:`~traja.frame.TrajaCollection` with their names in the column ``id``.

    .. note::

        When several body parts are averaged, each frame uses those that are found (and
        likely enough), and ``likelihood`` is their mean likelihood.

    """
    filepath = str(filepath)
    if filepath.endswith(".csv"):
        with open(filepath) as file:
            names = [file.readline().split(",")[0].strip() for _ in range(4)]
        if names[:3] == ["scorer", "bodyparts", "coords"]:
            header = [0, 1, 2]
        elif names == ["scorer", "individuals", "bodyparts", "coords"]:
            header = [0, 1, 2, 3]
        else:
            raise ValueError(f"{filepath} does not have the header of a DeepLabCut file")
        df = pd.read_csv(filepath, header=header, index_col=0)
    elif filepath.endswith((".h5", ".hdf5")):
        df = pd.read_hdf(filepath)
    else:
        raise NotImplementedError(f"File format not supported: {filepath}")

    levels = list(df.columns.names)
    if "bodyparts" not in levels or "coords" not in levels:
        raise ValueError(f"{filepath} does not have the header of a DeepLabCut file")
    if not pd.api.types.is_integer_dtype(df.index):
        raise ValueError(
            f"{filepath} is not indexed by frame number. Labeled training data is not supported"
        )
    df.columns = df.columns.droplevel([n for n in levels if n not in _LEVELS])

    several = "individuals" in levels
    names = list(df.columns.unique("individuals")) if several else [None]
    tracks = {}
    for name in names:
        animal = df[name] if several else df
        available = list(animal.columns.unique("bodyparts"))
        # Body parts that are not of an individual, such as corners of the arena
        if name == "single" and len(names) > 1:
            continue
        parts = _select_parts(bodypart, available)
        has_score = "likelihood" in animal.columns.unique("coords")
        points = np.stack([animal[p][["x", "y"]].to_numpy(float) for p in parts], axis=1)
        scores = (
            np.stack([animal[p]["likelihood"].to_numpy(float) for p in parts], axis=1)
            if has_score
            else np.full(points.shape[:2], np.nan)
        )
        tracks[name] = _track(points, scores, min_likelihood, df.index.to_numpy(), fps)
    return _combine(tracks, several, fps, metadata)


_LEVELS = ("individuals", "bodyparts", "coords")


def read_sleap(
    filepath: str,
    bodypart: Union[str, Sequence[str], None] = None,
    min_likelihood: Optional[float] = None,
    fps: Optional[float] = None,
    **metadata,
) -> TrajaCollection:
    """Read tracks from a SLEAP analysis file.

    In SLEAP, use "Export Analysis HDF5" to create it. Reading it needs the optional
    ``h5py`` package.

    Args:
      filepath (str): Path to analysis .h5 file
      bodypart (str or list): Body part (node) to follow, or several to average. Can be left
        out if there is only one.
      min_likelihood (float): Points with a lower score become NaN
      fps (float): Frames per second, to add a ``time`` column in seconds
      **metadata: Metadata for plotting, such as ``spatial_units``

    Returns:
      trjs (:class:`~traja.frame.TrajaCollection`): Trajectories with columns ``x``, ``y``,
      ``likelihood``, ``frame`` and ``id``, which is the name of the track.

    .. note::

        ``frame`` counts from the first frame in the file. Some versions of SLEAP leave out
        empty frames at the start of the video without recording how many.

    """
    try:
        import h5py
    except ImportError:
        raise ImportError(
            "Missing optional dependency 'h5py'. Install it with pip install h5py."
        )

    with h5py.File(str(filepath), "r") as file:
        if "tracks" not in file or "node_names" not in file:
            raise ValueError(f"{filepath} is not a SLEAP analysis file with tracks")
        points = _read_axes(file["tracks"], ["track", "xy", "node", "frame"])
        scores = (
            _read_axes(file["point_scores"], ["track", "node", "frame"])
            if "point_scores" in file
            else np.full((points.shape[0],) + points.shape[2:], np.nan)
        )
        nodes = _decode(file["node_names"])
        names = _decode(file["track_names"]) if "track_names" in file else []
        first = int(file["first_frame"][()]) if "first_frame" in file else 0

    # Files without tracking have no track names
    names = names or [f"track_{i}" for i in range(len(points))]
    parts = [nodes.index(p) for p in _select_parts(bodypart, nodes)]
    frames = np.arange(points.shape[-1]) + first
    tracks = {
        name: _track(
            points[i][:, parts].transpose(2, 1, 0), scores[i][parts].T, min_likelihood, frames, fps
        )
        for i, name in enumerate(names)
    }
    return _combine(tracks, True, fps, metadata)


def _decode(names) -> List[str]:
    return [n.decode() if isinstance(n, bytes) else str(n) for n in names[()]]


def _read_axes(dataset, axes: List[str]) -> np.ndarray:
    """Read a dataset with its dimensions in the order of ``axes``, which is the order in
    the file unless its attribute ``dims`` says otherwise."""
    values = np.asarray(dataset[()], dtype=float)
    dims = dataset.attrs.get("dims")
    if dims is None:
        return values
    if isinstance(dims, (str, bytes)):
        import json

        dims = json.loads(dims)
    dims = [d.decode() if isinstance(d, bytes) else str(d) for d in dims]
    return values.transpose([dims.index(axis) for axis in axes])


def _select_parts(bodypart, available: List[str]) -> List[str]:
    """Return the requested body parts as a list, or raise an error that lists them."""
    if bodypart is None:
        if len(available) > 1:
            raise ValueError(f"Choose a bodypart, or several to average, from {available}")
        return available
    parts = [bodypart] if isinstance(bodypart, str) else list(bodypart)
    missing = [p for p in parts if p not in available]
    if missing or not parts:
        raise ValueError(f"No bodypart {missing}. Choose from {available}")
    return parts


def _track(points, scores, min_likelihood, frames, fps) -> pd.DataFrame:
    """Average body parts, with points as (frame, part, xy) and scores as (frame, part)."""
    found = ~np.isnan(points).any(axis=2)
    if min_likelihood is not None:
        if found.any() and np.isnan(scores).all():
            raise ValueError("The file has no likelihoods to compare with min_likelihood")
        found &= scores >= min_likelihood
    count = found.sum(axis=1)
    with np.errstate(invalid="ignore"):
        xy = np.where(found[..., None], points, 0).sum(axis=1) / count[:, None]
        score = np.where(found, scores, 0).sum(axis=1) / count
    track = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "likelihood": score, "frame": frames})
    if fps is not None:
        track["time"] = track["frame"] / fps
    return track


def _combine(tracks: dict, several: bool, fps, metadata):
    if several:
        trj = pd.concat(
            [track.assign(id=name) for name, track in tracks.items()], ignore_index=True
        )
        trj = TrajaCollection(trj, id_col="id")
    else:
        (track,) = tracks.values()
        trj = TrajaDataFrame(track)
    trj.__dict__.update(fps=fps, **metadata)
    return trj
