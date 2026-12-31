"""Gaps, jumps and stops in trajectories."""
from typing import Optional

import numpy as np
import pandas as pd

import traja
from traja.core import is_datetime_or_timedelta_dtype
from traja.frame import TrajaDataFrame

__all__ = ["fill_gaps", "find_stops", "remove_jumps"]


def _seconds(trj: TrajaDataFrame) -> np.ndarray:
    """Return times as floats, or row numbers if there are none."""
    time_col = traja.trajectory._get_time_col(trj)
    if time_col is None:
        return np.arange(len(trj), dtype=float)
    time = traja.trajectory._get_time(trj, time_col)
    if is_datetime_or_timedelta_dtype(time) or isinstance(time.dtype, pd.DatetimeTZDtype):
        return (time - time.min()).dt.total_seconds().to_numpy(dtype=float)
    if not pd.api.types.is_numeric_dtype(time):
        raise ValueError(f"Column {time_col!r} has no numbers, datetimes or timedeltas")
    return time.to_numpy(dtype=float)


def _axes(trj: TrajaDataFrame) -> list:
    return ["x", "y", "z"] if "z" in trj.columns else ["x", "y"]


def fill_gaps(trj: TrajaDataFrame, max_gap: Optional[int] = None) -> TrajaDataFrame:
    """Fill missing coordinates by linear interpolation in time.

    Missing points at the start and end are not filled. Other columns are not changed, so
    recalculate columns such as ``speed`` afterwards.

    Args:
      trj (:class:`~traja.frame.TrajaDataFrame`): One trajectory
      max_gap (int): Longest gap to fill, in rows. Longer gaps stay empty. By default all
        gaps are filled.

    Returns:
      trj (:class:`~traja.frame.TrajaDataFrame`): Copy with filled coordinates

    .. doctest::

        >>> df = traja.TrajaDataFrame({'x':[0,None,2],'y':[0,None,4]})
        >>> traja.fill_gaps(df)
             x    y
        0  0.0  0.0
        1  1.0  2.0
        2  2.0  4.0

    """
    if max_gap is not None and max_gap < 1:
        raise ValueError(f"max_gap must be at least 1, not {max_gap}")
    filled = trj.copy()
    axes = _axes(trj)
    points = trj[axes].to_numpy(dtype=float)
    # A point without one of its coordinates is missing
    observed = np.flatnonzero(~np.isnan(points).any(axis=1))
    if len(observed) < 2:
        return filled
    rows = np.arange(len(trj))
    missing = np.isnan(points).any(axis=1)
    missing[: observed[0]] = missing[observed[-1] :] = False
    if max_gap is not None:
        after = np.searchsorted(observed, rows[missing])
        length = observed[after] - observed[after - 1] - 1
        missing[rows[missing][length > max_gap]] = False
    time = _seconds(trj)
    if missing.any() and not (np.diff(time) >= 0).all():
        raise ValueError("Times must be sorted and complete to fill gaps")
    for i, axis in enumerate(axes):
        values = points[:, i].copy()
        values[missing] = np.interp(time[missing], time[observed], points[observed, i])
        filled[axis] = values
    return filled


def remove_jumps(trj: TrajaDataFrame, max_speed: float) -> TrajaDataFrame:
    """Set coordinates to NaN where the tracking jumps to another place and back.

    Each point is compared with the last one that was kept. It is removed if getting there
    takes a higher speed than ``max_speed``. The first point is always kept, so it has to be
    correct. Use :func:`~traja.cleaning.fill_gaps` to fill the removed points.

    Args:
      trj (:class:`~traja.frame.TrajaDataFrame`): One trajectory
      max_speed (float): Highest possible speed, per second for datetimes and timedeltas,
        otherwise per unit of the time column. Without times it is the distance per row.

    Returns:
      trj (:class:`~traja.frame.TrajaDataFrame`): Copy without the jumps

    """
    if not max_speed > 0:
        raise ValueError("max_speed must be positive")
    axes = _axes(trj)
    points = trj[axes].to_numpy(dtype=float, copy=True)
    time = _seconds(trj)
    jump = np.zeros(len(trj), dtype=bool)
    last = None
    for i in np.flatnonzero(~np.isnan(points).any(axis=1)):
        if last is not None:
            distance = np.sqrt(((points[i] - points[last]) ** 2).sum())
            if distance > max_speed * (time[i] - time[last]):
                jump[i] = True
                continue
        last = i
    cleaned = trj.copy()
    points[jump] = np.nan
    for i, axis in enumerate(axes):
        cleaned[axis] = points[:, i]
    return cleaned


def find_stops(trj: TrajaDataFrame, radius: float, min_duration: float) -> pd.DataFrame:
    """Find periods in which the animal stays within a small area.

    A stop starts at a point and lasts as long as the following points are within ``radius``
    of it. The radius should be larger than the tracking noise.

    Args:
      trj (:class:`~traja.frame.TrajaDataFrame`): One trajectory
      radius (float): Largest distance from the first point of the stop
      min_duration (float): Shortest stop, in seconds for datetimes and timedeltas,
        otherwise in units of the time column. Without times it is a number of rows.

    Returns:
      stops (:class:`pandas.DataFrame`): One row per stop, with the index labels of the first
      and last point (``start``, ``stop``), ``duration``, number of points (``n_points``)
      and mean coordinates (``x``, ``y`` and for 3D ``z``)

    .. note::

        Points with missing coordinates do not end a stop.

    .. doctest::

        >>> df = traja.TrajaDataFrame({'x':[0,5,5,5,9],'y':[0,0,0,0,0]})
        >>> traja.find_stops(df, radius=1, min_duration=2)[['start', 'stop', 'duration']]
           start  stop  duration
        0      1     3       2.0

    """
    if not radius >= 0 or not min_duration > 0:
        raise ValueError("radius must not be negative and min_duration must be positive")
    axes = _axes(trj)
    points = trj[axes].to_numpy(dtype=float)
    rows = np.flatnonzero(~np.isnan(points).any(axis=1))
    points, time, labels = points[rows], _seconds(trj)[rows], trj.index[rows]
    stops = []
    first = 0
    while first < len(points):
        last = _last_within(points, first, radius)
        duration = time[last] - time[first]
        if duration >= min_duration:
            center = points[first : last + 1].mean(axis=0)
            stops.append(
                [labels[first], labels[last], duration, last - first + 1, *center]
            )
            first = last + 1
        else:
            first += 1
    return pd.DataFrame(stops, columns=["start", "stop", "duration", "n_points", *axes])


def _last_within(points: np.ndarray, first: int, radius: float) -> int:
    """Return the last of the consecutive points within radius of the first one."""
    size = 64
    start = first + 1
    while start < len(points):
        chunk = points[start : start + size]
        outside = ((chunk - points[first]) ** 2).sum(axis=1) > radius**2
        if outside.any():
            return start + int(np.argmax(outside)) - 1
        start += size
        size *= 2
    return len(points) - 1
