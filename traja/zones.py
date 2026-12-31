"""Zones of an arena, such as the center of an open field or the arms of a maze."""
from typing import Optional

import numpy as np
import pandas as pd

import traja
from traja.core import is_datetime_or_timedelta_dtype
from traja.frame import TrajaDataFrame

__all__ = ["circle", "in_zone", "plot_zones", "rectangle", "zone_metrics"]


def rectangle(xmin: float, ymin: float, xmax: float, ymax: float):
    """Return a rectangular zone as a shapely polygon."""
    from shapely.geometry import box

    if xmin >= xmax or ymin >= ymax:
        raise ValueError("xmin and ymin must be smaller than xmax and ymax")
    return box(xmin, ymin, xmax, ymax)


def circle(x: float, y: float, radius: float):
    """Return a circular zone around ``x``, ``y`` as a shapely polygon with 256 sides."""
    from shapely.geometry import Point

    if radius <= 0:
        raise ValueError("radius must be positive")
    return Point(x, y).buffer(radius, 64)


def _to_shape(zone):
    """Return zone as a shapely geometry."""
    from shapely.geometry import Polygon

    shape = zone if hasattr(zone, "geom_type") else Polygon(zone)
    if shape.geom_type not in ("Polygon", "MultiPolygon"):
        raise ValueError(f"A zone must be a polygon, not a {shape.geom_type}")
    if shape.is_empty or not shape.is_valid:
        raise ValueError("The zone is empty or its outline crosses itself")
    return shape


def in_zone(trj: TrajaDataFrame, zone) -> pd.Series:
    """Return which points are in a zone, including its boundary.

    Args:
      trj (:class:`~traja.frame.TrajaDataFrame`): Trajectory
      zone: List of (x, y) corners, or a shapely polygon, for example from
        :func:`~traja.zones.rectangle` or :func:`~traja.zones.circle`

    Returns:
      inside (:class:`pandas.Series`): True or False for each point. Points with missing
      coordinates are False.

    .. doctest::

        >>> df = traja.TrajaDataFrame({'x':[0,1,2],'y':[0,1,2]})
        >>> traja.in_zone(df, traja.rectangle(0, 0, 1, 1)).tolist()
        [True, True, False]

    """
    from shapely.geometry import Point
    from shapely.prepared import prep

    shape = _to_shape(zone)
    x, y = trj["x"].to_numpy(dtype=float), trj["y"].to_numpy(dtype=float)
    xmin, ymin, xmax, ymax = shape.bounds
    inside = (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
    candidates = np.flatnonzero(inside)
    try:
        from shapely import intersects_xy, prepare
    except ImportError:  # shapely < 2
        prepared = prep(shape)
        inside[candidates] = [
            prepared.intersects(Point(x[i], y[i])) for i in candidates
        ]
    else:
        prepare(shape)
        inside[candidates] = intersects_xy(shape, x[candidates], y[candidates])
    return pd.Series(inside, index=trj.index, name="in_zone")


def zone_metrics(
    trj: TrajaDataFrame, zones: dict, id_col: Optional[str] = None
) -> pd.DataFrame:
    """Summarize the time spent in zones and the entries into them.

    Args:
      trj (:class:`~traja.frame.TrajaDataFrame`): One trajectory, or several if ``id_col``
        is given
      zones (dict): Zones by name, see :func:`~traja.zones.in_zone`. They can overlap.
      id_col (str): Column that identifies the trajectories (Default value = None)

    Returns:
      metrics (:class:`pandas.DataFrame`): One row per zone, or per id and zone, with

      - ``time``: time in the zone
      - ``fraction``: share of the observed time
      - ``entries``: how often it was entered from outside. Starting in the zone is not an
        entry.
      - ``latency``: time until the first point in the zone, 0 if it starts there and NaN
        if it is never visited
      - ``distance``: length of the steps that start and end in the zone

      Times are in seconds for datetimes and timedeltas, otherwise in the units of the
      time column. Without times they are numbers of rows.

    .. note::

        The time from one point to the next counts for the zones of the first of them. Points
        with missing coordinates do not count, and do not cause an entry when the animal is
        in the same zone before and after them.

    """
    shapes = {name: _to_shape(zone) for name, zone in zones.items()}
    if id_col is None:
        return pd.DataFrame(
            [_zone_row(trj, shape) for shape in shapes.values()],
            index=pd.Index(list(shapes), name="zone"),
            columns=_COLUMNS,
        )
    if id_col not in trj:
        raise ValueError(f"No column {id_col!r} to identify trajectories")
    keys, rows = [], []
    for id_, group in trj.groupby(id_col, sort=False, observed=True):
        # Groups do not always keep the metadata
        group.__dict__["time_col"] = trj.__dict__.get("time_col")
        for name, shape in shapes.items():
            keys.append((id_, name))
            rows.append(_zone_row(group, shape))
    index = pd.MultiIndex.from_tuples(keys, names=[id_col, "zone"]) if keys else None
    return pd.DataFrame(rows, index=index, columns=_COLUMNS)


_COLUMNS = ["time", "fraction", "entries", "latency", "distance"]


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


def _zone_row(trj: TrajaDataFrame, shape) -> list:
    xy = trj[["x", "y"]].to_numpy(dtype=float)
    observed = ~np.isnan(xy).any(axis=1)
    if not observed.any():
        return [0.0, np.nan, 0, np.nan, 0.0]
    time = _seconds(trj)
    inside = in_zone(trj, shape).to_numpy()
    intervals = np.diff(time)
    total = intervals[observed[:-1]].sum()
    spent = intervals[inside[:-1]].sum()
    states = inside[observed].astype(int)
    steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    return [
        spent,
        spent / total if total > 0 else np.nan,
        int((np.diff(states) == 1).sum()),
        time[np.argmax(inside)] - time[0] if inside.any() else np.nan,
        steps[inside[:-1] & inside[1:]].sum(),
    ]


def plot_zones(zones: dict, ax=None, colors: Optional[dict] = None, alpha: float = 0.2):
    """Draw zones with their names.

    Args:
      zones (dict): Zones by name, see :func:`~traja.zones.in_zone`
      ax (:class:`~matplotlib.axes.Axes`): Axes, by default the current ones, so that zones
        are added to a trajectory that was just plotted
      colors (dict): Colors by name of the zone
      alpha (float): Opacity of the area

    Returns:
      ax (:class:`~matplotlib.axes.Axes`): Axes

    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path

    ax = ax or plt.gca()
    colors = colors or {}
    for i, (name, zone) in enumerate(zones.items()):
        shape = _to_shape(zone)
        color = colors.get(name, f"C{i % 10}")
        polygons = shape.geoms if shape.geom_type == "MultiPolygon" else [shape]
        for polygon in polygons:
            # Holes are separate rings of the same path
            rings = [polygon.exterior] + list(polygon.interiors)
            path = Path.make_compound_path(
                *(Path(np.asarray(ring.coords)[:, :2], closed=True) for ring in rings)
            )
            ax.add_patch(PathPatch(path, facecolor=color, edgecolor="none", alpha=alpha))
            ax.add_patch(PathPatch(path, facecolor="none", edgecolor=color))
        point = shape.representative_point()
        ax.annotate(
            str(name), (point.x, point.y), ha="center", va="center", color=color, zorder=10
        )
    ax.autoscale_view()
    return ax
