from typing import Optional, Union

import numpy as np
import pandas as pd

from traja import TrajaDataFrame


def from_df(df: pd.DataFrame, xcol=None, ycol=None, time_col=None, **kwargs):
    """Returns a :class:`traja.frame.TrajaDataFrame` from a :class:`pandas DataFrame<pandas.DataFrame>`.

    Args:
      df (:class:`pandas.DataFrame`): Trajectory as pandas ``DataFrame``
      xcol (str)
      ycol (str)
      timecol (str)

    Returns:
      traj_df (:class:`~traja.frame.TrajaDataFrame`): Trajectory

    .. doctest::

        >>> df = pd.DataFrame({'x':[0,1,2],'y':[1,2,3]})
        >>> traja.from_df(df)
           x  y
        0  0  1
        1  1  2
        2  2  3

    """
    traj_df = TrajaDataFrame(df)

    # Identify x and y columns if defined by user
    if xcol and ycol:
        traj_df["x"] = pd.to_numeric(traj_df[xcol], errors="coerce")
        traj_df["y"] = pd.to_numeric(traj_df[ycol], errors="coerce")
    if time_col:
        traj_df[time_col] = pd.to_timedelta(
            traj_df[time_col], unit=kwargs.get("time_units", "s")
        )
        kwargs.update({"time_col": time_col})

    # Initialize metadata
    for var in traj_df._metadata:
        if not hasattr(traj_df, var):
            traj_df.__dict__[var] = None

    # Save additional metadata
    for key, val in kwargs.items():
        traj_df.__dict__[key] = val
    return traj_df


def _find_time_col(df: pd.DataFrame) -> Optional[str]:
    """Return the first column with "time" in its name, if any."""
    return next((col for col in df.columns if "time" in str(col).lower()), None)


def _parse_dates(col: pd.Series, date_parser=None) -> pd.Series:
    """Convert column to datetime, or return it unchanged if no format matches."""
    if date_parser is not None:
        return pd.Series(date_parser(col), index=col.index, name=col.name)
    for fmt in ("%Y-%m-%d %H:%M:%S:%f", "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return pd.to_datetime(col, format=fmt)
        except (ValueError, TypeError):
            continue
    try:
        return pd.to_datetime(col)
    except (ValueError, TypeError):
        return col


def read_file(
    filepath: str,
    id: Optional[str] = None,
    xcol: Optional[str] = None,
    ycol: Optional[str] = None,
    parse_dates: Union[str, bool] = False,
    xlim: Optional[tuple] = None,
    ylim: Optional[tuple] = None,
    spatial_units: str = "m",
    fps: Optional[float] = None,
    **kwargs,
):
    """Read a trajectory from a CSV, HDF5 or NumPy file and initialize metadata.

    HDF5 files need the optional ``tables`` package.

    Args:
      filepath (str): path to .csv, .h5, .hdf5, .hdf or .npy file with `x`, `y` and `time` (optional) columns
      id (str): id for trajectory
      xcol (str): name of column containing x coordinates
      ycol (str): name of column containing y coordinates
      parse_dates (Union[list,bool]): The behavior is as follows:
                                    - boolean. if True -> try parsing the index.
                                    - list of int or names. e.g. If [1, 2, 3] -> try parsing columns 1, 2, 3 each as a
                                    separate date column.
      xlim (tuple): x limits (min,max) for plotting
      ylim (tuple): y limits (min,max) for plotting
      spatial_units (str): for plotting (eg, 'cm')
      fps (float): for time calculations
      **kwargs: Additional arguments for :meth:`pandas.read_csv` or :meth:`pandas.read_hdf`.

    Returns:
        traj_df (:class:`~traja.main.TrajaDataFrame`): Trajectory

    """
    date_parser = kwargs.pop("date_parser", None)

    filepath = str(filepath)

    if filepath.endswith('.csv'):
        # TODO: Set index to first column containing 'time'
        df_test = pd.read_csv(filepath, nrows=10)

        # Strip whitespace
        whitespace_cols = [c for c in df_test if " " in df_test[c].name]
        stripped_cols = {c: lambda x: x.strip() for c in whitespace_cols}
        converters = {**stripped_cols, **kwargs.pop("converters", {})}

        # Downcast to float32 # TODO: Benchmark float32 vs float64 for very big dataset
        float_cols = df_test.select_dtypes(include=[float]).columns
        float32_cols = {c: np.float32 for c in float_cols}

        # Convert string columns to sequence_ids
        string_cols = [c for c in df_test if df_test[c].dtype == str]
        category_cols = {c: "category" for c in string_cols}
        dtype = {**float32_cols, **category_cols, **kwargs.pop("dtype", {})}

        time_col = _find_time_col(df_test)

        # Dates are parsed after reading, since `read_csv` no longer takes `date_parser`
        if isinstance(parse_dates, (list, tuple)):
            date_cols = [df_test.columns[c] if isinstance(c, int) else c for c in parse_dates]
        elif (parse_dates or date_parser) and time_col:
            date_cols = [time_col]
        else:
            date_cols = []
        for col in date_cols:
            dtype.pop(col, None)

        trj = pd.read_csv(
            filepath,
            converters=converters,
            dtype=dtype,
            **kwargs,
        )
        for col in date_cols:
            trj[col] = _parse_dates(trj[col], date_parser)
    elif filepath.endswith(('.h5', '.hdf5', '.hdf')):
        # Read HDF5 file
        trj = pd.read_hdf(filepath, **kwargs)
    elif filepath.endswith('.npy'):
        # Read numpy array file
        data = np.load(filepath)
        if data.ndim == 2:
            # Assume columns are x, y, and optionally time/z
            if data.shape[1] == 2:
                trj = pd.DataFrame(data, columns=['x', 'y'])
            elif data.shape[1] == 3:
                # Could be x,y,time or x,y,z - use xcol/ycol hints
                trj = pd.DataFrame(data, columns=['x', 'y', 'time'])
            elif data.shape[1] == 4:
                trj = pd.DataFrame(data, columns=['x', 'y', 'z', 'time'])
            else:
                raise ValueError(f"Expected 2-4 columns in .npy file, got {data.shape[1]}")
        else:
            raise ValueError(f"Expected 2D array in .npy file, got shape {data.shape}")
    else:
        raise NotImplementedError(f"File format not supported: {filepath}. Supported formats: .csv, .h5, .hdf5, .hdf, .npy")

    if xcol is not None or ycol is not None:
        if xcol not in trj or ycol not in trj:
            raise ValueError(f"{xcol} or {ycol} not found as headers.")

    # Rename columns if needed
    time_col = _find_time_col(trj)
    if time_col and time_col in trj.columns:
        trj.rename(columns={time_col: "time"}, inplace=True)
    elif fps is not None and "time" not in trj.columns:
        time = np.array([x for x in trj.index], dtype=int) / fps
        trj["time"] = time

    if xcol and ycol:
        if xcol in trj.columns and ycol in trj.columns:
            trj.rename(columns={xcol: "x", ycol: "y"}, inplace=True)

    trj = TrajaDataFrame(trj)

    # Set meta properties of TrajaDataFrame
    metadata = dict(
        id=id,
        xlim=xlim,
        spatial_units=spatial_units,
        title=kwargs.get("title", None),
        xlabel=kwargs.get("xlabel", None),
        ylabel=kwargs.get("ylabel", None),
        fps=fps,
    )
    trj.__dict__.update(**metadata)
    return trj
