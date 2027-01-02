# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and the first number of each version is the year of the release.

## [Unreleased]

### Fixed

- `polar_bar` and `animate` no longer show warnings about axis labels (#95) and, with pandas 2, about setting values on a copy (#9)

## [27.0.0] - 2027-01-02

The first number of the version is the year of the release, so this follows 25.1.0.

### Changed

- The deprecated neural network code will be removed in 28.0, not in 26.0. To keep using it, install `traja<28`

### Fixed

- `rotate` without `origin` rotates around the middle of the trajectory. It used half the width and height as the center, which moved trajectories that don't start at 0. It also works with missing points and plain DataFrames now
- `calc_laterality` works if the trajectory has a `turn_angle` column
- `distance_between` compares only the coordinates of TrajaDataFrames. It treated time and other columns as coordinates too

## [25.1.0] - 2026-12-31

### Added

- `fill_gaps` interpolates missing points, `remove_jumps` removes tracking errors and `find_stops` finds pauses
- `zone_metrics` gives time, entries, latency and distance in zones, `in_zone` finds the points in a zone and `plot_zones` draws them (#19)
- `read_dlc` reads DeepLabCut CSV and HDF5 files, and `read_sleap` reads SLEAP analysis files, with one or several animals (#99)
- Path metrics `straightness`, `sinuosity`, `emax`, `directional_change` and `mean_squared_displacement`
- `metrics` summarizes each trajectory as one row, also as `df.traja.metrics(id_col=...)` and `TrajaCollection.metrics()`

### Changed

- `expected_sq_displacement` returns different results, because the old ones were wrong (see Fixed)
- Importing traja without PyTorch no longer shows a warning. Using a model then raises an error that says what to install

### Deprecated

- The neural network models and training code in `traja.models`, the data loaders and pedestrian datasets in `traja.dataset`, and `plot_prediction`. They show a warning and will be removed in 26.0. Data augmentation, feature extraction and `to_tensor` stay

### Fixed

- `fill_in_traj` fills gaps instead of returning the trajectory unchanged
- `expected_sq_displacement` gave wrong values: it used the angle to the x axis in degrees instead of the turning angle in radians, and the last term of equation 1 was wrong. Both equations now also work for straight trajectories, where they divided by 0

## [25.0.3] - 2026-12-29

### Fixed

- `read_file` can open `.npy` and HDF5 files, which failed because they were first read as CSV
- Speed and acceleration work when time is a datetime or timedelta index, or a timedelta column
- `resample_time` accepts "50L"-style units with pandas 3, which removed them; the docs now use "50ms"
- `resample_time` works with timedeltas and duplicate timestamps, and reports the real error for invalid units
- `rediscretize` with `time_out` works with a time index
- `plot_period` no longer crashes, and shades the hours given in `dark`

## [25.0.2] - 2026-12-28

### Fixed

- `calc_flow_angles` no longer flips diagonal moves vertically, which made arrows in `plot_quiver`, `plot_flow` and `plot_stream` wrong for diagonal movement (#104)
- `import traja` failed after a plain `pip install traja` because scikit-learn and seaborn were missing from the package dependencies
- `traja[dl]` extra is now available, as the PyTorch warning suggests
- `from_xy` and `plot_xy` accept a DataFrame again with recent pandas
- Speed and acceleration were wrong (1000 times too large for speed with pandas 3 defaults) when the time column did not use nanosecond resolution
- Speed calculations with datetimes work on Windows with NumPy 1
- `read_file` works with pandas 3, which removed the date arguments it relied on
- Plotting works with matplotlib versions that removed `cm.get_cmap`

### Changed

- CI installs with pip instead of Miniconda, covers Python 3.13, and checks that the built package imports

## [25.0.0] - 2025-01-21

### Changed

- **BREAKING**: Updated minimum Python version from 3.6 to 3.8 to comply with EOL Python versions
- Updated setup.py classifiers to include Python 3.8-3.12
- Modernized pre-commit configuration with latest hooks (black 24.1.1, isort 5.13.2, flake8 7.0.0, mypy 1.8.0)
- Updated GitHub Actions CI to test against Python 3.8, 3.9, 3.10, 3.11, and 3.12

### Added

- **3D Trajectory Support**: Full support for x, y, z spatial coordinates
  - `TrajaAccessor._has_z()` - Check if trajectory has z coordinate
  - `TrajaAccessor.xyz` property - Access x,y,z coordinates as numpy array
  - `TrajaAccessor.center` - Returns (x, y, z) center for 3D trajectories
  - `TrajaAccessor.bounds` - Returns ((xmin, xmax), (ymin, ymax), (zmin, zmax)) for 3D
  - `distance()` - Calculates 3D Euclidean distance if z exists
  - `calc_displacement()` - Computes 3D displacement if z exists
  - `length()` - Automatically supports 3D via calc_displacement()
  - `plot_3d()` - Now uses actual z coordinates if available (falls back to time as z-axis for 2D data)
- **File Format Support**: Added HDF5 and NumPy file support to `read_file()`
  - `.h5`, `.hdf5`, `.hdf` - Read HDF5 files with pandas
  - `.npy` - Read NumPy array files (2-4 columns: x, y, [z], [time])
  - Better error messages for unsupported formats
- **GPS/Lat-Long Support**: Full support for GPS coordinate workflows
  - `latlon_to_xy()` - Convert GPS coordinates to local x, y in meters (Haversine formula)
  - `from_latlon()` - Create TrajaDataFrame directly from lat/lon arrays
  - Preserves original lat/lon columns alongside x/y coordinates
  - Note: Accuracy best for distances <100km; use pyproj for larger areas
- **Export Methods**: Save trajectories in multiple formats
  - `to_csv()` - Export to CSV with all metadata
  - `to_hdf()` - Export to HDF5 format
  - `to_npy()` - Export to NumPy array (auto-selects x,y or x,y,z)
- **Convenience Properties and Methods**:
  - `TrajaAccessor.speed` property - Quick access to instantaneous speed
  - `TrajaAccessor.displacement` property - Quick access to displacement series
  - `TrajaAccessor.summary()` method - Generate comprehensive trajectory statistics
    - Returns dict with: n_points, center, bounds, distance, length, dimensionality, mean_speed, max_speed, mean_acceleration
- **Deep Learning Integration**: Production-ready features for training neural networks on trajectory data
  - **Data Augmentation Methods**:
    - `augment_rotate()` - Rotate trajectory by angle for rotation-invariant models
    - `augment_noise()` - Add Gaussian noise for robustness to measurement errors
    - `augment_reverse()` - Time-reverse trajectory when temporal direction is unimportant
    - `augment_scale()` - Scale coordinates for scale-invariant models
    - `augment_subsample()` - Subsample for different temporal resolutions
  - **Sequence Processing**:
    - `pad_trajectory()` - Pad to target length with 'edge', 'constant', or 'linear' modes
    - `truncate_trajectory()` - Truncate with 'end', 'start', or 'random' modes
    - `normalize_trajectory()` - Center and scale coordinates for better convergence
  - **PyTorch Integration**:
    - `to_tensor()` - Convert to PyTorch tensors (falls back to numpy if torch unavailable)
  - **Feature Extraction**:
    - `extract_features()` - Generate ML-ready features (displacement, speed, turn_angle, heading, acceleration)
  - **Dataset Utilities**:
    - `train_test_split()` - Split trajectory lists into train/val/test sets with shuffle and random_state support
  - Added comprehensive Jupyter notebook demo: `examples/deep_learning_demo.ipynb`
    - Demonstrates all DL features using public jaguar tracking dataset
    - Complete preprocessing pipeline example
    - Visualization of augmentations and feature extraction
- **Visualization Enhancements**: New plotting methods for better trajectory analysis
  - `plot_interactive()` - Interactive 2D/3D plots with plotly (zoom, pan, rotate)
  - `plot_heatmap()` - 2D heatmap showing time spent in each location
  - `plot_speed()` - Speed profile over time
  - `plot_acceleration()` - Acceleration profile over time
  - `plot_trajectory_components()` - Comprehensive 4-panel visualization (path, components, speed, displacement)
- **Performance Optimizations**: Faster processing for large datasets
  - `batch_process()` - Parallel processing of trajectory lists using joblib
  - Added caching mechanism for expensive computations in TrajaAccessor
  - All visualization methods support both 2D and 3D trajectories
- Added comprehensive `pyproject.toml` with modern build system configuration (PEP 517/518 compliant)
- Added mypy configuration for gradual type checking adoption
- Added isort configuration for consistent import ordering
- Added pytest and coverage configuration in pyproject.toml
- Added type hints to core functions in `frame.py`, `trajectory.py`, and `core.py`
- Added proper docstring to `is_datetime_or_timedelta_dtype()` function
- Enhanced pre-commit hooks with additional checks (trailing-whitespace, check-yaml, check-json, etc.)

### Documentation

- Updated `README.rst` to reflect Python 3.8+ requirement
- Added Deep Learning Integration section to `README.rst` with examples
- Created comprehensive `docs/source/deep_learning.rst` documentation page:
  - Complete API reference for all DL features
  - Code examples for every feature
  - Complete preprocessing pipeline example
  - Use cases and best practices
- Added deep learning page to documentation index
- Updated `docs/source/install.rst` with correct Python version requirement
- Updated `docs/source/contributing.rst` with:
  - Python 3.8+ requirement
  - Type hints guidelines for contributors
  - Pre-commit hooks usage instructions
  - Description of automated code quality checks (black, isort, flake8, mypy)
- Created `examples/README.md` documenting the deep learning demo notebook

### Fixed

- Fixed deprecated `pd.datetime` usage, replaced with `pd.to_datetime()` (fixes pandas 2.0+ compatibility)
- Fixed lambda closure bug in `parsers.py:126` by using default argument pattern
- **Performance**: Replaced inefficient `np.append()` calls with `np.concatenate()` or list comprehensions:
  - `trajectory.py:488` - Used list comprehension for angle accumulation (major speedup in `calc_flow_angles()`)
  - `trajectory.py:679` - Replaced `np.append()` with `np.concatenate()` in trajectory generation
  - `trajectory.py:1199,1205` - Used `np.concatenate()` for frame boundary handling
  - `plotting.py:1077` - Replaced `np.append()` with `np.concatenate()` in run-length encoding
- **Critical Bug**: Fixed missing `inplace=True` in DataFrame rename operations (silent failures):
  - `parsers.py:153,161` - Fixed column renaming in `read_file()`
  - `trajectory.py:274,278` - Fixed column renaming in `from_xy()`
  - `trajectory.py:1256,1259,1260,1266` - Fixed Series rename and DataFrame replace not being assigned
- Replaced 18 generic `Exception` raises with specific exception types:
  - `ValueError` for invalid parameter values (7 instances)
  - `KeyError` for missing required columns (2 instances)
  - `TypeError` for type mismatches (3 instances)
  - `FileNotFoundError` for missing files (2 instances)
- Improved error messages to be more descriptive and actionable
- Enhanced `is_datetime_or_timedelta_dtype()` to accept both Series and Index types (addresses issue #103)

### Technical Improvements

- Better type safety with gradual type hint adoption
- Improved code quality with comprehensive linting in pre-commit
- More robust CI/CD pipeline testing across all supported Python versions
- Modern package metadata and build configuration
- Better development workflow with pre-commit hooks

### Migration Notes

- Projects using Python 3.6 or 3.7 must upgrade to Python 3.8+
- Code catching generic `Exception` may need updates to catch specific exception types
- The deprecated pandas datetime API is now fixed and compatible with pandas 2.0+
