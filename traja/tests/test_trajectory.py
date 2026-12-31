import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest
from pandas.testing import assert_series_equal

import traja

df = traja.generate(n=20, convex_hull=True)


def test_polar_to_z():
    df_copy = df.copy()
    polar = traja.cartesian_to_polar(df_copy.traja.xy)
    z = traja.polar_to_z(*polar)
    z_actual = z[:10]
    z_expected = np.array(
        [
            0.0 + 0.0j,
            1.162_605_74 + 1.412_179_34j,
            1.861_836_8 + 2.727_243_73j,
            1.860_393_36 + 4.857_966_96j,
            -0.096_486_29 + 5.802_456_77j,
            -1.735_291_68 + 4.940_704_34j,
            -4.189_217_4 + 4.951_826_17j,
            -5.712_624_22 + 4.177_006j,
            -7.567_193_14 + 3.404_176_98j,
            -9.415_289_13 + 2.743_725_89j,
        ]
    )

    npt.assert_allclose(z_actual, z_expected)


def test_cartesian_to_polar():
    df_copy = df.copy()
    xy = df_copy.traja.xy

    r_actual, theta_actual = traja.cartesian_to_polar(xy)
    r_expected = np.array(
        [
            0.0,
            1.829_180_85,
            3.302_165_14,
            5.202_009_84,
            5.803_258_93,
            5.236_582_53,
            6.486_148_69,
            7.076_825_18,
            8.297_640_2,
            9.806_921_08,
        ]
    )
    theta_expected = np.array(
        [
            0.0,
            0.882_026_17,
            0.971_788_83,
            1.205_067_81,
            1.587_423_32,
            1.908_560_74,
            2.272_960_35,
            2.510_239_91,
            2.718_855_22,
            2.858_033_49,
        ]
    )

    npt.assert_allclose(r_actual[:10], r_expected)
    npt.assert_allclose(theta_actual[:10], theta_expected)


@pytest.mark.parametrize("n", [0, 1, 2, 5, 11])
def test_expected_sq_displacement(n):
    # With a constant step length and turning angle there is nothing random, so the
    # expected squared displacement is the actual one
    heading = np.radians(20 * np.arange(12))
    x = np.append(0, np.cos(heading).cumsum())
    y = np.append(0, np.sin(heading).cumsum())
    trj = traja.TrajaDataFrame({"x": x, "y": y})
    esd = traja.expected_sq_displacement(trj, n=n)
    npt.assert_allclose(esd, x[n] ** 2 + y[n] ** 2, atol=1e-10)
    assert list(trj.columns) == ["x", "y"]


@pytest.mark.parametrize("eqn1", [True, False])
def test_expected_sq_displacement_unbiased_turns(eqn1):
    # Steps of length 1 that turn by +60 and -60 degrees: mean cosine 1/2, mean sine 0
    heading = np.radians([0, 60] * 5 + [0])
    x = np.append(0, np.cos(heading).cumsum())
    y = np.append(0, np.sin(heading).cumsum())
    trj = traja.TrajaDataFrame({"x": x, "y": y})
    esd = [traja.expected_sq_displacement(trj, n=n, eqn1=eqn1) for n in (1, 2, 3)]
    # 1, then 2 + 2 * 1/2, then 3 + 2 * (2 * 1/2 + 1/4)
    npt.assert_allclose(esd, [1, 3, 5.5])


@pytest.mark.parametrize("eqn1", [True, False])
def test_expected_sq_displacement_straight(eqn1):
    # Steps of length 5 in one direction
    trj = traja.TrajaDataFrame({"x": 3.0 * np.arange(11), "y": 4.0 * np.arange(11)})
    esd = [traja.expected_sq_displacement(trj, n=n, eqn1=eqn1) for n in (1, 2, 10)]
    npt.assert_allclose(esd, [25, 100, 2500])


@pytest.mark.parametrize("column", ["heading", "angle"])
def test_expected_sq_displacement_existing_column(column):
    # An existing column can be outdated or in radians, so it must not be used
    trj = traja.TrajaDataFrame({"x": [0, 1, 2, 2, 3, 5], "y": [0, 0, 1, 2, 2, 3]})
    expected = traja.expected_sq_displacement(trj, n=4)
    trj[column] = [0.0, 0.1, 0.7, 1.6, 0.0, 0.4]
    npt.assert_allclose(traja.expected_sq_displacement(trj, n=4), expected)


def test_expected_sq_displacement_closed_path():
    # A regular hexagon ends where it starts, and the result must not be negative
    heading = np.radians(60 * np.arange(6))
    x = np.append(0, np.cos(heading).cumsum())
    y = np.append(0, np.sin(heading).cumsum())
    esd = traja.expected_sq_displacement(traja.TrajaDataFrame({"x": x, "y": y}), n=6)
    assert 0 <= esd < 1e-10


def test_step_lengths():
    df_copy = df.copy()
    step_lengths = traja.step_lengths(df_copy)
    actual = step_lengths.to_numpy()[:5]
    expected = np.array(
        [np.nan, 1.829_180_85, 1.489_402_04, 2.130_723_72, 2.172_887_24]
    )
    npt.assert_allclose(actual, expected)
    assert len(step_lengths == len(df_copy))


@pytest.mark.parametrize("w", [None, 6])
def test_smooth_sg(w):
    df_copy = df.copy()
    if w == 6:
        with pytest.raises(Exception):
            _ = traja.trajectory.smooth_sg(df_copy, w=w)
    else:
        trj = traja.trajectory.smooth_sg(df_copy, w=w)
        actual = trj.to_numpy()[:5]
        if w is None:  # 5 with default settings
            expected = np.array(
                [
                    [0.014_535_17, 0.041_638_09, 0.0],
                    [1.104_465_06, 1.245_626_99, 0.02],
                    [1.949_047_82, 2.977_072_25, 0.04],
                    [1.557_970_03, 4.739_519_81, 0.06],
                    [0.195_517, 5.519_674_6, 0.08],
                ]
            )
            npt.assert_allclose(actual, expected)
        else:
            raise Exception(f"Not tested w=={w}")
        assert trj.shape == df_copy.shape


@pytest.mark.parametrize("lag", [1, 2])
def test_calc_angle(lag):
    df_copy = df.copy()
    angles = traja.calc_angle(df_copy, lag=lag)
    actual = angles.to_numpy()
    if lag == 1:
        expected = np.array(
            [
                np.nan,
                50.536_377_13,
                62.000_036_72,
                89.961_185_41,
                25.764_324_08,
                27.737_271_33,
                0.259_677_63,
                26.958_350_61,
                22.622_286,
                19.665_283_71,
                31.428_064_33,
                35.554_608_67,
                77.216_475_78,
                80.981_399_37,
                77.495_666_91,
                64.779_921_95,
                55.220_856_61,
                12.418_644_03,
                18.295_995_36,
                9.327_266_35,
            ]
        )
    elif lag == 2:
        expected = np.array(
            [
                np.nan,
                np.nan,
                55.679_398_79,
                78.552_154_19,
                57.510_652_27,
                1.318_153_96,
                11.741_160_75,
                10.869_226_84,
                24.615_298_57,
                21.161_131_62,
                26.022_239_16,
                33.485_645_28,
                55.060_685_9,
                88.237_494_22,
                79.351_771_4,
                71.545_102_77,
                59.557_726_58,
                33.248_128_63,
                15.505_016_09,
                13.817_221_74,
            ]
        )

    npt.assert_allclose(actual, expected)


def test_traj_from_coords():
    df_copy = df.copy()
    coords = df_copy.traja.xy
    trj = traja.traj_from_coords(coords, fps=50)
    assert "dt" in trj
    assert_series_equal(trj.x, df_copy.x)
    assert_series_equal(trj.y, df_copy.y)
    assert_series_equal(trj.time, df_copy.time)


@pytest.mark.parametrize("method", ["dtw", "hausdorff"])
def test_distance(method):
    df_copy = df.copy()
    rotated = traja.trajectory.rotate(df_copy, 10).traja.xy[:10]
    _ = traja.distance_between(rotated, df_copy.traja.xy, method=method)


@pytest.mark.parametrize("method", ["dtw", "hausdorff"])
def test_distance_ignores_other_columns(method):
    later = df.copy()
    later["time"] += 100
    later["ID"] = "mouse"
    assert traja.distance_between(df, later, method=method) == 0


@pytest.mark.parametrize("ndarray_type", [True, False])
def test_grid_coords1D(ndarray_type):
    df_copy = df.copy()
    xlim, ylim = traja.trajectory._get_xylim(df_copy)
    bins = traja.trajectory._bins_to_tuple(df_copy, None)
    grid_indices = traja.grid_coordinates(df_copy, bins=bins, xlim=xlim, ylim=ylim)
    if ndarray_type:
        grid_indices = grid_indices.values
    grid_indices1D = traja._grid_coords1D(grid_indices)
    assert isinstance(grid_indices1D, np.ndarray)


def test_to_shapely():
    df_copy = df.copy()
    actual = traja.to_shapely(df_copy).bounds
    expected = (
        -13.699_062_135_959_585,
        -10.144_216_927_960_029,
        1.861_836_800_674_031_3,
        5.802_456_768_595_229,
    )
    npt.assert_allclose(actual, expected, rtol=1e-1)


def test_transition_matrix():
    df_copy = df.copy()
    grid_indices = traja.grid_coordinates(df_copy)
    assert grid_indices.shape[1] == 2
    grid_indices1D = traja._grid_coords1D(grid_indices)
    _ = traja.transition_matrix(grid_indices1D)


def test_calc_laterality():
    df_copy = df.copy()
    right_turns, left_turns = traja.calc_laterality(df_copy, dist_thresh=1)
    assert left_turns == 4
    assert right_turns == 0

    # The accessor adds a turn_angle column, which is then used
    df_copy.traja.calc_turn_angle()
    assert traja.calc_laterality(df_copy, dist_thresh=1) == (right_turns, left_turns)


def test_calc_flow_angles():
    df_copy = df.copy()
    grid_indices = traja.grid_coordinates(df_copy)
    U, V = traja.calc_flow_angles(grid_indices.values)
    actual = U.sum()
    expected = -2.707_106_781_186_548_3
    npt.assert_allclose(actual, expected)


def test_calc_flow_angles_directions():
    """U and V point along the step for all eight neighbouring cells."""
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == dy == 0:
                continue
            # The last step goes from cell (3, 3) to a neighbour
            grid_indices = np.array([[5, 5], [3, 3], [3 + dx, 3 + dy]])
            U, V = traja.calc_flow_angles(grid_indices)
            expected = np.array([dx, dy]) / np.hypot(dx, dy)
            npt.assert_allclose([U[2, 2], V[2, 2]], expected, atol=1e-12)


def test_resample_time():
    df_copy = df.copy()
    trj = traja.resample_time(df_copy, "3s")
    assert isinstance(trj, traja.TrajaDataFrame)


def test_transitions():
    df_copy = df.copy()
    transitions = traja.transitions(df_copy)
    assert isinstance(transitions, np.ndarray)

    # Check when bins set
    bins = traja._bins_to_tuple(df_copy, bins=None)
    xmin = df_copy.x.min()
    xmax = df_copy.x.max()
    ymin = df_copy.y.min()
    ymax = df_copy.y.max()
    xbins = np.linspace(xmin, xmax, bins[0])
    ybins = np.linspace(ymin, ymax, bins[1])
    xbin = np.digitize(df_copy.x, xbins)
    ybin = np.digitize(df_copy.y, ybins)

    df_copy.set("xbin", xbin)
    df_copy.set("ybin", ybin)
    transitions = traja.transitions(df_copy)
    assert isinstance(transitions, np.ndarray)


def test_grid_coordinates():
    df_copy = df.copy()
    grid_indices = traja.trajectory.grid_coordinates(df_copy)
    assert "xbin" in grid_indices
    assert "ybin" in grid_indices
    actual = grid_indices.xbin.mean()
    npt.assert_allclose(actual, 3.95)

    actual = grid_indices[:10].to_numpy()
    expected = np.array(
        [[8, 6], [9, 7], [9, 8], [9, 9], [8, 9], [7, 9], [6, 9], [5, 8], [3, 8], [2, 8]]
    )
    npt.assert_equal(actual, expected)


def test_generate():
    df = traja.generate(n=20)
    actual = df.traja.xy[:3]
    expected = np.array(
        [[0.0, 0.0], [1.162_605_74, 1.412_179_34], [1.861_836_8, 2.727_243_73]]
    )
    npt.assert_allclose(actual, expected, rtol=1e-1)


@pytest.mark.parametrize("frame", [traja.TrajaDataFrame, pd.DataFrame])
def test_rotate(frame):
    square = frame({"x": [100.0, 110, 110, 100], "y": [200.0, 200, 210, 210]})
    # Half a turn around the middle swaps opposite corners
    rotated = traja.rotate(square, np.pi)
    npt.assert_allclose(rotated.traja.xy, square.traja.xy[[2, 3, 0, 1]])


def test_rotate_origin():
    trj = traja.TrajaDataFrame({"x": [1.0, 2], "y": [0.0, 0]})
    rotated = traja.rotate(trj, np.pi / 2, origin=(0, 0))
    npt.assert_allclose(rotated.traja.xy, [[0, -1], [0, -2]], atol=1e-12)


def test_rotate_missing_point():
    df_copy = df.copy()
    expected = traja.rotate(df_copy, 10).traja.xy
    df_copy.loc[5, ["x", "y"]] = np.nan
    expected[5] = np.nan
    npt.assert_allclose(traja.rotate(df_copy, 10).traja.xy, expected)


def test_rediscretize_points():
    df_copy = df.copy()
    actual = traja.rediscretize_points(df_copy, R=0.1)[:10].to_numpy()
    expected = np.array(
        [
            [0.0, 0.0],
            [0.063_558_82, 0.077_202_83],
            [0.127_117_64, 0.154_405_65],
            [0.190_676_46, 0.231_608_48],
            [0.254_235_27, 0.308_811_31],
            [0.317_794_09, 0.386_014_14],
            [0.381_352_91, 0.463_216_96],
            [0.444_911_73, 0.540_419_79],
            [0.508_470_55, 0.617_622_62],
            [0.572_029_37, 0.694_825_45],
        ]
    )

    npt.assert_allclose(actual, expected, rtol=1e-1)


def test_calc_turn_angle():
    df_copy = df.copy()
    actual = traja.trajectory.calc_turn_angle(df_copy).values[:10]
    npt.assert_allclose(
        actual,
        np.array(
            [
                np.nan,
                np.nan,
                11.463_659_59,
                28.038_777_87,
                64.196_861_33,
                53.501_595_42,
                -27.996_948_96,
                27.218_028_24,
                -4.336_064_62,
                -2.957_002_29,
            ]
        ),
        rtol=1e-1,
    )


def test_calc_displacement():
    df_copy = df.copy()
    displacement = traja.calc_displacement(df_copy)
    actual = displacement.values[:10]
    expected = np.array(
        [
            np.nan,
            1.829_180_85,
            1.489_402_04,
            2.130_723_72,
            2.172_887_24,
            1.851_567,
            2.453_950_92,
            1.709_126_87,
            2.009_151_7,
            1.962_563_23,
        ]
    )

    npt.assert_allclose(actual, expected, rtol=1e-1)


def test_calc_derivatives():
    df_copy = df.copy()
    derivs = traja.calc_derivatives(df_copy)
    assert "displacement" in derivs
    assert "displacement_time" in derivs
    actual = derivs.to_numpy()[:10]
    expected = np.array(
        [
            [np.nan, 0.0],
            [1.829_180_85, 0.02],
            [1.489_402_04, 0.04],
            [2.130_723_72, 0.06],
            [2.172_887_24, 0.08],
            [1.851_567, 0.1],
            [2.453_950_92, 0.12],
            [1.709_126_87, 0.14],
            [2.009_151_7, 0.16],
            [1.962_563_23, 0.18],
        ]
    )

    npt.assert_allclose(actual, expected, rtol=1e-1)


def test_calc_heading():
    df_copy = df.copy()
    actual = traja.calc_heading(df_copy)[:10].values
    expected = np.array(
        [
            np.nan,
            50.536_377_13,
            62.000_036_72,
            90.038_814_59,
            154.235_675_92,
            -152.262_728_67,
            179.740_322_37,
            -153.041_649_39,
            -157.377_714,
            -160.334_716_29,
        ]
    )

    npt.assert_allclose(actual, expected, rtol=1e-1)


def test_get_derivatives():
    df_copy = df.copy()
    actual = traja.get_derivatives(df_copy)[:10].to_numpy()
    expected = np.array(
        [
            [np.nan, 0.000_000_00e00, np.nan, np.nan, np.nan, np.nan],
            [
                1.829_180_85e00,
                2.000_000_00e-02,
                9.145_904_26e01,
                2.000_000_00e-02,
                np.nan,
                np.nan,
            ],
            [
                1.489_402_04e00,
                4.000_000_00e-02,
                7.447_010_18e01,
                4.000_000_00e-02,
                -8.494_470_38e02,
                4.000_000_00e-02,
            ],
            [
                2.130_723_72e00,
                6.000_000_00e-02,
                1.065_361_86e02,
                6.000_000_00e-02,
                1.603_304_21e03,
                6.000_000_00e-02,
            ],
            [
                2.172_887_24e00,
                8.000_000_00e-02,
                1.086_443_62e02,
                8.000_000_00e-02,
                1.054_088_02e02,
                8.000_000_00e-02,
            ],
            [
                1.851_567_00e00,
                1.000_000_00e-01,
                9.257_834_98e01,
                1.000_000_00e-01,
                -8.033_006_10e02,
                1.000_000_00e-01,
            ],
            [
                2.453_950_92e00,
                1.200_000_00e-01,
                1.226_975_46e02,
                1.200_000_00e-01,
                1.505_959_82e03,
                1.200_000_00e-01,
            ],
            [
                1.709_126_87e00,
                1.400_000_00e-01,
                8.545_634_33e01,
                1.400_000_00e-01,
                -1.862_060_15e03,
                1.400_000_00e-01,
            ],
            [
                2.009_151_70e00,
                1.600_000_00e-01,
                1.004_575_85e02,
                1.600_000_00e-01,
                7.500_620_96e02,
                1.600_000_00e-01,
            ],
            [
                1.962_563_23e00,
                1.800_000_00e-01,
                9.812_816_15e01,
                1.800_000_00e-01,
                -1.164_711_84e02,
                1.800_000_00e-01,
            ],
        ]
    )

    npt.assert_allclose(actual, expected, rtol=1e-1)


def test_coords_to_flow():
    df_copy = df.copy()
    grid_flow = traja.coords_to_flow(df_copy)[:10]
    actual = grid_flow[0]
    expected = np.array(
        [
            [
                -13.699_062_14,
                -11.970_073_37,
                -10.241_084_59,
                -8.512_095_82,
                -6.783_107_05,
                -5.054_118_28,
                -3.325_129_51,
                -1.596_140_74,
                0.132_848_03,
                1.861_836_8,
            ],
            [
                -13.699_062_14,
                -11.970_073_37,
                -10.241_084_59,
                -8.512_095_82,
                -6.783_107_05,
                -5.054_118_28,
                -3.325_129_51,
                -1.596_140_74,
                0.132_848_03,
                1.861_836_8,
            ],
            [
                -13.699_062_14,
                -11.970_073_37,
                -10.241_084_59,
                -8.512_095_82,
                -6.783_107_05,
                -5.054_118_28,
                -3.325_129_51,
                -1.596_140_74,
                0.132_848_03,
                1.861_836_8,
            ],
            [
                -13.699_062_14,
                -11.970_073_37,
                -10.241_084_59,
                -8.512_095_82,
                -6.783_107_05,
                -5.054_118_28,
                -3.325_129_51,
                -1.596_140_74,
                0.132_848_03,
                1.861_836_8,
            ],
            [
                -13.699_062_14,
                -11.970_073_37,
                -10.241_084_59,
                -8.512_095_82,
                -6.783_107_05,
                -5.054_118_28,
                -3.325_129_51,
                -1.596_140_74,
                0.132_848_03,
                1.861_836_8,
            ],
            [
                -13.699_062_14,
                -11.970_073_37,
                -10.241_084_59,
                -8.512_095_82,
                -6.783_107_05,
                -5.054_118_28,
                -3.325_129_51,
                -1.596_140_74,
                0.132_848_03,
                1.861_836_8,
            ],
            [
                -13.699_062_14,
                -11.970_073_37,
                -10.241_084_59,
                -8.512_095_82,
                -6.783_107_05,
                -5.054_118_28,
                -3.325_129_51,
                -1.596_140_74,
                0.132_848_03,
                1.861_836_8,
            ],
            [
                -13.699_062_14,
                -11.970_073_37,
                -10.241_084_59,
                -8.512_095_82,
                -6.783_107_05,
                -5.054_118_28,
                -3.325_129_51,
                -1.596_140_74,
                0.132_848_03,
                1.861_836_8,
            ],
            [
                -13.699_062_14,
                -11.970_073_37,
                -10.241_084_59,
                -8.512_095_82,
                -6.783_107_05,
                -5.054_118_28,
                -3.325_129_51,
                -1.596_140_74,
                0.132_848_03,
                1.861_836_8,
            ],
            [
                -13.699_062_14,
                -11.970_073_37,
                -10.241_084_59,
                -8.512_095_82,
                -6.783_107_05,
                -5.054_118_28,
                -3.325_129_51,
                -1.596_140_74,
                0.132_848_03,
                1.861_836_8,
            ],
        ]
    )

    npt.assert_allclose(actual, expected, rtol=1e-1)


def test_from_xy():
    df_copy = df.copy()
    expected = traja.from_xy(df_copy.traja.xy).values
    actual = df_copy.traja.xy
    npt.assert_allclose(expected, actual)


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_speed_datetime_units(unit):
    """Speed is per second whatever the resolution of the time column."""
    time = pd.Series(pd.date_range("2020-01-01", periods=4, freq="2s"))
    trj = traja.TrajaDataFrame(
        {"x": [0.0, 1.0, 2.0, 3.0], "y": 0.0, "time": time.astype(f"datetime64[{unit}]")}
    )
    derivs = traja.get_derivatives(trj)
    npt.assert_allclose(derivs.displacement_time, [0, 2, 4, 6])
    npt.assert_allclose(derivs.speed[1:], 0.5)


def _times(kind, seconds):
    if kind == "datetime":
        return pd.Timestamp("2020-01-01") + pd.to_timedelta(seconds, unit="s")
    return pd.to_timedelta(seconds, unit="s")


@pytest.mark.parametrize("kind", ["datetime", "timedelta"])
@pytest.mark.parametrize("as_index", [True, False])
def test_derivatives_time_types(kind, as_index):
    seconds = [0, 1, 2, 4]
    trj = traja.TrajaDataFrame({"x": [0.0, 1.0, 3.0, 9.0], "y": 0.0})
    expected = traja.get_derivatives(trj.assign(time=[float(s) for s in seconds]))
    if as_index:
        trj.index = _times(kind, seconds)
    else:
        trj["time"] = _times(kind, seconds)
    actual = traja.get_derivatives(trj)
    npt.assert_allclose(actual.speed, [np.nan, 1, 2, 3])
    npt.assert_allclose(actual.values, expected.values)


def test_derivatives_duplicate_index():
    trj = traja.TrajaDataFrame({"x": [0.0, 1.0, 2.0, 3.0], "y": 0.0})
    trj.index = _times("datetime", [0, 1, 1, 2])
    derivs = traja.get_derivatives(trj)
    npt.assert_allclose(derivs.speed, [np.nan, 1, np.nan, 1])


@pytest.mark.parametrize("kind", ["datetime", "timedelta"])
@pytest.mark.parametrize("as_index", [True, False])
@pytest.mark.parametrize("step", ["500ms", "500L"])
def test_resample_time_types(kind, as_index, step):
    trj = traja.TrajaDataFrame({"x": np.arange(6.0), "y": np.arange(6.0)})
    times = _times(kind, range(6))
    if as_index:
        trj.index = times
    else:
        trj["time"] = times
    before = trj.copy()
    resampled = traja.resample_time(trj, step)
    npt.assert_allclose(resampled.x, np.arange(0, 5.5, 0.5), atol=1e-6)
    assert resampled.index.dtype.kind == times.dtype.kind
    pd.testing.assert_frame_equal(trj, before)


def test_resample_time_duplicates():
    trj = traja.TrajaDataFrame({"x": np.arange(5.0), "y": np.arange(5.0)})
    trj.index = _times("datetime", [0, 1, 1, 2, 3])
    resampled = traja.resample_time(trj, "1s")
    npt.assert_allclose(resampled.x, [0, 1, 3, 4])


def test_resample_time_invalid_unit():
    with pytest.raises(ValueError, match="(?i)invalid frequency"):
        traja.resample_time(df.copy(), "3parsecs")


def test_rediscretize_time_index():
    trj = traja.TrajaDataFrame({"x": np.arange(5.0), "y": 0.0})
    trj.index = _times("datetime", range(5))
    output = traja.trajectory._rediscretize_points(trj, R=1, time_out=True)
    assert output["time"] == list(trj.index)


def test_from_xy_dataframe():
    df_copy = df.copy()
    actual = traja.from_xy(df_copy)
    assert isinstance(actual, traja.TrajaDataFrame)
    assert list(actual.columns) == ["x", "y"]
    npt.assert_allclose(actual.values, df_copy.traja.xy)


def test_calc_convex_hull():
    df_copy = df.copy()
    expected = np.array(
        [
            [-4.86747278, -10.14421693],
            [1.8618368, 2.72724373],
            [1.86039336, 4.85796696],
            [-0.09648629, 5.80245677],
            [-4.1892174, 4.95182617],
            [-9.41528913, 2.74372589],
            [-11.38346284, 1.54102389],
            [-13.249669, 0.20718649],
            [-13.69906214, -1.7734609],
            [-13.37369615, -3.8234334],
            [-12.97911277, -5.60264725],
            [-12.29572211, -7.05360631],
            [-11.19458371, -8.63916811],
            [-7.07832674, -9.78109529],
            [-4.86747278, -10.14421693],
        ]
    )
    actual = df_copy.convex_hull
    npt.assert_allclose(expected, actual)


# ============================================================================
# Deep Learning Features Tests
# ============================================================================


def test_train_test_split():
    """Test train/val/test split for deep learning."""
    # Create multiple trajectories
    trajectories = [traja.generate(n=50) for _ in range(30)]

    train, val, test = traja.trajectory.train_test_split(
        trajectories,
        train_size=0.7,
        val_size=0.15,
        test_size=0.15,
        shuffle=True,
        random_state=42
    )

    assert len(train) == 21  # 70% of 30
    assert len(val) == 4  # 15% of 30
    assert len(test) == 5  # 15% of 30 (rounded)
    assert len(train) + len(val) + len(test) == 30


def test_train_test_split_no_shuffle():
    """Test split without shuffling."""
    trajectories = [traja.generate(n=50) for _ in range(20)]

    train, val, test = traja.trajectory.train_test_split(
        trajectories,
        train_size=0.7,
        val_size=0.15,
        test_size=0.15,
        shuffle=False
    )

    assert len(train) == 14
    assert len(val) == 3
    assert len(test) == 3


def test_train_test_split_invalid_sizes():
    """Test that invalid sizes raise ValueError."""
    trajectories = [traja.generate(n=50) for _ in range(10)]

    with pytest.raises(ValueError):
        traja.trajectory.train_test_split(
            trajectories,
            train_size=0.5,
            val_size=0.3,
            test_size=0.3  # Sum > 1.0
        )


def test_train_test_split_invalid_input():
    """Test that non-list input raises TypeError."""
    with pytest.raises(TypeError):
        traja.trajectory.train_test_split(
            df,  # Not a list
            train_size=0.7,
            val_size=0.15,
            test_size=0.15
        )


def test_latlon_to_xy():
    """Test GPS to local coordinate conversion."""
    # NYC area coordinates
    lat = np.array([40.7128, 40.7228, 40.7328])
    lon = np.array([-74.0060, -74.0000, -73.9940])

    x, y = traja.trajectory.latlon_to_xy(lat, lon)

    assert isinstance(x, np.ndarray)
    assert isinstance(y, np.ndarray)
    assert len(x) == len(lat)
    assert len(y) == len(lon)

    # First point should be origin (0, 0)
    assert abs(x[0]) < 1.0
    assert abs(y[0]) < 1.0

    # Y should increase (moving north)
    assert y[1] > y[0]
    assert y[2] > y[1]

    # X should increase (moving east)
    assert x[1] > x[0]
    assert x[2] > x[1]


def test_latlon_to_xy_custom_origin():
    """Test GPS conversion with custom origin."""
    lat = np.array([40.7128, 40.7228, 40.7328])
    lon = np.array([-74.0060, -74.0000, -73.9940])

    origin = (40.7200, -74.0030)
    x, y = traja.trajectory.latlon_to_xy(lat, lon, origin=origin)

    assert isinstance(x, np.ndarray)
    assert isinstance(y, np.ndarray)
    assert len(x) == len(lat)


def test_from_latlon():
    """Test creating TrajaDataFrame from GPS coordinates."""
    lat = np.array([40.7128, 40.7228, 40.7328, 40.7428])
    lon = np.array([-74.0060, -74.0000, -73.9940, -73.9880])

    traj = traja.from_latlon(lat, lon)

    assert isinstance(traj, traja.TrajaDataFrame)
    assert len(traj) == len(lat)
    assert 'x' in traj.columns
    assert 'y' in traj.columns
    assert 'lat' in traj.columns
    assert 'lon' in traj.columns

    # Check that original GPS coordinates are preserved
    npt.assert_allclose(traj['lat'].values, lat)
    npt.assert_allclose(traj['lon'].values, lon)


def test_batch_process():
    """Test parallel batch processing."""
    trajectories = [traja.generate(n=50) for _ in range(10)]

    # Define a simple function to apply
    def normalize_func(traj):
        return traj.traja.normalize_trajectory()

    # Process with batch_process
    results = traja.trajectory.batch_process(
        trajectories,
        normalize_func,
        n_jobs=2
    )

    assert len(results) == len(trajectories)
    assert all(isinstance(r, traja.TrajaDataFrame) for r in results)

    # Check that normalization worked
    for result in results:
        assert abs(result.x.mean()) < 1e-10
        assert abs(result.y.mean()) < 1e-10


def test_batch_process_with_kwargs():
    """Test batch processing with keyword arguments."""
    trajectories = [traja.generate(n=100) for _ in range(5)]

    def truncate_func(traj, target_length=50):
        return traj.traja.truncate_trajectory(target_length, mode='end')

    results = traja.trajectory.batch_process(
        trajectories,
        truncate_func,
        n_jobs=1,
        target_length=50
    )

    assert all(len(r) == 50 for r in results)


def path(**columns):
    """Return an irregular path, with extra columns."""
    x = [0.0, 1, 3, 4, 4, 6, 7, 9]
    y = [0.0, 1, 1, 3, 4, 4, 2, 3]
    return traja.TrajaDataFrame({"x": x, "y": y, **columns})


def test_path_metrics_match_trajr():
    # Reference values from TrajStraightness, TrajSinuosity2, TrajEmax and
    # TrajDirectionalChange of the R package trajr
    trj = path(time=[0, 1, 2, 4, 5, 6, 8, 9])
    npt.assert_allclose(traja.straightness(trj), 0.7229485713)
    npt.assert_allclose(traja.sinuosity(trj), 0.925513057)
    npt.assert_allclose(traja.emax(trj), 0.7123097886)
    npt.assert_allclose(traja.emax(trj, spatial=True), 1.3353180617)
    change = traja.directional_change(trj)
    npt.assert_allclose([change.mean(), change.std()], [24.7741638235, 12.0110513723])
    assert change.isna().tolist() == [True, True] + [False] * 6
    assert list(trj.columns) == ["x", "y", "time"]


def test_path_metrics_straight_line():
    trj = traja.TrajaDataFrame({"x": np.arange(5.0), "y": np.zeros(5)})
    assert traja.straightness(trj) == 1
    assert traja.sinuosity(trj) == 0
    assert traja.emax(trj) == np.inf


def test_path_metrics_ignore_pauses_and_stored_angles():
    trj = path()
    paused = trj.loc[[0, 1, 1, 2, 3, 3, 3, 4, 5, 6, 7]].reset_index(drop=True)
    stale = path(heading=1.0, angle=2.0, displacement=3.0)
    for func in (traja.straightness, traja.sinuosity, traja.emax):
        npt.assert_allclose(func(paused), func(trj))
        npt.assert_allclose(func(stale), func(trj))


def test_directional_change_across_pause():
    # Turns by 90 degrees after waiting for 2 seconds
    trj = traja.TrajaDataFrame(
        {"x": [0, 1, 1, 1, 1], "y": [0, 0, 0, 0, 1], "time": [0, 1, 2, 3, 4]}
    )
    npt.assert_allclose(
        traja.directional_change(trj), [np.nan, np.nan, np.nan, np.nan, 90 / 4]
    )
    with pytest.raises(ValueError, match="time"):
        traja.directional_change(trj[["x", "y"]])


def test_path_metrics_missing_points():
    trj = path()
    trj.loc[[0, 4], "x"] = np.nan
    # The path goes from point 1 to 7 and skips point 4
    length = 2 + 5**0.5 + 5**0.5 + 5**0.5 + 5**0.5
    npt.assert_allclose(traja.straightness(trj), 68**0.5 / length)
    assert np.isfinite([traja.sinuosity(trj), traja.emax(trj)]).all()


def test_mean_squared_displacement():
    straight = traja.TrajaDataFrame({"x": 3.0 * np.arange(20), "y": 4.0 * np.arange(20)})
    msd = traja.mean_squared_displacement(straight)
    assert msd.index.tolist() == [1, 2, 3, 4, 5]
    npt.assert_allclose(msd, 25 * msd.index.to_numpy() ** 2)
    straight.loc[3, "x"] = np.nan
    npt.assert_allclose(traja.mean_squared_displacement(straight), msd)
    straight["z"] = 12.0 * np.arange(20)
    npt.assert_allclose(traja.mean_squared_displacement(straight, max_lag=1), [169])
    assert len(traja.mean_squared_displacement(straight, max_lag=100)) == 19
    with pytest.raises(ValueError, match="max_lag"):
        traja.mean_squared_displacement(straight, max_lag=0)


@pytest.mark.parametrize("kind", ["float", "datetime", "timezone", "timedelta", "index"])
def test_metrics_time(kind):
    seconds = np.array([0, 1, 2, 4, 5, 6, 8, 9])
    start = pd.Timestamp("2020-01-01", tz="UTC" if kind == "timezone" else None)
    if kind == "float":
        trj = path(time=seconds)
    elif kind == "timedelta":
        trj = path(time=pd.to_timedelta(seconds, unit="s"))
    elif kind == "index":
        trj = path().set_index(start + pd.to_timedelta(seconds, unit="s"))
    else:
        trj = path(time=start + pd.to_timedelta(seconds, unit="s"))
    row = traja.metrics(trj).iloc[0]
    speeds = np.array([2**0.5, 2, 5**0.5 / 2, 1, 2, 5**0.5 / 2, 5**0.5])
    assert row["n_points"] == 8
    npt.assert_allclose(row["duration"], 9)
    npt.assert_allclose(row["distance"], 90**0.5)
    npt.assert_allclose(row["length"], traja.length(trj))
    npt.assert_allclose([row["mean_speed"], row["max_speed"]], [speeds.mean(), 5**0.5])
    npt.assert_allclose(row["mean_directional_change"], 24.7741638235)
    npt.assert_allclose(row["sd_directional_change"], 12.0110513723)


def test_metrics_by_id():
    first, second = path(time=np.arange(8)), path(time=np.arange(8) * 2)
    both = pd.concat([second.assign(animal="b"), first.assign(animal="a")])
    result = traja.metrics(both, id_col="animal")
    assert result.index.tolist() == ["b", "a"] and result.index.name == "animal"
    expected = pd.concat([traja.metrics(second), traja.metrics(first)])
    npt.assert_allclose(result.to_numpy(float), expected.to_numpy(float))
    pd.testing.assert_frame_equal(both.traja.metrics(id_col="animal"), result)
    collection = traja.TrajaCollection({"b": second.copy(), "a": first.copy()})
    npt.assert_allclose(collection.metrics().to_numpy(float), result.to_numpy(float))
    collection = traja.TrajaCollection(both, id_col="animal")
    npt.assert_allclose(collection.metrics().to_numpy(float), result.to_numpy(float))
    with pytest.raises(ValueError, match="No column"):
        traja.metrics(both, id_col="missing")


@pytest.mark.parametrize("n", [0, 1, 2])
def test_metrics_short(n):
    row = path(time=np.arange(8)).iloc[:n].traja.metrics().iloc[0]
    assert row["n_points"] == n
    assert np.isnan(row[["sinuosity", "emax", "mean_directional_change"]].astype(float)).all()
    if n == 2:
        npt.assert_allclose([row["length"], row["straightness"]], [2**0.5, 1])


def test_metrics_3d_and_without_time():
    row = path(z=np.arange(8.0)).traja.metrics().iloc[0]
    npt.assert_allclose(row["distance"], (90 + 49) ** 0.5)
    assert 0 < row["straightness"] < 1
    assert np.isnan([row["sinuosity"], row["emax"], row["duration"], row["mean_speed"]]).all()
    with pytest.raises(ValueError, match="2D"):
        traja.sinuosity(path(z=0.0))
