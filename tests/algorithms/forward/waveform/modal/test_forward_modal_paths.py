"""The grounds' Rayleigh waves as the modal generator reads them
(algorithms.forward.waveform.modal.paths): the phase and group velocities of a column's modes, kept
in a cache, and the slowness along a path of a line."""

import json
from collections.abc import Iterator

import numpy as np
import pytest
import sigpipe_core
from data_folder import DATA
from layered_grounds import layered, layers_of, ratio_column, varying

from sigpipe.algorithms.forward.dispersion.seismic import (
    mode_velocities,
    vertical_force_excitations,
)
from sigpipe.algorithms.forward.waveform.modal import paths
from sigpipe.algorithms.forward.waveform.modal.paths import (
    GRID_FREQUENCIES_HZ,
    change_span,
    excitations,
    excitations_along,
    group_velocities,
    lattice,
    path_slowness,
    phase_velocities,
    slowness_along,
)
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.grounds.ground import LateralChange, LineGround
from sigpipe.objects.grounds.velocity_model import VelocityModel

# Soft soil 4 m thick over a stiff half-space: its mode 1 begins near 10 Hz. DEEP_SOIL is twice as
# deep (mode 1 near 5 Hz), STIFF_SOIL a stiffer one of the same layers.
SOIL = layered(
    thicknesses_m=(4.0, 10.0),
    shear_velocities_m_per_s=(150.0, 600.0),
    compressional_velocities_m_per_s=(400.0, 1_400.0),
    densities_kg_per_m3=(1_700.0, 2_000.0),
)
DEEP_SOIL = layered(
    (8.0, 10.0),
    SOIL.shear_velocities_m_per_s,
    SOIL.compressional_velocities_m_per_s,
    SOIL.densities_kg_per_m3,
)
STIFF_SOIL = layered(
    thicknesses_m=(4.0, 10.0),
    shear_velocities_m_per_s=(250.0, 900.0),
    compressional_velocities_m_per_s=(600.0, 2_000.0),
    densities_kg_per_m3=(1_800.0, 2_100.0),
)
HALF_SPACE = layered(
    thicknesses_m=(10.0, 10.0),
    shear_velocities_m_per_s=(300.0, 300.0),
    compressional_velocities_m_per_s=(600.0, 600.0),
    densities_kg_per_m3=(1_800.0, 1_800.0),
)
# A stiff crust over a soft layer: at 100 Hz the soft layer's first modes lie at 143.83, 146.43
# and 151.10 m/s, closer than the 5 m/s steps sigpipe-core's root search takes by default.
CRUST_OVER_SOFT = layered(
    thicknesses_m=(1.8, 7.0, 1_000.0),
    shear_velocities_m_per_s=(370.0, 143.0, 890.0),
    compressional_velocities_m_per_s=(740.0, 286.0, 1_780.0),
    densities_kg_per_m3=(1_900.0, 1_700.0, 2_000.0),
)
# A crust faster than the half-space under it: the core's mode 1 and mode 2 run at or above the
# half-space's Vs at some frequencies (surf96's continuation past it, not waves trapped near the
# surface), which the synthetic modes drop.
FAST_CRUST = layered(
    thicknesses_m=(1.0, 4.0, 10.0),
    shear_velocities_m_per_s=(600.0, 150.0, 400.0),
    compressional_velocities_m_per_s=(1_200.0, 300.0, 800.0),
    densities_kg_per_m3=(1_900.0, 1_700.0, 1_900.0),
)
FREQUENCIES_HZ = np.linspace(5.0, 60.0, 12)


CROWDED = DATA / "crowded_grounds.json"


def line_121_grounds() -> list[VelocityModel]:
    """The crowded fixture's grounds of step 0's line 121."""
    return [
        layered(
            entry["thicknesses"],
            entry["shear_velocities"],
            entry["compressional_velocities"],
            entry["densities"],
        )
        for entry in json.loads(CROWDED.read_text(encoding="utf-8"))
        if entry["line"] == 121
    ]


def cores_count(ground: VelocityModel, max_mode: int, frequencies_hz: np.ndarray) -> np.ndarray:
    """The core's count of `ground`'s Rayleigh modes 0 to `max_mode` at `frequencies_hz` (m/s; a row
    a mode)."""
    assert ground.densities_kg_per_m3 is not None  # the tests' grounds hold theirs
    return sigpipe_core.mode_curves(
        1.0 / frequencies_hz,
        ground.thicknesses_m,
        ground.compressional_velocities_m_per_s,
        ground.shear_velocities_m_per_s,
        ground.densities_kg_per_m3,
        max_mode,
        wave_type="rayleigh",
        velocity_type="phase",
    )


@pytest.fixture(autouse=True)
def fresh_curves() -> Iterator[None]:
    """Start every test with no curve kept: a test that patches sigpipe-core must not be given a
    curve that another computed with the real one."""
    paths.cache_clear()
    yield
    paths.cache_clear()


def metres(length_m: float) -> list[float]:
    """The positions a metre apart along a line `length_m` long, from its start to its end."""
    return [*np.arange(0.0, length_m, 1.0).tolist(), length_m]


def has_mode_0(ground: VelocityModel) -> bool:
    return bool(np.isfinite(phase_velocities(ground, 0, GRID_FREQUENCIES_HZ)).all())


def test_half_space_mode_0_is_the_rayleigh_velocity() -> None:
    velocities_m_per_s = phase_velocities(HALF_SPACE, 0, np.linspace(5, 80, 40))
    assert np.allclose(
        velocities_m_per_s, 0.9325 * 300.0, rtol=0.01
    )  # vp/vs = 2: Poisson's ratio 1/3


def test_a_half_space_alone_is_a_column_too() -> None:
    alone = layered((0.0,), (300.0,), (600.0,), (1_800.0,))
    # Each root is found within the core's TOLERANCE of the true one, so the two within twice it.
    np.testing.assert_allclose(
        phase_velocities(alone, 0, FREQUENCIES_HZ),
        phase_velocities(HALF_SPACE, 0, FREQUENCIES_HZ),
        rtol=2 * sigpipe_core.TOLERANCE,
    )


def test_mode_0_spans_top_layer_to_half_space() -> None:
    velocities_m_per_s = phase_velocities(SOIL, 0, np.array([2.0, 100.0]))
    assert (
        velocities_m_per_s[1] == pytest.approx(0.92 * 150.0, rel=0.04)
        and velocities_m_per_s[0] > 0.75 * 600.0
    )


def test_higher_mode_missing_below_its_cut_off_is_nan() -> None:
    velocities_m_per_s = phase_velocities(SOIL, 1, np.linspace(1, 100, 100))
    assert np.isnan(velocities_m_per_s[0]) and np.isfinite(velocities_m_per_s[-1])
    present = np.isfinite(velocities_m_per_s)
    assert np.all(np.diff(present.astype(int)) >= 0)  # the mode is missing at the low end only


def test_phase_velocities_are_those_of_sigpipes_forward_model() -> None:
    # sigpipe's Rayleigh waves' phase velocities of the column's own columns, below the
    # half-space's Vs.
    ground = ratio_column(
        (3.0, 5.0, 1_000.0),
        (140.0, 260.0, 520.0),
        2.0,
        position=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
    )
    frequencies_hz = np.linspace(2.0, 60.0, 30)
    expected = mode_velocities(
        ground, frequencies_hz, wave_type="rayleigh", velocity_type="phase", mode_count=2
    )
    expected[expected >= 520.0] = np.nan
    for mode in (0, 1):
        assert np.isfinite(expected[mode]).sum() > 10
        np.testing.assert_array_equal(
            phase_velocities(ground, mode, frequencies_hz), expected[mode]
        )


def test_a_soft_layer_that_packs_its_modes_close_keeps_the_slowest_root_as_mode_0() -> None:
    velocities_m_per_s = phase_velocities(CRUST_OVER_SOFT, 0, GRID_FREQUENCIES_HZ)
    # The first roots of the period equation, found by a scan of it at 0.01 m/s.
    np.testing.assert_allclose(
        velocities_m_per_s[np.searchsorted(GRID_FREQUENCIES_HZ, [60.0, 100.0, 120.0])],
        [145.54, 143.83, 143.56],
        atol=0.05,
    )


def test_a_higher_mode_does_not_depend_on_the_highest_frequency_asked() -> None:
    # 8 m of soft soil: its mode 1 and mode 2 begin near 5 and 12 Hz on a grid ending at 60 Hz as on
    # one ending at 120 Hz.
    short_hz = GRID_FREQUENCIES_HZ[GRID_FREQUENCIES_HZ <= 60.0]
    for mode in (1, 2):
        up_to_120 = phase_velocities(DEEP_SOIL, mode, GRID_FREQUENCIES_HZ)[: short_hz.size]
        up_to_60 = phase_velocities(DEEP_SOIL, mode, short_hz)
        assert np.isfinite(up_to_60).sum() > 80
        np.testing.assert_allclose(up_to_120, up_to_60, rtol=0.005)


def test_a_curve_is_computed_once_and_what_a_caller_does_to_it_stays_with_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []
    real = sigpipe_core.mode_curves

    def counting(*args: object, **kwargs: object) -> np.ndarray:
        calls.append(1)
        return real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(sigpipe_core, "mode_curves", counting)
    frequencies_hz = np.linspace(3.0, 70.0, 23)

    first = phase_velocities(SOIL, 0, frequencies_hz)
    first[:] = 0.0
    again = phase_velocities(
        layered(*layers_of(SOIL), position_m=3.0), 0, frequencies_hz.copy()
    )  # equal, elsewhere
    assert len(calls) == 1 and np.all(again > 100.0)

    phase_velocities(SOIL, 0, frequencies_hz[:-1])  # other frequencies: other curves
    assert len(calls) == 2


def test_a_columns_position_does_not_miss_the_cache() -> None:
    phase_velocities(SOIL, 0, FREQUENCIES_HZ)
    phase_velocities(layered(*layers_of(SOIL), position_m=25.0), 1, FREQUENCIES_HZ)

    info = paths.cache_info()
    assert (info.misses, info.hits, info.currsize) == (1, 1, 1)


@pytest.mark.parametrize(
    "ground",
    [pytest.param(FAST_CRUST, id="a crust faster than the half-space")]
    + [
        pytest.param(ground, id=f"line 121 ground {i}")
        for i, ground in enumerate(line_121_grounds())
    ],
)
def test_the_curves_are_the_cores_count(ground: VelocityModel) -> None:
    # The core's count at its own step, below the half-space's Vs; NaN where the core has no
    # root and where its root lies at or above that Vs.
    core = cores_count(ground, 2, GRID_FREQUENCIES_HZ)
    for mode in range(3):
        expected = np.where(core[mode] < ground.shear_velocities_m_per_s[-1], core[mode], np.nan)
        np.testing.assert_allclose(
            phase_velocities(ground, mode, GRID_FREQUENCIES_HZ), expected, rtol=1e-9
        )


def test_no_mode_reaches_the_half_spaces_vs() -> None:
    half_space_shear_velocity_m_per_s = FAST_CRUST.shear_velocities_m_per_s[-1]
    assert (
        cores_count(FAST_CRUST, 3, GRID_FREQUENCIES_HZ) >= half_space_shear_velocity_m_per_s
    ).any()  # the core's continuation
    for mode in range(4):  # mode 3 from a call of its own
        velocities_m_per_s = phase_velocities(FAST_CRUST, mode, GRID_FREQUENCIES_HZ)
        assert (
            not (velocities_m_per_s >= half_space_shear_velocity_m_per_s).any()
            and np.isfinite(velocities_m_per_s).any()
        )


def test_a_mode_above_2_is_the_cores_count_too() -> None:
    core = cores_count(DEEP_SOIL, 3, GRID_FREQUENCIES_HZ)[3]
    assert np.isfinite(core).sum() > 50
    np.testing.assert_allclose(phase_velocities(DEEP_SOIL, 3, GRID_FREQUENCIES_HZ), core, rtol=1e-9)


def test_one_call_gives_a_grounds_three_modes() -> None:
    phase_velocities(SOIL, 0, FREQUENCIES_HZ)
    phase_velocities(SOIL, 1, FREQUENCIES_HZ.copy())
    phase_velocities(SOIL, 2, FREQUENCIES_HZ.copy())
    info = paths.cache_info()
    assert info.misses == 1 and info.hits == 2


def test_the_curves_kept_are_bounded_in_number() -> None:
    assert paths.cache_info().maxsize == 2_048


def test_the_curves_kept_are_keyed_by_a_digest_of_their_frequencies_not_by_them() -> None:
    # The frequencies of a long record are tens of kilobytes: the cache keeps 16 bytes of each,
    # and tells frequencies that differ in a single value apart.
    frequencies_hz = np.linspace(2.0, 120.0, 20_000)
    first = phase_velocities(SOIL, 0, frequencies_hz)
    moved_hz = frequencies_hz.copy()
    moved_hz[7_000] = np.nextafter(moved_hz[7_000], np.inf)
    phase_velocities(SOIL, 0, moved_hz)
    keys = list(paths._curves._kept)  # pyright: ignore[reportPrivateUsage]
    assert len(keys) == 2 and all(len(digest) == 16 for _, digest in keys)
    assert np.array_equal(phase_velocities(SOIL, 0, frequencies_hz.copy()), first)
    info = paths.cache_info()
    assert info.misses == 2 and info.hits == 1


def test_a_ground_whose_fundamental_mode_is_not_found_has_no_curve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def none_found(periods_s: np.ndarray, *args: object, **_kwargs: object) -> np.ndarray:
        max_mode = args[4]
        assert isinstance(max_mode, int)
        return np.full((max_mode + 1, periods_s.size), np.nan)

    monkeypatch.setattr(sigpipe_core, "mode_curves", none_found)
    line = LineGround(
        change=LateralChange.NONE, left=SOIL, right=SOIL, change_start_m=0.0, change_end_m=0.0
    )

    for mode in (0, 1):
        assert np.isnan(phase_velocities(SOIL, mode, FREQUENCIES_HZ)).all()
    assert np.isnan(group_velocities(SOIL, 0, FREQUENCIES_HZ)).all()
    assert np.isnan(path_slowness(line, 0.0, 10.0, 0, FREQUENCIES_HZ)).all()


@pytest.mark.parametrize(
    "frequencies_hz",
    [
        pytest.param(np.array([5.0, 5.0, 10.0]), id="a frequency twice"),
        pytest.param(np.array([10.0, 5.0]), id="decreasing"),
        pytest.param(np.array([0.0, 5.0]), id="0 Hz"),
        pytest.param(np.array([-1.0, 5.0]), id="negative"),
        pytest.param(np.array([np.nan, 5.0]), id="NaN"),
        pytest.param(np.array([[5.0, 10.0], [15.0, 20.0]]), id="two-dimensional"),
    ],
)
def test_frequencies_must_be_positive_and_increasing(frequencies_hz: np.ndarray) -> None:
    with pytest.raises(ValueError, match="frequencies"):
        phase_velocities(SOIL, 0, frequencies_hz)


def test_the_grid_runs_from_1_to_120_hz_by_half_a_hertz() -> None:
    assert (
        GRID_FREQUENCIES_HZ[0] == 1.0
        and GRID_FREQUENCIES_HZ[-1] == 120.0
        and GRID_FREQUENCIES_HZ.size == 239
    )
    np.testing.assert_allclose(np.diff(GRID_FREQUENCIES_HZ), 0.5)
    assert not GRID_FREQUENCIES_HZ.flags.writeable  # one array every module shares


def test_group_velocity_below_phase_velocity_for_normal_dispersion() -> None:
    frequencies_hz = np.linspace(5, 60, 56)
    assert np.all(
        group_velocities(SOIL, 0, frequencies_hz)[5:-5]
        < phase_velocities(SOIL, 0, frequencies_hz)[5:-5]
    )


def test_group_velocity_of_a_half_space_is_its_phase_velocity() -> None:
    frequencies_hz = np.linspace(5, 80, 40)  # no dispersion: the energy travels as the phase does
    np.testing.assert_allclose(
        group_velocities(HALF_SPACE, 0, frequencies_hz),
        phase_velocities(HALF_SPACE, 0, frequencies_hz),
        rtol=1e-3,
    )


def test_group_velocity_is_the_slope_of_the_wavenumber_against_frequency() -> None:
    frequencies_hz = np.linspace(
        5, 60, 221
    )  # a quarter of a hertz apart: the differences follow the curve
    velocities_m_per_s = phase_velocities(SOIL, 0, frequencies_hz)
    expected = 1.0 / np.gradient(
        frequencies_hz / velocities_m_per_s, frequencies_hz
    )  # U = dw/dk, k = 2 pi f / c
    np.testing.assert_allclose(
        group_velocities(SOIL, 0, frequencies_hz)[1:-1], expected[1:-1], rtol=0.01
    )


def test_group_velocity_is_nan_where_the_mode_is_missing() -> None:
    frequencies_hz = np.linspace(1, 100, 100)
    velocities_m_per_s = phase_velocities(SOIL, 1, frequencies_hz)
    group = group_velocities(SOIL, 1, frequencies_hz)
    assert (
        np.isnan(velocities_m_per_s).any() and np.isnan(group[np.isnan(velocities_m_per_s)]).all()
    )
    assert np.isfinite(group[-1])


def test_path_slowness_of_a_line_without_a_change_is_the_slowness_of_its_ground() -> None:
    line = LineGround(
        change=LateralChange.NONE, left=SOIL, right=SOIL, change_start_m=0.0, change_end_m=0.0
    )
    np.testing.assert_allclose(
        path_slowness(line, 10.0, 40.0, 0, FREQUENCIES_HZ),
        1.0 / phase_velocities(SOIL, 0, FREQUENCIES_HZ),
    )


def test_path_slowness_across_a_fault_is_the_integral_of_1_over_c_along_it() -> None:
    # 1/c is each lattice point's ground's, linear between points: the fault at 50.3 m lies in the
    # step from 50 to 51, over which 1/c goes from the left ground's to the right one's.
    line = LineGround(
        change=LateralChange.FAULT,
        left=SOIL,
        right=STIFF_SOIL,
        change_start_m=50.3,
        change_end_m=50.3,
    )
    left, right = (1.0 / phase_velocities(one, 0, FREQUENCIES_HZ) for one in (SOIL, STIFF_SOIL))

    # From 0 to 99 m: 50 m of the left ground, the step that holds the fault, 48 m of the right.
    np.testing.assert_allclose(
        path_slowness(line, 0.0, 99.0, 0, FREQUENCIES_HZ),
        (50.5 * left + 48.5 * right) / 99,
        rtol=1e-12,
    )
    # A step of half a metre: the fault in the step from 50 to 50.5.
    finer = path_slowness(line, 0.0, 99.0, 0, FREQUENCIES_HZ, path_step_m=0.5)
    np.testing.assert_allclose(finer, (50.25 * left + 48.75 * right) / 99, rtol=1e-12)
    # A path off the lattice: 0.8 m of the left ground, the step that holds the fault, 1.7 m of
    # the right one.
    np.testing.assert_allclose(
        path_slowness(line, 49.2, 52.7, 0, FREQUENCIES_HZ),
        (1.3 * left + 2.2 * right) / 3.5,
        rtol=1e-12,
    )
    np.testing.assert_allclose(path_slowness(line, 0.0, 40.0, 0, FREQUENCIES_HZ), left, rtol=1e-12)
    np.testing.assert_allclose(
        path_slowness(line, 60.0, 90.0, 0, FREQUENCIES_HZ), right, rtol=1e-12
    )
    np.testing.assert_allclose(
        path_slowness(line, 55.0, 55.0, 0, FREQUENCIES_HZ), right, rtol=1e-12
    )


def test_path_slowness_over_a_varying_line_is_the_integral_of_1_over_c_along_it() -> None:
    line = varying(SOIL, (0.0, 100.0))
    along = np.array(
        [1.0 / phase_velocities(line.column(float(x)), 0, FREQUENCIES_HZ) for x in range(100)]
    )
    trapezoids = (along[1:] + along[:-1]).sum(axis=0) / 2  # 1/c linear between the points
    np.testing.assert_allclose(
        path_slowness(line, 0.0, 99.0, 0, FREQUENCIES_HZ), trapezoids / 99, rtol=1e-12
    )


@pytest.mark.parametrize(
    "line",
    [
        pytest.param(
            LineGround(
                change=LateralChange.FAULT,
                left=SOIL,
                right=STIFF_SOIL,
                change_start_m=23.4,
                change_end_m=23.4,
            ),
            id="a fault",
        ),
        pytest.param(
            LineGround(
                change=LateralChange.CHANNEL,
                left=STIFF_SOIL,
                right=SOIL,
                change_start_m=15.2,
                change_end_m=31.7,
            ),
            id="a channel",
        ),
        pytest.param(varying(SOIL, (0.0, 46.0)), id="varying"),
    ],
)
def test_travel_times_add_up_along_a_line(line: LineGround) -> None:
    # A path's travel time is its length times its slowness: from a to c, the time from a to b
    # and then from b to c, wherever the three lie, on the lattice or off it, either way round.
    def time(start: float, end: float) -> np.ndarray:
        return abs(end - start) * path_slowness(line, start, end, 0, FREQUENCIES_HZ)

    for a, b, c in ((-12.0, 3.0, 50.0), (0.0, 23.0, 24.0), (-3.3, 17.6, 33.75), (9.5, 30.2, 61.9)):
        np.testing.assert_allclose(time(a, c), time(a, b) + time(b, c), rtol=1e-12)
        np.testing.assert_allclose(time(c, a), time(a, c), rtol=1e-12)
    # So a window's slowness is that of the times from any shot beyond it: a shot across the
    # change reaches the window's far end later by the window's own time.
    for shot in (-20.0, 70.0):
        near, far = sorted((12.0, 36.0), key=lambda position: abs(position - shot))
        np.testing.assert_allclose(time(shot, far) - time(shot, near), time(12.0, 36.0), rtol=1e-11)


def test_one_integral_along_a_line_gives_every_path_s_slowness_as_path_slowness_does() -> None:
    # The shots and the passive records read one SlownessAlong for all their paths; over a span
    # that holds the line's change it is path_slowness's, for paths inside it and beyond it.
    for line in (
        LineGround(
            change=LateralChange.FAULT,
            left=SOIL,
            right=STIFF_SOIL,
            change_start_m=23.4,
            change_end_m=23.4,
        ),
        LineGround(
            change=LateralChange.CHANNEL,
            left=STIFF_SOIL,
            right=SOIL,
            change_start_m=15.2,
            change_end_m=31.7,
        ),
        varying(SOIL, (0.0, 46.0)),
    ):
        for step in (1.0, 0.75):
            span = change_span(line, np.array([0.0, 46.0]))
            along = slowness_along(line, span, 0, FREQUENCIES_HZ, step)
            starts = np.array([-120.0, 46.0, 12.0, -0.75, 17.25, 3.3, 30.0])
            ends = np.array([3.0, 0.0, 33.75, 46.5, 17.25, 250.0, -80.0])
            for a, b, got in zip(starts, ends, along.mean(starts, ends), strict=True):
                expected = path_slowness(line, float(a), float(b), 0, FREQUENCIES_HZ, step)
                np.testing.assert_allclose(got, expected, rtol=1e-11, err_msg=f"{a} to {b}")


def test_the_change_s_span_holds_the_positions_and_the_change() -> None:
    channel = LineGround(
        change=LateralChange.CHANNEL,
        left=STIFF_SOIL,
        right=SOIL,
        change_start_m=15.2,
        change_end_m=31.7,
    )
    assert change_span(channel, np.array([20.0, 25.0])) == (15.2, 31.7)
    assert change_span(channel, np.array([-3.0, 46.0])) == (-3.0, 46.0)
    # Beyond it the ground does not change: the ground at its nearer end, `left` past a channel.
    assert (
        layers_of(channel.column(31.8)) == layers_of(channel.column(-40.0)) == layers_of(STIFF_SOIL)
    )
    assert change_span(SOIL, np.array([9.0, 3.0])) == (3.0, 9.0)  # one column everywhere
    points = lattice((15.2, 31.7), 0.5)
    assert points[0] == 14.5 and points[-1] == 32.5 and np.allclose(np.diff(points), 0.5)


def test_a_path_between_receivers_reads_the_lattice_points_it_spans_whatever_the_rounding() -> None:
    # Receivers 1.2 m apart and the lattice of their half-steps (0.6 m): in floats, k * 1.2 / 0.6
    # is not always 2k. A path to a receiver still reads the lattice points up to it: on a varying
    # line, its integral is their trapezoids (not those of a pitch of its own) ...
    step, frequencies_hz = 1.2 / 2, np.linspace(6.0, 9.0, 4)
    gradual = varying(SOIL, (0.0, 40.0))
    for k in range(1, 30):
        points = np.array(
            [
                1.0 / phase_velocities(gradual.column(j * step), 0, frequencies_hz)
                for j in range(2 * k + 1)
            ]
        )
        trapezoids = (points[1:] + points[:-1]).sum(axis=0) * step / 2
        slowness_s_per_m = path_slowness(gradual, 0.0, k * 1.2, 0, frequencies_hz, path_step_m=step)
        np.testing.assert_allclose(
            slowness_s_per_m * (k * 1.2), trapezoids, rtol=1e-12, err_msg=str(k)
        )
    # ... and none past it, which here lacks mode 1 (DEEP_SOIL has it from 5 Hz, SOIL from 10 Hz).
    for k in range(1, 30):
        line = LineGround(
            change=LateralChange.FAULT,
            left=DEEP_SOIL,
            right=SOIL,
            change_start_m=k * 1.2 + 0.3,
            change_end_m=k * 1.2 + 0.3,
        )
        slowness_s_per_m = path_slowness(line, 0.0, k * 1.2, 1, frequencies_hz, path_step_m=step)
        expected = 1.0 / phase_velocities(DEEP_SOIL, 1, frequencies_hz)
        np.testing.assert_allclose(slowness_s_per_m, expected, rtol=1e-12, err_msg=str(k))


def test_path_slowness_does_not_depend_on_which_end_the_path_starts_from() -> None:
    line = varying(SOIL, (0.0, 100.0))
    np.testing.assert_allclose(
        path_slowness(line, 20.0, 70.0, 0, FREQUENCIES_HZ),
        path_slowness(line, 70.0, 20.0, 0, FREQUENCIES_HZ),
    )


def test_path_slowness_is_nan_where_any_ground_along_the_path_lacks_the_mode() -> None:
    # Mode 1 from 10 Hz on the left, from 5 Hz on the right.
    line = LineGround(
        change=LateralChange.FAULT,
        left=SOIL,
        right=DEEP_SOIL,
        change_start_m=50.0,
        change_end_m=50.0,
    )
    frequencies_hz = np.linspace(1, 100, 100)
    missing = np.isnan(phase_velocities(SOIL, 1, frequencies_hz)) | np.isnan(
        phase_velocities(DEEP_SOIL, 1, frequencies_hz)
    )
    assert missing.any() and not missing.all()

    slowness_s_per_m = path_slowness(line, 0.0, 99.0, 1, frequencies_hz)

    assert np.array_equal(np.isnan(slowness_s_per_m), missing)
    only_left = path_slowness(
        line, 0.0, 40.0, 1, frequencies_hz
    )  # a path on one side meets that side only
    assert np.array_equal(np.isnan(only_left), np.isnan(phase_velocities(SOIL, 1, frequencies_hz)))


def test_path_slowness_needs_a_positive_step() -> None:
    line = LineGround(
        change=LateralChange.NONE, left=SOIL, right=SOIL, change_start_m=0.0, change_end_m=0.0
    )
    for path_step_m in (0.0, -1.0, np.nan):
        with pytest.raises(ValueError, match="path_step_m"):
            path_slowness(line, 0.0, 10.0, 0, FREQUENCIES_HZ, path_step_m=path_step_m)


def test_a_path_and_a_span_must_be_finite_and_run_from_low_to_high() -> None:
    line = LineGround(
        change=LateralChange.NONE, left=SOIL, right=SOIL, change_start_m=0.0, change_end_m=0.0
    )
    for start, end in ((0.0, np.inf), (np.nan, 10.0)):
        with pytest.raises(ValueError, match="ends must be finite"):
            path_slowness(line, start, end, 0, FREQUENCIES_HZ)
    for span in ((10.0, 0.0), (0.0, np.nan), (-np.inf, 0.0)):
        with pytest.raises(ValueError, match="span"):
            slowness_along(line, span, 0, FREQUENCIES_HZ)
    with pytest.raises(ValueError, match="path_step_m"):
        slowness_along(line, (0.0, 10.0), 0, FREQUENCIES_HZ, path_step_m=0.0)


@pytest.mark.parametrize(
    "compressional_velocities_m_per_s",
    [
        pytest.param((200.0, 1_400.0), id="Vp under Vs*sqrt2"),
        pytest.param((150.0 * 2**0.5, 1_400.0), id="Vp at Vs*sqrt2"),
    ],
)
def test_the_modes_of_a_column_that_is_not_elastic_are_refused(
    compressional_velocities_m_per_s: tuple[float, float],
) -> None:
    column = layered(
        (4.0, 10.0), (150.0, 600.0), compressional_velocities_m_per_s, (1_700.0, 2_000.0)
    )
    line = LineGround(
        change=LateralChange.NONE, left=column, right=column, change_start_m=0.0, change_end_m=0.0
    )
    for modes_of in (
        lambda: phase_velocities(column, 0, FREQUENCIES_HZ),
        lambda: group_velocities(column, 0, FREQUENCIES_HZ),
        lambda: path_slowness(line, 0.0, 10.0, 0, FREQUENCIES_HZ),
    ):
        with pytest.raises(ValueError, match=r"shear_velocities_m_per_s \* sqrt\(2\)"):
            modes_of()


def test_a_columns_excitations_are_computed_mode_by_mode_and_kept_as_its_curves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Each mode's, 0 where it is missing (mode 1 under its cut-off) and never NaN; one count a
    # mode, only the modes asked (a content may excite modes 0 and 2 alone), kept as its curves
    # are, by its layers, not its position.
    expected = {
        mode: vertical_force_excitations(SOIL, FREQUENCIES_HZ, mode=mode) for mode in (0, 1, 2)
    }
    paths.cache_clear()
    calls: list[object] = []
    real = sigpipe_core.energy_integrals

    def counting(*args: object, **kwargs: object) -> np.ndarray:
        calls.append(args[-1])  # the mode
        return real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(sigpipe_core, "energy_integrals", counting)
    for mode in (2, 0, 1):
        found = excitations(SOIL, mode, FREQUENCIES_HZ)
        np.testing.assert_array_equal(found, expected[mode])
        assert np.isfinite(found).all()
        np.testing.assert_array_equal(
            found > 0, np.isfinite(phase_velocities(SOIL, mode, FREQUENCIES_HZ))
        )
    assert calls == [2, 0, 1]
    found = excitations(layered(*layers_of(SOIL), position_m=25.0), 1, FREQUENCIES_HZ)
    found[:] = 0.0  # what a caller does to them stays with it
    assert calls == [2, 0, 1] and (excitations(SOIL, 1, FREQUENCIES_HZ) > 0).any()


def test_the_excitations_between_two_places_are_the_geometric_mean_of_theirs() -> None:
    # Reciprocal, the same either way: on the lattice's points the columns' own, linear between
    # them, and beyond the lattice its ends' (the ground does not change beyond its span).
    line = varying(SOIL, (0.0, 20.0))
    along = excitations_along(line, (0.0, 20.0), 0, FREQUENCIES_HZ, 1.0)

    def at(position_m: float) -> np.ndarray:
        return excitations(line.column(position_m), 0, FREQUENCIES_HZ)

    found = along.between(np.array([3.0, 12.0, -40.0, 3.5]), np.array([12.0, 3.0, 60.0, 3.5]))
    np.testing.assert_allclose(found[0], np.sqrt(at(3.0) * at(12.0)), rtol=1e-14)
    np.testing.assert_array_equal(found[0], found[1])
    np.testing.assert_allclose(found[2], np.sqrt(at(-1.0) * at(21.0)), rtol=1e-14)
    np.testing.assert_allclose(found[3], (at(3.0) + at(4.0)) / 2, rtol=1e-14)
    assert not np.allclose(at(3.0), at(12.0), rtol=0.1, atol=0)  # the line does vary


def test_a_modes_excitations_need_its_columns_densities() -> None:
    # A force's excitation follows the densities themselves, a mode's curve their ratios alone.
    unknown = SOIL.replace(densities_kg_per_m3=None)

    assert np.isfinite(phase_velocities(unknown, 0, FREQUENCIES_HZ)).any()
    with pytest.raises(ValueError, match="no densities"):
        excitations(unknown, 0, FREQUENCIES_HZ)
