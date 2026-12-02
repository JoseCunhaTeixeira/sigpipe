"""The synthetic grounds' Rayleigh waves (sigpipe.synthetic.modes): the phase and group velocities
of a ground's modes, the slowness along a path of a line, and the fundamental mode that every
ground drawn has."""

import dataclasses
import json
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest
import sigpipe_core

from sigpipe.algorithms.inversion.rayleigh.seismic.forward import fwd_seismic_phase, vp_rho_from_vs
from sigpipe.synthetic import grounds, modes
from sigpipe.synthetic.grounds import (
    Family,
    Ground,
    Lateral,
    LineGround,
    draw_ground,
    draw_line_ground,
    draw_variation,
)
from sigpipe.synthetic.modes import (
    GRID,
    change_span,
    group_velocities,
    lattice,
    path_slowness,
    phase_velocities,
    slowness_along,
)

# Soft soil 4 m thick over a stiff half-space: its M1 begins near 10 Hz. DEEP_SOIL is twice as
# deep (M1 near 5 Hz), STIFF_SOIL a stiffer one of the same layers.
SOIL = Ground(thickness=(4.0, 10.0), vs=(150.0, 600.0), vp=(400.0, 1400.0), rho=(1700.0, 2000.0))
DEEP_SOIL = dataclasses.replace(SOIL, thickness=(8.0, 10.0))
STIFF_SOIL = Ground(
    thickness=(4.0, 10.0), vs=(250.0, 900.0), vp=(600.0, 2000.0), rho=(1800.0, 2100.0)
)
HALF_SPACE = Ground(
    thickness=(10.0, 10.0), vs=(300.0, 300.0), vp=(600.0, 600.0), rho=(1800.0, 1800.0)
)
# A stiff crust over a soft layer: at 100 Hz the soft layer's first modes lie at 143.83, 146.43
# and 151.10 m/s, closer than the 5 m/s steps sigpipe-core's root search takes by default.
CRUST_OVER_SOFT = Ground(
    thickness=(1.8, 7.0, 1000.0),
    vs=(370.0, 143.0, 890.0),
    vp=(740.0, 286.0, 1780.0),
    rho=(1900.0, 1700.0, 2000.0),
)
# A crust faster than the half-space under it: the core's M1 and M2 run at or above the
# half-space's Vs at some frequencies (surf96's continuation past it, not waves trapped near the
# surface), which the synthetic modes drop.
FAST_CRUST = Ground(
    thickness=(1.0, 4.0, 10.0),
    vs=(600.0, 150.0, 400.0),
    vp=(1200.0, 300.0, 800.0),
    rho=(1900.0, 1700.0, 1900.0),
)
FS = np.linspace(5.0, 60.0, 12)


def varying(ground: Ground, length_m: float, seed: int = 0) -> LineGround:
    """A line `length_m` long whose `ground` varies along it (a drawn variation)."""
    variation = draw_variation(ground.n_layers, (0.0, length_m), np.random.default_rng(seed))
    return LineGround(Lateral.VARYING, ground, ground, 0.0, length_m, variation=variation)


CROWDED = Path(__file__).parents[1] / "algorithms" / "data" / "crowded_grounds.json"


def line_121_grounds() -> list[Ground]:
    """The crowded fixture's grounds of step 0's line 121, in the synthetic modes' units."""
    return [
        Ground(
            tuple(1000.0 * value for value in entry["thickness_km"]),
            tuple(1000.0 * value for value in entry["vs_km_s"]),
            tuple(1000.0 * value for value in entry["vp_km_s"]),
            tuple(1000.0 * value for value in entry["rho_g_cm3"]),
        )
        for entry in json.loads(CROWDED.read_text())
        if entry["line"] == 121
    ]


def cores_count(ground: Ground, max_mode: int, fs: np.ndarray) -> np.ndarray:
    """The core's count of `ground`'s modes 0 to `max_mode` at `fs` (m/s; a row a mode)."""
    thickness, vp, vs, rho = (
        np.array(column) / 1000.0 for column in (ground.thickness, ground.vp, ground.vs, ground.rho)
    )
    return 1000.0 * sigpipe_core.mode_curves(1.0 / fs, thickness, vp, vs, rho, max_mode)


@pytest.fixture(autouse=True)
def fresh_curves() -> Iterator[None]:
    """Start every test with no curve kept: a test that patches sigpipe-core must not be given a
    curve that another computed with the real one."""
    modes._curves.cache_clear()  # pyright: ignore[reportPrivateUsage]
    yield
    modes._curves.cache_clear()  # pyright: ignore[reportPrivateUsage]


def metres(length_m: float) -> list[float]:
    """The positions a metre apart along a line `length_m` long, from its start to its end."""
    return [*np.arange(0.0, length_m, 1.0).tolist(), length_m]


def has_m0(ground: Ground) -> bool:
    return bool(np.isfinite(phase_velocities(ground, 0, GRID)).all())


def test_half_space_m0_is_the_rayleigh_velocity() -> None:
    c = phase_velocities(HALF_SPACE, 0, np.linspace(5, 80, 40))
    assert np.allclose(c, 0.9325 * 300.0, rtol=0.01)  # vp/vs = 2: Poisson's ratio 1/3


def test_m0_spans_top_layer_to_half_space() -> None:
    c = phase_velocities(SOIL, 0, np.array([2.0, 100.0]))
    assert c[1] == pytest.approx(0.92 * 150.0, rel=0.04) and c[0] > 0.75 * 600.0


def test_higher_mode_missing_below_its_cut_off_is_nan() -> None:
    c1 = phase_velocities(SOIL, 1, np.linspace(1, 100, 100))
    assert np.isnan(c1[0]) and np.isfinite(c1[-1])
    present = np.isfinite(c1)
    assert np.all(np.diff(present.astype(int)) >= 0)  # the mode is missing at the low end only


def test_phase_velocities_are_those_of_sigpipes_forward_model() -> None:
    thickness, vs = [3.0, 5.0, 1000.0], [140.0, 260.0, 520.0]
    vp, rho = vp_rho_from_vs(np.array(vs), 2.0)
    ground = Ground(tuple(thickness), tuple(vs), tuple(vp.tolist()), tuple(rho.tolist()))
    fs = np.linspace(2.0, 60.0, 30)
    for mode in (0, 1):
        expected = fwd_seismic_phase(thickness, vs, mode, fs, 2.0).vs
        assert np.isfinite(expected).sum() > 10
        np.testing.assert_allclose(phase_velocities(ground, mode, fs), expected, rtol=1e-4)


def test_a_soft_layer_that_packs_its_modes_close_keeps_the_slowest_root_as_m0() -> None:
    c = phase_velocities(CRUST_OVER_SOFT, 0, GRID)[np.searchsorted(GRID, [60.0, 100.0, 120.0])]
    # The first roots of the period equation, found by a scan of it at 0.01 m/s.
    np.testing.assert_allclose(c, [145.54, 143.83, 143.56], atol=0.05)


def test_a_higher_mode_does_not_depend_on_the_highest_frequency_asked() -> None:
    # 8 m of soft soil: its M1 and M2 begin near 5 and 12 Hz on a grid ending at 60 Hz as on one
    # ending at 120 Hz.
    short = GRID[GRID <= 60.0]
    for mode in (1, 2):
        up_to_120 = phase_velocities(DEEP_SOIL, mode, GRID)[: short.size]
        up_to_60 = phase_velocities(DEEP_SOIL, mode, short)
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
    fs = np.linspace(3.0, 70.0, 23)

    first = phase_velocities(SOIL, 0, fs)
    first[:] = 0.0
    again = phase_velocities(dataclasses.replace(SOIL), 0, fs.copy())  # equal, not the same
    assert len(calls) == 1 and np.all(again > 100.0)

    phase_velocities(SOIL, 0, fs[:-1])  # other frequencies: other curves
    assert len(calls) == 2


@pytest.mark.parametrize(
    "ground",
    [pytest.param(FAST_CRUST, id="a crust faster than the half-space")]
    + [
        pytest.param(ground, id=f"line 121 ground {i}")
        for i, ground in enumerate(line_121_grounds())
    ],
)
def test_the_curves_are_the_cores_count(ground: Ground) -> None:
    # The core's count at its own step, below the half-space's Vs; NaN where the core has no
    # root and where its root lies at or above that Vs.
    core = cores_count(ground, 2, GRID)
    for mode in range(3):
        expected = np.where(core[mode] < ground.vs[-1], core[mode], np.nan)
        np.testing.assert_allclose(phase_velocities(ground, mode, GRID), expected, rtol=1e-9)


def test_no_mode_reaches_the_half_spaces_vs() -> None:
    half_space_vs = FAST_CRUST.vs[-1]
    assert (cores_count(FAST_CRUST, 3, GRID) >= half_space_vs).any()  # the core's continuation
    for mode in range(4):  # mode 3 from a call of its own
        c = phase_velocities(FAST_CRUST, mode, GRID)
        assert not (c >= half_space_vs).any() and np.isfinite(c).any()


def test_a_mode_above_2_is_the_cores_count_too() -> None:
    core = cores_count(DEEP_SOIL, 3, GRID)[3]
    assert np.isfinite(core).sum() > 50
    np.testing.assert_allclose(phase_velocities(DEEP_SOIL, 3, GRID), core, rtol=1e-9)


def test_one_call_gives_a_grounds_three_modes() -> None:
    phase_velocities(SOIL, 0, FS)
    phase_velocities(SOIL, 1, FS.copy())
    phase_velocities(SOIL, 2, FS.copy())
    info = modes._curves.cache_info()  # pyright: ignore[reportPrivateUsage]
    assert info.misses == 1 and info.hits == 2


def test_the_curves_kept_are_bounded_in_number() -> None:
    assert modes._curves.cache_info().maxsize == 2048  # pyright: ignore[reportPrivateUsage]


def test_the_curves_kept_are_keyed_by_a_digest_of_their_frequencies_not_by_them() -> None:
    # The frequencies of a long record are tens of kilobytes: the cache keeps 16 bytes of each,
    # and tells frequencies that differ in a single value apart.
    fs = np.linspace(2.0, 120.0, 20_000)
    first = phase_velocities(SOIL, 0, fs)
    moved = fs.copy()
    moved[7_000] = np.nextafter(moved[7_000], np.inf)
    phase_velocities(SOIL, 0, moved)
    keys = list(modes._curves._kept)  # pyright: ignore[reportPrivateUsage]
    assert len(keys) == 2 and all(len(digest) == 16 for _, digest in keys)
    assert np.array_equal(phase_velocities(SOIL, 0, fs.copy()), first)
    info = modes._curves.cache_info()  # pyright: ignore[reportPrivateUsage]
    assert info.misses == 2 and info.hits == 1


def test_a_ground_whose_fundamental_mode_is_not_found_has_no_curve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def none_found(periods: np.ndarray, *args: object, **_kwargs: object) -> np.ndarray:
        max_mode = args[4]
        assert isinstance(max_mode, int)
        return np.full((max_mode + 1, periods.size), np.nan)

    monkeypatch.setattr(sigpipe_core, "mode_curves", none_found)
    line = LineGround(Lateral.NONE, SOIL, SOIL, 0.0, 0.0)

    for mode in (0, 1):
        assert np.isnan(phase_velocities(SOIL, mode, FS)).all()
    assert np.isnan(group_velocities(SOIL, 0, FS)).all()
    assert np.isnan(path_slowness(line, 0.0, 10.0, 0, FS)).all()


@pytest.mark.parametrize(
    "fs",
    [
        pytest.param(np.array([5.0, 5.0, 10.0]), id="a frequency twice"),
        pytest.param(np.array([10.0, 5.0]), id="decreasing"),
        pytest.param(np.array([0.0, 5.0]), id="0 Hz"),
        pytest.param(np.array([-1.0, 5.0]), id="negative"),
        pytest.param(np.array([np.nan, 5.0]), id="NaN"),
        pytest.param(np.array([[5.0, 10.0], [15.0, 20.0]]), id="two-dimensional"),
    ],
)
def test_frequencies_must_be_positive_and_increasing(fs: np.ndarray) -> None:
    with pytest.raises(ValueError, match="frequencies"):
        phase_velocities(SOIL, 0, fs)


def test_the_grid_runs_from_1_to_120_hz_by_half_a_hertz() -> None:
    assert GRID[0] == 1.0 and GRID[-1] == 120.0 and GRID.size == 239
    np.testing.assert_allclose(np.diff(GRID), 0.5)
    assert not GRID.flags.writeable  # one array every module shares


def test_group_velocity_below_phase_velocity_for_normal_dispersion() -> None:
    fs = np.linspace(5, 60, 56)
    assert np.all(group_velocities(SOIL, 0, fs)[5:-5] < phase_velocities(SOIL, 0, fs)[5:-5])


def test_group_velocity_of_a_half_space_is_its_phase_velocity() -> None:
    fs = np.linspace(5, 80, 40)  # no dispersion: the energy travels as the phase does
    np.testing.assert_allclose(
        group_velocities(HALF_SPACE, 0, fs), phase_velocities(HALF_SPACE, 0, fs), rtol=1e-3
    )


def test_group_velocity_is_the_slope_of_the_wavenumber_against_frequency() -> None:
    fs = np.linspace(5, 60, 221)  # a quarter of a hertz apart: the differences follow the curve
    c = phase_velocities(SOIL, 0, fs)
    expected = 1.0 / np.gradient(fs / c, fs)  # U = dw/dk, k = 2 pi f / c
    np.testing.assert_allclose(group_velocities(SOIL, 0, fs)[1:-1], expected[1:-1], rtol=0.01)


def test_group_velocity_is_nan_where_the_mode_is_missing() -> None:
    fs = np.linspace(1, 100, 100)
    c, u = phase_velocities(SOIL, 1, fs), group_velocities(SOIL, 1, fs)
    assert np.isnan(c).any() and np.isnan(u[np.isnan(c)]).all()
    assert np.isfinite(u[-1])


def test_path_slowness_of_a_line_without_a_change_is_the_slowness_of_its_ground() -> None:
    line = LineGround(Lateral.NONE, SOIL, SOIL, 0.0, 0.0)
    np.testing.assert_allclose(
        path_slowness(line, 10.0, 40.0, 0, FS), 1.0 / phase_velocities(SOIL, 0, FS)
    )


def test_path_slowness_across_a_fault_is_the_integral_of_1_over_c_along_it() -> None:
    # 1/c is each lattice point's ground's, linear between points: the fault at 50.3 m lies in the
    # step from 50 to 51, over which 1/c goes from the left ground's to the right one's.
    line = LineGround(Lateral.FAULT, SOIL, STIFF_SOIL, 50.3, 50.3)
    left, right = (1.0 / phase_velocities(g, 0, FS) for g in (SOIL, STIFF_SOIL))

    # From 0 to 99 m: 50 m of the left ground, the step that holds the fault, 48 m of the right.
    np.testing.assert_allclose(
        path_slowness(line, 0.0, 99.0, 0, FS), (50.5 * left + 48.5 * right) / 99, rtol=1e-12
    )
    # A step of half a metre: the fault in the step from 50 to 50.5.
    finer = path_slowness(line, 0.0, 99.0, 0, FS, step_m=0.5)
    np.testing.assert_allclose(finer, (50.25 * left + 48.75 * right) / 99, rtol=1e-12)
    # A path off the lattice: 0.8 m of the left ground, the step that holds the fault, 1.7 m of
    # the right one.
    np.testing.assert_allclose(
        path_slowness(line, 49.2, 52.7, 0, FS), (1.3 * left + 2.2 * right) / 3.5, rtol=1e-12
    )
    np.testing.assert_allclose(path_slowness(line, 0.0, 40.0, 0, FS), left, rtol=1e-12)
    np.testing.assert_allclose(path_slowness(line, 60.0, 90.0, 0, FS), right, rtol=1e-12)
    np.testing.assert_allclose(path_slowness(line, 55.0, 55.0, 0, FS), right, rtol=1e-12)


def test_path_slowness_over_a_varying_line_is_the_integral_of_1_over_c_along_it() -> None:
    line = varying(SOIL, 100.0)
    along = np.array([1.0 / phase_velocities(line.at(float(x)), 0, FS) for x in range(100)])
    trapezoids = (along[1:] + along[:-1]).sum(axis=0) / 2  # 1/c linear between the points
    np.testing.assert_allclose(path_slowness(line, 0.0, 99.0, 0, FS), trapezoids / 99, rtol=1e-12)


@pytest.mark.parametrize(
    "line",
    [
        pytest.param(LineGround(Lateral.FAULT, SOIL, STIFF_SOIL, 23.4, 23.4), id="a fault"),
        pytest.param(LineGround(Lateral.CHANNEL, STIFF_SOIL, SOIL, 15.2, 31.7), id="a channel"),
        pytest.param(varying(SOIL, 46.0), id="varying"),
    ],
)
def test_travel_times_add_up_along_a_line(line: LineGround) -> None:
    # A path's travel time is its length times its slowness: from a to c, the time from a to b
    # and then from b to c, wherever the three lie, on the lattice or off it, either way round.
    def time(xa: float, xb: float) -> np.ndarray:
        return abs(xb - xa) * path_slowness(line, xa, xb, 0, FS)

    for a, b, c in ((-12.0, 3.0, 50.0), (0.0, 23.0, 24.0), (-3.3, 17.6, 33.75), (9.5, 30.2, 61.9)):
        np.testing.assert_allclose(time(a, c), time(a, b) + time(b, c), rtol=1e-12)
        np.testing.assert_allclose(time(c, a), time(a, c), rtol=1e-12)
    # So a window's slowness is that of the times from any shot beyond it: a shot across the
    # change reaches the window's far end later by the window's own time.
    for shot in (-20.0, 70.0):
        near, far = sorted((12.0, 36.0), key=lambda x: abs(x - shot))
        np.testing.assert_allclose(time(shot, far) - time(shot, near), time(12.0, 36.0), rtol=1e-11)


def test_one_integral_along_a_line_gives_every_path_s_slowness_as_path_slowness_does() -> None:
    # The shots and the passive records read one SlownessAlong for all their paths; over a span
    # that holds the line's change it is path_slowness's, for paths inside it and beyond it.
    for line in (
        LineGround(Lateral.FAULT, SOIL, STIFF_SOIL, 23.4, 23.4),
        LineGround(Lateral.CHANNEL, STIFF_SOIL, SOIL, 15.2, 31.7),
        varying(SOIL, 46.0),
    ):
        for step in (1.0, 0.75):
            span = change_span(line, np.array([0.0, 46.0]))
            along = slowness_along(line, span, 0, FS, step)
            xa = np.array([-120.0, 46.0, 12.0, -0.75, 17.25, 3.3, 30.0])
            xb = np.array([3.0, 0.0, 33.75, 46.5, 17.25, 250.0, -80.0])
            for a, b, got in zip(xa, xb, along.mean(xa, xb), strict=True):
                expected = path_slowness(line, float(a), float(b), 0, FS, step)
                np.testing.assert_allclose(got, expected, rtol=1e-11, err_msg=f"{a} to {b}")


def test_the_change_s_span_holds_the_positions_and_the_change() -> None:
    channel = LineGround(Lateral.CHANNEL, STIFF_SOIL, SOIL, 15.2, 31.7)
    assert change_span(channel, np.array([20.0, 25.0])) == (15.2, 31.7)
    assert change_span(channel, np.array([-3.0, 46.0])) == (-3.0, 46.0)
    # Beyond it the ground does not change: the ground at its nearer end, `left` past a channel.
    assert channel.at(31.8) == channel.at(-40.0) == STIFF_SOIL
    points = lattice((15.2, 31.7), 0.5)
    assert points[0] == 14.5 and points[-1] == 32.5 and np.allclose(np.diff(points), 0.5)


def test_a_path_between_receivers_reads_the_lattice_points_it_spans_whatever_the_rounding() -> None:
    # Receivers 1.2 m apart and the lattice of their half-steps (0.6 m): in floats, k * 1.2 / 0.6
    # is not always 2k. A path to a receiver still reads the lattice points up to it: on a varying
    # line, its integral is their trapezoids (not those of a pitch of its own) ...
    step, fs = 1.2 / 2, np.linspace(6.0, 9.0, 4)
    gradual = varying(SOIL, 40.0)
    for k in range(1, 30):
        points = np.array(
            [1.0 / phase_velocities(gradual.at(j * step), 0, fs) for j in range(2 * k + 1)]
        )
        trapezoids = (points[1:] + points[:-1]).sum(axis=0) * step / 2
        slowness = path_slowness(gradual, 0.0, k * 1.2, 0, fs, step_m=step)
        np.testing.assert_allclose(slowness * (k * 1.2), trapezoids, rtol=1e-12, err_msg=str(k))
    # ... and none past it, which here lacks M1 (DEEP_SOIL has it from 5 Hz, SOIL from 10 Hz).
    for k in range(1, 30):
        line = LineGround(Lateral.FAULT, DEEP_SOIL, SOIL, k * 1.2 + 0.3, k * 1.2 + 0.3)
        slowness = path_slowness(line, 0.0, k * 1.2, 1, fs, step_m=step)
        expected = 1.0 / phase_velocities(DEEP_SOIL, 1, fs)
        np.testing.assert_allclose(slowness, expected, rtol=1e-12, err_msg=str(k))


def test_path_slowness_does_not_depend_on_which_end_the_path_starts_from() -> None:
    line = varying(SOIL, 100.0)
    np.testing.assert_allclose(
        path_slowness(line, 20.0, 70.0, 0, FS), path_slowness(line, 70.0, 20.0, 0, FS)
    )


def test_path_slowness_is_nan_where_any_ground_along_the_path_lacks_the_mode() -> None:
    line = LineGround(Lateral.FAULT, SOIL, DEEP_SOIL, 50.0, 50.0)  # M1 from 10 Hz, from 5 Hz
    fs = np.linspace(1, 100, 100)
    missing = np.isnan(phase_velocities(SOIL, 1, fs)) | np.isnan(phase_velocities(DEEP_SOIL, 1, fs))
    assert missing.any() and not missing.all()

    slowness = path_slowness(line, 0.0, 99.0, 1, fs)

    assert np.array_equal(np.isnan(slowness), missing)
    only_left = path_slowness(line, 0.0, 40.0, 1, fs)  # a path on one side meets that side only
    assert np.array_equal(np.isnan(only_left), np.isnan(phase_velocities(SOIL, 1, fs)))


def test_path_slowness_needs_a_positive_step() -> None:
    line = LineGround(Lateral.NONE, SOIL, SOIL, 0.0, 0.0)
    for step_m in (0.0, -1.0, np.nan):
        with pytest.raises(ValueError, match="step_m"):
            path_slowness(line, 0.0, 10.0, 0, FS, step_m=step_m)


def test_a_path_and_a_span_must_be_finite_and_run_from_low_to_high() -> None:
    line = LineGround(Lateral.NONE, SOIL, SOIL, 0.0, 0.0)
    for xa, xb in ((0.0, np.inf), (np.nan, 10.0)):
        with pytest.raises(ValueError, match="ends must be finite"):
            path_slowness(line, xa, xb, 0, FS)
    for span in ((10.0, 0.0), (0.0, np.nan), (-np.inf, 0.0)):
        with pytest.raises(ValueError, match="span"):
            slowness_along(line, span, 0, FS)
    with pytest.raises(ValueError, match="step_m"):
        slowness_along(line, (0.0, 10.0), 0, FS, step_m=0.0)


def test_every_draw_has_m0_on_the_whole_grid() -> None:
    rng = np.random.default_rng(1)
    for family in Family:
        for _ in range(100):
            assert has_m0(draw_ground(family, rng))


@pytest.mark.parametrize("lateral", list(Lateral))
def test_every_ground_along_a_line_has_m0_on_the_whole_grid(lateral: Lateral) -> None:
    rng = np.random.default_rng(2)
    for family in Family:
        for length in (12.0, 30.5):
            for _ in range(4):
                line = draw_line_ground(family, lateral, length, rng)
                assert all(has_m0(line.at(x)) for x in metres(length)), (family, length)


def missing_m0_where(monkeypatch: pytest.MonkeyPatch, missing: Callable[[Ground], bool]) -> None:
    """Have the grounds module find no fundamental mode in the grounds that are `missing` it."""
    real = grounds.phase_velocities

    def phase_velocities_without(ground: Ground, mode: int, fs: np.ndarray) -> np.ndarray:
        return np.full(fs.shape, np.nan) if missing(ground) else real(ground, mode, fs)

    monkeypatch.setattr(grounds, "phase_velocities", phase_velocities_without)


def top_3_to_4_m_thick(ground: Ground) -> bool:
    return 3.0 < ground.thickness[0] < 4.0


def top_100_to_150_m_s(ground: Ground) -> bool:
    return 100.0 < ground.vs[0] < 150.0


def test_a_ground_without_m0_is_drawn_again(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(8)
    assert any(top_3_to_4_m_thick(draw_ground(Family.GRADIENT, rng)) for _ in range(50))

    missing_m0_where(monkeypatch, top_3_to_4_m_thick)
    rng = np.random.default_rng(8)
    assert not any(top_3_to_4_m_thick(draw_ground(Family.GRADIENT, rng)) for _ in range(50))


def test_a_ground_drawn_again_keeps_the_layers_it_was_asked_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing_m0_where(monkeypatch, top_3_to_4_m_thick)
    rng = np.random.default_rng(9)
    for n_layers in (5, 8):
        for _ in range(30):
            ground = draw_ground(Family.GRADIENT, rng, n_layers=n_layers)
            assert ground.n_layers == n_layers and not top_3_to_4_m_thick(ground)


@pytest.mark.parametrize(
    ("lateral", "missing"),
    [
        pytest.param(Lateral.CHANNEL, top_100_to_150_m_s, id="a channel's lens"),
        pytest.param(Lateral.VARYING, top_3_to_4_m_thick, id="a varying line's grounds"),
    ],
)
def test_a_line_with_a_ground_lacking_m0_along_it_is_drawn_again(
    monkeypatch: pytest.MonkeyPatch, lateral: Lateral, missing: Callable[[Ground], bool]
) -> None:
    length = 40.0

    def draw(seed: int) -> LineGround:
        return draw_line_ground(Family.GRADIENT, lateral, length, np.random.default_rng(seed))

    def reaches_missing(line: LineGround) -> bool:
        return any(missing(line.at(x)) for x in metres(length))

    assert any(reaches_missing(draw(seed)) for seed in range(20))  # not yet redrawn: some do

    missing_m0_where(monkeypatch, missing)
    for seed in range(20):
        line = draw(seed)
        assert not reaches_missing(line), seed
        assert line == draw(seed)  # the same seed, the same line, redrawn or not
