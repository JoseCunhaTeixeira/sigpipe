"""The synthetic grounds' Rayleigh waves (sigpipe.synthetic.modes): the phase and group velocities
of a ground's modes, the slowness along a path of a line, and the fundamental mode that every
ground drawn has."""

import dataclasses
from collections.abc import Callable, Iterator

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
)
from sigpipe.synthetic.modes import GRID, group_velocities, path_slowness, phase_velocities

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
FS = np.linspace(5.0, 60.0, 12)


@pytest.fixture(autouse=True)
def fresh_curves() -> Iterator[None]:
    """Start every test with no curve kept: a test that patches sigpipe-core must not be given a
    curve that another computed with the real one."""
    modes._curve.cache_clear()
    yield
    modes._curve.cache_clear()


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
    real = sigpipe_core.phase_dispersion

    def counting(*args: object, **kwargs: object) -> tuple[np.ndarray, np.ndarray]:
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(sigpipe_core, "phase_dispersion", counting)
    fs = np.linspace(3.0, 70.0, 23)

    first = phase_velocities(SOIL, 0, fs)
    first[:] = 0.0
    again = phase_velocities(dataclasses.replace(SOIL), 0, fs.copy())  # equal, not the same
    assert len(calls) == 1 and np.all(again > 100.0)

    phase_velocities(SOIL, 1, fs)  # another mode, other frequencies: other curves
    phase_velocities(SOIL, 0, fs[:-1])
    assert len(calls) == 3


def test_the_curves_kept_are_bounded_in_number() -> None:
    assert modes._curve.cache_info().maxsize is not None


def test_a_ground_whose_fundamental_mode_is_not_found_has_no_curve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def not_found(*_args: object, **_kwargs: object) -> tuple[np.ndarray, np.ndarray]:
        raise sigpipe_core.DispersionError("the fundamental mode was not found")

    monkeypatch.setattr(sigpipe_core, "phase_dispersion", not_found)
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


def test_path_slowness_across_a_fault_is_the_mean_of_both_sides() -> None:
    line = LineGround(Lateral.FAULT, SOIL, STIFF_SOIL, 50.0, 50.0)
    left, right = (1.0 / phase_velocities(g, 0, FS) for g in (SOIL, STIFF_SOIL))

    # Positions a metre apart from 0 to 99: 50 on each side.
    np.testing.assert_allclose(path_slowness(line, 0.0, 99.0, 0, FS), (left + right) / 2)
    # A step of half a metre makes it 100 and 99.
    finer = path_slowness(line, 0.0, 99.0, 0, FS, step_m=0.5)
    np.testing.assert_allclose(finer, (100 * left + 99 * right) / 199)
    np.testing.assert_allclose(path_slowness(line, 0.0, 40.0, 0, FS), left)
    np.testing.assert_allclose(path_slowness(line, 60.0, 90.0, 0, FS), right)
    np.testing.assert_allclose(path_slowness(line, 55.0, 55.0, 0, FS), right)


def test_path_slowness_over_a_gradual_change_is_the_mean_of_every_ground_along_it() -> None:
    line = LineGround(Lateral.GRADUAL, SOIL, STIFF_SOIL, 10.0, 90.0)
    along = [1.0 / phase_velocities(line.at(float(x)), 0, FS) for x in range(100)]
    np.testing.assert_allclose(path_slowness(line, 0.0, 99.0, 0, FS), np.mean(along, axis=0))


def test_path_slowness_does_not_depend_on_which_end_the_path_starts_from() -> None:
    line = LineGround(Lateral.GRADUAL, SOIL, STIFF_SOIL, 10.0, 90.0)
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
        pytest.param(Lateral.GRADUAL, top_3_to_4_m_thick, id="a gradual change's blends"),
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
