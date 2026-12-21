"""Lateral consistency along a profile: each window's curve against its neighbours on either side,
an isolated outlier told from a change shared with one side, neighbours across a gap left out."""

import numpy as np

from sigpipe.algorithms.measures.profile import (
    Series,
    curve_series,
    fit_side,
    median_series,
    neighbourhoods,
    spread,
)
from sigpipe.objects.dispersion.dispersion import DispersionCurve


def _flat(xmid_m: float, velocity_m_per_s: float, wavelengths_m: np.ndarray) -> Series:
    return Series(
        unit=f"xmid_{xmid_m:.2f}",
        xmid_m=xmid_m,
        coordinates=wavelengths_m,
        values=np.full(wavelengths_m.size, velocity_m_per_s),
    )


def test_an_isolated_window_is_an_outlier_and_a_shared_change_is_geology() -> None:
    wavelengths_m = np.linspace(1.0, 20.0, 20)
    # Six windows agree, the fourth is 50 % faster; then the last three change together.
    ordered = [_flat(float(i), 300.0 if i == 3 else 200.0, wavelengths_m) for i in range(7)]
    ordered += [_flat(float(i), 300.0, wavelengths_m) for i in range(7, 10)]

    found = neighbourhoods(ordered, neighbour_count=4, max_misfit=0.1, min_shared_count=5)

    assert found[3].standing == "outlier"
    assert found[3].where == "on both sides"
    assert found[7].standing == "shared_change"
    assert found[0].standing == "fits"
    assert spread([1.0, 1.0, 1.0]) == 0.0


def test_windows_across_a_gap_are_no_neighbours() -> None:
    # A window 28 m from any other: nothing to compare it with.
    one = np.array([1.0])
    far = [_flat(x, 2.5 if x == 30 else 1.5, one) for x in (1.0, 2.0, 30.0, 58.0, 59.0)]

    apart = neighbourhoods(far, 4, max_misfit=0.5, min_shared_count=1, max_distance_m=3.0)

    assert apart[2].standing == "no_neighbours" and not apart[2].sides


def test_a_curve_is_a_series_of_velocities_by_wavelength() -> None:
    curve = DispersionCurve(
        frequencies_hz=np.array([10.0, 20.0, 40.0]),
        velocities_m_per_s=np.array([300.0, 200.0, 160.0]),
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=None,
        position=None,
    )

    series = curve_series("xmid_5.00", 5.0, curve)

    np.testing.assert_allclose(series.coordinates, [4.0, 10.0, 30.0])
    np.testing.assert_allclose(series.values, [160.0, 200.0, 300.0])


def test_a_grid_wavelength_held_by_several_windows_is_shared_once() -> None:
    # The 10 % grid's wavelengths, each window's recomputed as v / f: the same wavelength one
    # float step apart in two windows is one coordinate, the count shared never doubled by it.
    grid_m = 1.1 ** np.arange(29)
    side = [
        _flat(float(i), 200.0, np.nextafter(grid_m, np.inf) if i % 2 else grid_m) for i in range(4)
    ]
    short = _flat(5.0, 200.0, np.nextafter(grid_m[10:12], -np.inf))

    coordinates, _ = median_series(side)
    fit = fit_side(short, side, max_misfit=0.1, min_shared_count=3, full_count=2)

    assert coordinates.size == grid_m.size
    assert fit.shared_count == 2 and not fit.compared
