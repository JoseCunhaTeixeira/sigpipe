"""What the pickers share: a pick's Lorentzian uncertainty (O'Neill's, as SWIP has it) grows with
its wavelength up to its cap, and reads the receivers' spacing along the ground; a column's peaks
on a top flat to float noise are a flat top's."""

import math

import numpy as np

from sigpipe.algorithms.dispersion.picking.peaks import (
    MAX_UNCERTAINTY_FRACTION,
    column_peaks,
    lorentzian_uncertainty,
    refined_peaks,
)
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate


def _line(spacing_m: float, slope: float = 0.0, count: int = 24) -> LinearAcquisition:
    """`count` receivers `spacing_m` apart in x on a slope `slope` (dz / dx), the source a spacing
    before the first."""
    return LinearAcquisition(
        source=Coordinate(x_m=-spacing_m, y_m=0.0, z_m=-slope * spacing_m),
        receivers=tuple(
            Coordinate(x_m=spacing_m * k, y_m=0.0, z_m=slope * spacing_m * k) for k in range(count)
        ),
    )


def test_an_uncertainty_grows_with_the_wavelength_up_to_its_cap() -> None:
    # 300 m/s over 24 receivers 1 m apart (a 23 m window), from 2 to 50 window lengths: past the
    # slowness the array resolves, any faster velocity fits, and the uncertainty is the cap's.
    acquisition = _line(1.0)
    window_lengths = np.array([2.0, 4.0, 6.0, 8.0, 12.0, 20.0, 50.0])
    velocities_m_per_s = np.full(window_lengths.size, 300.0)
    frequencies_hz = velocities_m_per_s / (window_lengths * 23.0)

    uncertainties_m_per_s = lorentzian_uncertainty(frequencies_hz, velocities_m_per_s, acquisition)

    assert uncertainties_m_per_s is not None
    fractions = uncertainties_m_per_s / velocities_m_per_s
    assert np.all(np.diff(fractions) >= 0)
    np.testing.assert_allclose(fractions[2:], MAX_UNCERTAINTY_FRACTION)


def test_an_uncertainty_reads_the_spacing_along_the_ground() -> None:
    # 1 m apart in x on a 45° slope: √2 m apart along the ground, as on a flat line of √2 m.
    frequencies_hz = np.array([10.0, 20.0, 40.0])
    velocities_m_per_s = np.array([400.0, 300.0, 250.0])

    on_the_slope = lorentzian_uncertainty(frequencies_hz, velocities_m_per_s, _line(1.0, 1.0))
    on_the_flat = lorentzian_uncertainty(frequencies_hz, velocities_m_per_s, _line(math.sqrt(2)))

    assert on_the_slope is not None and on_the_flat is not None
    np.testing.assert_allclose(on_the_slope, on_the_flat, rtol=1e-12)


def test_a_top_flat_to_float_noise_peaks_and_refines_as_a_flat_one() -> None:
    # Columns rising to a flat top, inside and at the edge, exact and a hair down (float noise).
    hair = float(np.nextafter(1.0, 0.0))
    exact = np.array([[0.1, 0.5, 1.0, 1.0, 1.0, 0.5], [0.1, 0.5, 0.9, 1.0, 1.0, 1.0]])
    noisy = np.array([[0.1, 0.5, hair, 1.0, 1.0, 0.5], [0.1, 0.5, 0.9, 1.0, hair, 1.0]])
    velocities_m_per_s = np.arange(6) * 10.0 + 100.0

    peaks = column_peaks(noisy)

    np.testing.assert_array_equal(peaks, column_peaks(exact))
    rows, cells = np.nonzero(peaks)
    np.testing.assert_allclose(
        refined_peaks(noisy, velocities_m_per_s, rows, cells),
        refined_peaks(exact, velocities_m_per_s, rows, cells),
    )
