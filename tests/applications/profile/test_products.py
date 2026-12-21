"""A profile's products (sigpipe.applications.profile.products): each mode's section under its
mode's name, of one wave."""

import numpy as np
import pytest
from pydantic import ValidationError

from sigpipe.applications.profile.inversion import InversionComparisons
from sigpipe.applications.profile.picking import PseudoSections
from sigpipe.objects.dispersion.dispersion import WaveType
from sigpipe.objects.dispersion.sections import ComparisonGrids, PseudoSection


def _pseudo(mode: int, wave_type: WaveType = "rayleigh") -> PseudoSection:
    return PseudoSection(
        wave_type=wave_type,
        mode=mode,
        positions_m=np.array([1.0, 2.0]),
        frequencies_hz=np.array([5.0, 10.0, 20.0]),
        phase_velocities_by_frequency_m_per_s=np.array(
            [[300.0, 250.0, np.nan], [310.0, 260.0, 200.0]]
        ),
        wavelengths_m=np.array([10.0, 60.0]),
        phase_velocities_by_wavelength_m_per_s=np.array([[np.nan, 300.0], [200.0, 310.0]]),
    )


def _comparison(mode: int, wave_type: WaveType = "rayleigh") -> ComparisonGrids:
    velocities_m_per_s = np.array([[300.0, 250.0], [310.0, 260.0]])
    return ComparisonGrids(
        wave_type=wave_type,
        mode=mode,
        positions_m=np.array([1.0, 2.0]),
        frequencies_hz=np.array([5.0, 10.0]),
        wavelengths_m=np.array([10.0, 60.0]),
        observed_phase_velocities_by_frequency_m_per_s=velocities_m_per_s,
        predicted_phase_velocities_by_frequency_m_per_s=velocities_m_per_s,
        phase_velocity_residual_fractions_by_frequency=np.zeros((2, 2)),
        observed_phase_velocities_by_wavelength_m_per_s=velocities_m_per_s,
        predicted_phase_velocities_by_wavelength_m_per_s=velocities_m_per_s,
        phase_velocity_residual_fractions_by_wavelength=np.zeros((2, 2)),
    )


def test_a_profiles_products_hold_one_wave_each_section_under_its_modes_name() -> None:
    PseudoSections(sections={"rayleigh_0": _pseudo(0), "rayleigh_2": _pseudo(2)})
    InversionComparisons(comparisons={"rayleigh_0": _comparison(0), "rayleigh_2": _comparison(2)})

    # Under another mode's name, or a name from before (M0): refused.
    for name in ("rayleigh_1", "love_0", "M0"):
        with pytest.raises(ValidationError, match=name):
            PseudoSections(sections={name: _pseudo(0)})
        with pytest.raises(ValidationError, match=name):
            InversionComparisons(comparisons={name: _comparison(0)})
    with pytest.raises(ValidationError, match="rayleigh and love"):
        PseudoSections(sections={"rayleigh_0": _pseudo(0), "love_1": _pseudo(1, "love")})
    with pytest.raises(ValidationError, match="rayleigh and love"):
        InversionComparisons(
            comparisons={"rayleigh_0": _comparison(0), "love_1": _comparison(1, "love")}
        )
