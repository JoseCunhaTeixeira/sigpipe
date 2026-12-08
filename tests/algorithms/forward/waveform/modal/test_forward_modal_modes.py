"""The modes' waves (algorithms.forward.waveform.modal.modes): one constant Q's velocities,
wavenumbers and excitations, the curves read at the shifted frequencies, a vertical point force's
Green's function, and a mode's fades where it appears and goes."""

import numpy as np
import pytest
from layered_grounds import layered
from scipy.special import hankel2

from sigpipe.algorithms.forward.dispersion.seismic import vertical_force_excitations
from sigpipe.algorithms.forward.waveform.modal import modes, paths
from sigpipe.algorithms.forward.waveform.modal.modes import (
    Q_REFERENCE_FREQUENCY_HZ,
    attenuated_velocities,
)
from sigpipe.algorithms.forward.waveform.modal.paths import phase_velocities

# Task 1's soil: interfaces at 2 and 6 m over a stiff half-space. Its mode 1 begins near 12.5 Hz and
# its mode 2 near 21.5 Hz, so both have a cut-off inside the wavelet's band.
SOIL = layered(
    thicknesses_m=(2.0, 4.0, 10.0),
    shear_velocities_m_per_s=(150.0, 250.0, 600.0),
    compressional_velocities_m_per_s=(400.0, 600.0, 1_400.0),
    densities_kg_per_m3=(1_700.0, 1_800.0, 2_000.0),
)


def gamma_of(quality_factor: float) -> float:
    """Kjartansson's gamma: the phase velocity goes as the frequency to this power."""
    return float(np.arctan(1 / quality_factor) / np.pi)


def test_attenuated_velocities_are_kjartansson_s_constant_q() -> None:
    frequencies_hz = np.array([1.0, 5.0, 10.0, 35.0, 100.0, 120.0])
    elastic = np.array([500.0, 400.0, 300.0, np.nan, 200.0, 150.0])
    for quality_factor in (10.0, 30.0, 100.0):
        gamma = (
            np.arctan(1 / quality_factor) / np.pi
        )  # the phase velocity goes as the frequency^gamma
        expected = elastic * (frequencies_hz / Q_REFERENCE_FREQUENCY_HZ) ** gamma
        np.testing.assert_allclose(
            attenuated_velocities(elastic, frequencies_hz, quality_factor), expected
        )
    assert (
        Q_REFERENCE_FREQUENCY_HZ == 10.0
    )  # inside GRID_FREQUENCIES_HZ: the elastic velocity there
    at_30 = attenuated_velocities(elastic, frequencies_hz, 30.0) / elastic
    assert at_30[2] == 1.0 and at_30[4] == pytest.approx(1.0247, abs=1e-4)  # 2.5 % at 100 Hz
    assert np.isnan(at_30[3])
    for quality_factor, asked in ((0.0, frequencies_hz), (30.0, np.array([0.0, 10.0]))):
        with pytest.raises(ValueError, match=r"quality_factor|frequencies"):
            attenuated_velocities(np.ones(asked.size), asked, quality_factor)


def test_a_half_spaces_wavenumber_is_kjartanssons() -> None:
    # Where the group velocity is the phase velocity, the wavenumber is Kjartansson's:
    # k = 2π·f·S·(f/10)^-gamma·(1 - i·tan(π·gamma/2)).
    frequencies_hz = np.array([1.0, 5.0, 10.0, 35.0, 120.0])
    slowness_s_per_m = np.full(frequencies_hz.size, 1 / 279.75)
    for quality_factor in (10.0, 30.0, 100.0):
        gamma = gamma_of(quality_factor)
        expected = (
            2
            * np.pi
            * frequencies_hz
            * slowness_s_per_m
            * (frequencies_hz / 10.0) ** -gamma
            * (1 - 1j * np.tan(np.pi * gamma / 2))
        )
        np.testing.assert_allclose(
            modes.wavenumbers(slowness_s_per_m, slowness_s_per_m, frequencies_hz, quality_factor),
            expected,
        )


def test_the_wavenumber_reads_the_curves_at_the_shifted_frequency() -> None:
    # One Q in every layer gives every velocity Kjartansson's factor: the mode at f is the elastic
    # one at f_s = f·(f/10)^-gamma, its velocity times the factor; its damping goes by the elastic
    # group velocity there. On SOIL, dispersive, that is not the elastic mode 0 at f attenuated.
    quality_factor, frequencies_hz = 10.0, np.linspace(5.0, 60.0, 111)
    gamma = gamma_of(quality_factor)
    shifted = modes.shifted_frequencies(frequencies_hz, quality_factor)
    np.testing.assert_allclose(
        shifted, frequencies_hz * (frequencies_hz / Q_REFERENCE_FREQUENCY_HZ) ** -gamma
    )
    velocities_m_per_s, group_velocities_m_per_s = (
        phase_velocities(SOIL, 0, shifted),
        paths.group_velocities(SOIL, 0, shifted),
    )
    wavenumbers_rad_per_m = modes.wavenumbers(
        1 / velocities_m_per_s, 1 / group_velocities_m_per_s, frequencies_hz, quality_factor
    )
    np.testing.assert_allclose(
        np.real(wavenumbers_rad_per_m), 2 * np.pi * shifted / velocities_m_per_s
    )
    np.testing.assert_allclose(
        np.imag(wavenumbers_rad_per_m),
        -2 * np.pi * shifted * np.tan(np.pi * gamma / 2) / group_velocities_m_per_s,
    )
    attenuated = modes.attenuated_phase_velocities(SOIL, 0, frequencies_hz, quality_factor)
    np.testing.assert_allclose(
        2 * np.pi * frequencies_hz / np.real(wavenumbers_rad_per_m), attenuated
    )
    np.testing.assert_allclose(
        attenuated, (frequencies_hz / Q_REFERENCE_FREQUENCY_HZ) ** gamma * velocities_m_per_s
    )
    at_f = attenuated_velocities(
        phase_velocities(SOIL, 0, frequencies_hz), frequencies_hz, quality_factor
    )
    assert np.abs(attenuated / at_f - 1).max() > 0.01


def test_a_mode_fades_in_and_out_where_it_exists() -> None:
    frequencies_hz = np.arange(1.0, 120.25, 0.25)
    exists = (frequencies_hz >= 10.0) & (
        frequencies_hz <= 100.0
    )  # a mode from 10 Hz, gone above 100 Hz
    weight = modes._fades(exists, frequencies_hz)  # pyright: ignore[reportPrivateUsage]
    assert not weight[~exists].any()
    np.testing.assert_allclose(
        weight[(frequencies_hz > 20.0) & (frequencies_hz < 30.0)], 1.0, atol=0.01
    )
    # In over a fifth of 10 Hz, out over a fifth of 100 Hz, each from 0 at its edge.
    assert weight[exists][0] < 0.01 and weight[exists][-1] < 0.01
    assert np.all(np.diff(weight[exists & (frequencies_hz <= 15.0)]) > 0)
    assert np.all(np.diff(weight[exists & (frequencies_hz >= 40.0)]) < 0)


def test_a_modes_green_function_is_a_vertical_point_forces() -> None:
    # A mode's wave on the surface at r per unit excitation, a vertical point force's (Aki and
    # Richards, 2002, §7.4): -i·H0⁽²⁾(kr), causal and cylindrical; its far field
    # √(2/(πkr))·e^(-i(kr + π/4)), the force's half-integral spread as 1/√r.
    frequencies_hz = np.array([5.0, 20.0, 40.0])
    slowness_s_per_m = np.full(frequencies_hz.size, 1 / 200.0)
    wavenumbers_rad_per_m = modes.wavenumbers(
        slowness_s_per_m, slowness_s_per_m, frequencies_hz, 30.0
    )
    for distance_m in (0.5, 20.0, 400.0):
        np.testing.assert_allclose(
            modes.green(wavenumbers_rad_per_m, distance_m),
            -1j * hankel2(0, wavenumbers_rad_per_m * distance_m),
        )
        np.testing.assert_allclose(
            modes.green(wavenumbers_rad_per_m, distance_m, far_field=True),
            np.sqrt(2 / (np.pi * wavenumbers_rad_per_m * distance_m))
            * np.exp(-1j * (wavenumbers_rad_per_m * distance_m + np.pi / 4)),
        )


def test_q_scales_a_modes_excitation_as_its_moduli() -> None:
    # One Q gives every velocity at f the factor s = (f / 10)^gamma: the ground at f is the
    # elastic one s times as fast, whose modes at f are the elastic ground's at the shifted
    # frequency f / s, its moduli s² times: its excitation is the elastic one there over s².
    quality_factor = 10.0
    frequencies_hz = np.array([4.0, 12.0, 30.0, 60.0])
    shifted = modes.shifted_frequencies(frequencies_hz, quality_factor)
    attenuated = modes.attenuated_excitations(
        vertical_force_excitations(SOIL, shifted, mode=0), frequencies_hz, quality_factor
    )
    for frequency_hz, excitation_m_per_n in zip(
        frequencies_hz.tolist(), attenuated.tolist(), strict=True
    ):
        factor = (frequency_hz / Q_REFERENCE_FREQUENCY_HZ) ** gamma_of(quality_factor)
        faster = SOIL.replace(
            shear_velocities_m_per_s=SOIL.shear_velocities_m_per_s * factor,
            compressional_velocities_m_per_s=SOIL.compressional_velocities_m_per_s * factor,
        )
        expected = vertical_force_excitations(faster, [frequency_hz], mode=0)[0]
        assert excitation_m_per_n == pytest.approx(expected, rel=1e-8)
    with pytest.raises(ValueError, match="quality_factor"):
        modes.attenuated_excitations(attenuated, frequencies_hz, 0.0)
