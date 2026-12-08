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
    Q_REFERENCE_FREQUENCY,
    attenuated_velocities,
)
from sigpipe.algorithms.forward.waveform.modal.paths import phase_velocities

# Task 1's soil: interfaces at 2 and 6 m over a stiff half-space. Its mode 1 begins near 12.5 Hz and
# its mode 2 near 21.5 Hz, so both have a cut-off inside the wavelet's band.
SOIL = layered(
    thicknesses=(2.0, 4.0, 10.0),
    shear_velocities=(150.0, 250.0, 600.0),
    compressional_velocities=(400.0, 600.0, 1_400.0),
    densities=(1_700.0, 1_800.0, 2_000.0),
)


def gamma_of(quality_factor: float) -> float:
    """Kjartansson's gamma: the phase velocity goes as the frequency to this power."""
    return float(np.arctan(1 / quality_factor) / np.pi)


def test_attenuated_velocities_are_kjartansson_s_constant_q() -> None:
    frequencies = np.array([1.0, 5.0, 10.0, 35.0, 100.0, 120.0])
    elastic = np.array([500.0, 400.0, 300.0, np.nan, 200.0, 150.0])
    for quality_factor in (10.0, 30.0, 100.0):
        gamma = (
            np.arctan(1 / quality_factor) / np.pi
        )  # the phase velocity goes as the frequency^gamma
        expected = elastic * (frequencies / Q_REFERENCE_FREQUENCY) ** gamma
        np.testing.assert_allclose(
            attenuated_velocities(elastic, frequencies, quality_factor), expected
        )
    assert Q_REFERENCE_FREQUENCY == 10.0  # inside GRID: the elastic velocity there
    at_30 = attenuated_velocities(elastic, frequencies, 30.0) / elastic
    assert at_30[2] == 1.0 and at_30[4] == pytest.approx(1.0247, abs=1e-4)  # 2.5 % at 100 Hz
    assert np.isnan(at_30[3])
    for quality_factor, asked in ((0.0, frequencies), (30.0, np.array([0.0, 10.0]))):
        with pytest.raises(ValueError, match=r"quality_factor|frequencies"):
            attenuated_velocities(np.ones(asked.size), asked, quality_factor)


def test_a_half_spaces_wavenumber_is_kjartanssons() -> None:
    # Where the group velocity is the phase velocity, the wavenumber is Kjartansson's:
    # k = 2π·f·S·(f/10)^-gamma·(1 - i·tan(π·gamma/2)).
    frequencies = np.array([1.0, 5.0, 10.0, 35.0, 120.0])
    slowness = np.full(frequencies.size, 1 / 279.75)
    for quality_factor in (10.0, 30.0, 100.0):
        gamma = gamma_of(quality_factor)
        expected = (
            2
            * np.pi
            * frequencies
            * slowness
            * (frequencies / 10.0) ** -gamma
            * (1 - 1j * np.tan(np.pi * gamma / 2))
        )
        np.testing.assert_allclose(
            modes.wavenumbers(slowness, slowness, frequencies, quality_factor), expected
        )


def test_the_wavenumber_reads_the_curves_at_the_shifted_frequency() -> None:
    # One Q in every layer gives every velocity Kjartansson's factor: the mode at f is the elastic
    # one at f_s = f·(f/10)^-gamma, its velocity times the factor; its damping goes by the elastic
    # group velocity there. On SOIL, dispersive, that is not the elastic mode 0 at f attenuated.
    quality_factor, frequencies = 10.0, np.linspace(5.0, 60.0, 111)
    gamma = gamma_of(quality_factor)
    shifted = modes.shifted_frequencies(frequencies, quality_factor)
    np.testing.assert_allclose(
        shifted, frequencies * (frequencies / Q_REFERENCE_FREQUENCY) ** -gamma
    )
    velocities, group_velocities = (
        phase_velocities(SOIL, 0, shifted),
        paths.group_velocities(SOIL, 0, shifted),
    )
    wavenumbers = modes.wavenumbers(
        1 / velocities, 1 / group_velocities, frequencies, quality_factor
    )
    np.testing.assert_allclose(np.real(wavenumbers), 2 * np.pi * shifted / velocities)
    np.testing.assert_allclose(
        np.imag(wavenumbers), -2 * np.pi * shifted * np.tan(np.pi * gamma / 2) / group_velocities
    )
    attenuated = modes.attenuated_phase_velocities(SOIL, 0, frequencies, quality_factor)
    np.testing.assert_allclose(2 * np.pi * frequencies / np.real(wavenumbers), attenuated)
    np.testing.assert_allclose(
        attenuated, (frequencies / Q_REFERENCE_FREQUENCY) ** gamma * velocities
    )
    at_f = attenuated_velocities(
        phase_velocities(SOIL, 0, frequencies), frequencies, quality_factor
    )
    assert np.abs(attenuated / at_f - 1).max() > 0.01


def test_a_mode_fades_in_and_out_where_it_exists() -> None:
    frequencies = np.arange(1.0, 120.25, 0.25)
    exists = (frequencies >= 10.0) & (frequencies <= 100.0)  # a mode from 10 Hz, gone above 100 Hz
    weight = modes._fades(exists, frequencies)  # pyright: ignore[reportPrivateUsage]
    assert not weight[~exists].any()
    np.testing.assert_allclose(weight[(frequencies > 20.0) & (frequencies < 30.0)], 1.0, atol=0.01)
    # In over a fifth of 10 Hz, out over a fifth of 100 Hz, each from 0 at its edge.
    assert weight[exists][0] < 0.01 and weight[exists][-1] < 0.01
    assert np.all(np.diff(weight[exists & (frequencies <= 15.0)]) > 0)
    assert np.all(np.diff(weight[exists & (frequencies >= 40.0)]) < 0)


def test_a_modes_green_function_is_a_vertical_point_forces() -> None:
    # A mode's wave on the surface at r per unit excitation, a vertical point force's (Aki and
    # Richards, 2002, §7.4): -i·H0⁽²⁾(kr), causal and cylindrical; its far field
    # √(2/(πkr))·e^(-i(kr + π/4)), the force's half-integral spread as 1/√r.
    frequencies = np.array([5.0, 20.0, 40.0])
    slowness = np.full(frequencies.size, 1 / 200.0)
    wavenumbers = modes.wavenumbers(slowness, slowness, frequencies, 30.0)
    for distance in (0.5, 20.0, 400.0):
        np.testing.assert_allclose(
            modes.green(wavenumbers, distance), -1j * hankel2(0, wavenumbers * distance)
        )
        np.testing.assert_allclose(
            modes.green(wavenumbers, distance, far_field=True),
            np.sqrt(2 / (np.pi * wavenumbers * distance))
            * np.exp(-1j * (wavenumbers * distance + np.pi / 4)),
        )


def test_q_scales_a_modes_excitation_as_its_moduli() -> None:
    # One Q gives every velocity at f the factor s = (f / 10)^gamma: the ground at f is the
    # elastic one s times as fast, whose modes at f are the elastic ground's at the shifted
    # frequency f / s, its moduli s² times: its excitation is the elastic one there over s².
    quality_factor = 10.0
    frequencies = np.array([4.0, 12.0, 30.0, 60.0])
    shifted = modes.shifted_frequencies(frequencies, quality_factor)
    attenuated = modes.attenuated_excitations(
        vertical_force_excitations(SOIL, shifted, mode=0), frequencies, quality_factor
    )
    for frequency, excitation in zip(frequencies.tolist(), attenuated.tolist(), strict=True):
        factor = (frequency / Q_REFERENCE_FREQUENCY) ** gamma_of(quality_factor)
        faster = SOIL.replace(
            shear_velocities=SOIL.shear_velocities * factor,
            compressional_velocities=SOIL.compressional_velocities * factor,
        )
        expected = vertical_force_excitations(faster, [frequency], mode=0)[0]
        assert excitation == pytest.approx(expected, rel=1e-8)
    with pytest.raises(ValueError, match="quality_factor"):
        modes.attenuated_excitations(attenuated, frequencies, 0.0)
