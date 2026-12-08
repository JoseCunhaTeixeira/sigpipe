"""The passive records (algorithms.forward.waveform.modal.passive): distant noise sources, and a
passing vehicle, whose waves travel through the line's ground along its modes, with the modal shots'
constant Q. Their records follow the line's true (attenuated) mode 0, the vehicle's with the delay
and the Doppler of its motion; a seed gives the same records."""

import math
from typing import Any

import numpy as np
import pytest
from layered_grounds import layered, layers_of, varying

from sigpipe.algorithms.dispersion.imaging.phase_shift import phase_shift
from sigpipe.algorithms.forward.dispersion.seismic import vertical_force_excitations
from sigpipe.algorithms.forward.waveform.modal import passive
from sigpipe.algorithms.forward.waveform.modal.modes import (
    attenuated_excitations,
    attenuated_phase_velocities,
    attenuated_velocities,
    green,
    mode_weights,
    shifted_frequencies,
    wavenumbers,
)
from sigpipe.algorithms.forward.waveform.modal.passive import passive_record, vehicle_record
from sigpipe.algorithms.forward.waveform.modal.paths import (
    GRID_FREQUENCIES_HZ,
    excitations,
    group_velocities,
    path_slowness,
    phase_velocities,
)
from sigpipe.objects.forward.modeling import PassiveField
from sigpipe.objects.grounds.ground import LateralChange, LineGround
from sigpipe.objects.grounds.velocity_model import VelocityModel

# Soft soil 15 m deep over a stiffer half-space: its mode 0 runs from 30 m wavelengths at 10 Hz to
# 5 m at 40 Hz, within the spread and above its spatial Nyquist; its mode 1 begins at 9 Hz, and its
# slowest waves (mode 0's group velocity near 21 Hz) travel at 179 m/s.
DEEP_SOIL = layered((5.0, 10.0, 10.0), (220.0, 300.0, 450.0), (550.0, 700.0, 1_100.0), (1_750.0, 1_850.0, 2_000.0))  # fmt: skip
# The shots' soil: interfaces at 2 and 6 m over a stiff half-space, its mode 1 from 12.5 Hz, its
# slowest waves (mode 0's group velocity near 20 Hz) at 98 m/s.
SOIL = layered((2.0, 4.0, 10.0), (150.0, 250.0, 600.0), (400.0, 600.0, 1_400.0), (1_700.0, 1_800.0, 2_000.0))  # fmt: skip
# A half-space: mode 0 at 0.9325 Vs at every frequency (vp/vs = 2), no higher mode.
HALF_SPACE = layered((10.0, 10.0), (300.0, 300.0), (600.0, 600.0), (1_800.0, 1_800.0))
RAYLEIGH = 0.9325 * 300.0
RECEIVERS = np.arange(24) * 2.0
SAMPLING_FREQUENCY_HZ = 500.0
QUALITY_FACTOR = 30.0
EVERY_DIRECTION = PassiveField(
    source_count=100,
    min_distance_m=100.0,
    max_distance_m=150.0,
    azimuth_spread_degrees=360.0,
    azimuth_degrees=0.0,
    min_frequency_hz=5.0,
    max_frequency_hz=50.0,
)
# From beyond the line's start (azimuth 180), within 15 degrees of its axis.
FROM_THE_START = EVERY_DIRECTION.replace(azimuth_spread_degrees=30.0, azimuth_degrees=180.0)


def uniform(ground: VelocityModel) -> LineGround:
    return LineGround(
        change=LateralChange.NONE, left=ground, right=ground, change_start_m=0.0, change_end_m=0.0
    )


def fault_at(position_m: float) -> LineGround:
    """DEEP_SOIL until a fault at `position_m` (m), SOIL after it."""
    return LineGround(
        change=LateralChange.FAULT,
        left=DEEP_SOIL,
        right=SOIL,
        change_start_m=position_m,
        change_end_m=position_m,
    )


def correlations(
    traces: np.ndarray, band: tuple[float, float] = (5.0, 50.0), segment_duration_s: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """The correlations of each receiver with the first, as a passive pipeline makes them: the
    record cut into segments, each whitened in `band`, correlated without wrapping, and stacked.
    Their causal and acausal parts, each from lag 0 to the segment's length."""
    segment_sample_count = round(segment_duration_s * SAMPLING_FREQUENCY_HZ)
    kept = traces[:, : traces.shape[1] // segment_sample_count * segment_sample_count]
    segments = kept.reshape(traces.shape[0], -1, segment_sample_count)
    spectra = np.fft.rfft(segments, axis=2)
    frequencies_hz = np.fft.rfftfreq(segment_sample_count, 1 / SAMPLING_FREQUENCY_HZ)
    inside = (frequencies_hz >= band[0]) & (frequencies_hz <= band[1])
    whitened = np.fft.irfft(
        np.where(inside, spectra / (np.abs(spectra) + 1e-300), 0.0), segment_sample_count, axis=2
    )
    padded = np.fft.rfft(whitened, n=2 * segment_sample_count, axis=2)
    full = np.fft.irfft(
        (padded * np.conj(padded[:1])).sum(axis=1), 2 * segment_sample_count, axis=1
    )
    causal = full[:, :segment_sample_count]
    return causal, np.concatenate((full[:, :1], full[:, :-segment_sample_count:-1]), axis=1)


def ridge(
    correlation: np.ndarray, min_frequency_hz: float = 10.0, max_frequency_hz: float = 40.0
) -> tuple[np.ndarray, np.ndarray]:
    """The frequencies (Hz) and velocities (m/s) of the phase-shift image's maximum of
    `correlation`."""
    frequencies_hz, velocities_m_per_s, image = phase_shift(
        correlation, SAMPLING_FREQUENCY_HZ, RECEIVERS - RECEIVERS[0],
        min_frequency_hz=min_frequency_hz, max_frequency_hz=max_frequency_hz,
        min_velocity_m_per_s=50.0, max_velocity_m_per_s=1_000.0, velocity_count=1_901,
    )  # fmt: skip
    return frequencies_hz, velocities_m_per_s[image.argmax(axis=1)]


def off_mode_0(
    ground: VelocityModel,
    frequencies_hz: np.ndarray,
    picked: np.ndarray,
    quality_factor: float = QUALITY_FACTOR,
) -> float:
    """The median relative distance of `picked` from the ground's true (attenuated) mode 0."""
    true = attenuated_phase_velocities(ground, 0, frequencies_hz, quality_factor)
    return float(np.median(np.abs(picked / true - 1)))


def field_traces(
    field: PassiveField = EVERY_DIRECTION,
    line: LineGround | None = None,
    duration_s: float = 30.0,
    seed: int = 0,
    path_step_m: float = 1.0,
) -> np.ndarray:
    return passive_record(
        uniform(DEEP_SOIL) if line is None else line,
        RECEIVERS,
        SAMPLING_FREQUENCY_HZ,
        duration_s,
        field,
        np.random.default_rng(seed),
        quality_factor=QUALITY_FACTOR,
        quantity="displacement",
        path_step_m=path_step_m,
    )


def vehicle_traces(
    speed_m_per_s: float = 20.0,
    line: LineGround | None = None,
    duration_s: float = 10.0,
    seed: int = 0,
    **keywords: float | str,
) -> np.ndarray:
    return vehicle_record(
        uniform(DEEP_SOIL) if line is None else line,
        RECEIVERS,
        SAMPLING_FREQUENCY_HZ,
        duration_s,
        speed_m_per_s,
        np.random.default_rng(seed),
        **{"quality_factor": QUALITY_FACTOR, "quantity": "displacement", **keywords},  # pyright: ignore[reportArgumentType]
    )


def lag(first: np.ndarray, second: np.ndarray, most: float) -> float:
    """The lag (s) of trace `first` behind trace `second` that best aligns them, within ±most
    (s), to a fraction of a sample (the correlation's peak, fitted by a parabola)."""
    sample_count = first.size
    spectrum = np.fft.rfft(first, 2 * sample_count) * np.conj(np.fft.rfft(second, 2 * sample_count))
    correlation = np.fft.irfft(spectrum, 2 * sample_count)
    most_samples = round(most * SAMPLING_FREQUENCY_HZ)
    lags = np.concatenate((np.arange(-most_samples, 0), np.arange(most_samples + 1)))
    values = correlation[lags]
    peak = int(np.argmax(values))
    shift = 0.0
    if 0 < peak < lags.size - 1:
        left, middle, right = values[peak - 1], values[peak], values[peak + 1]
        shift = 0.5 * (left - right) / (left - 2 * middle + right)
    return float((lags[peak] + shift) / SAMPLING_FREQUENCY_HZ)


# --- the distant noise field


def test_isotropic_noise_correlations_follow_the_true_mode_0() -> None:
    # 120 s, 24 receivers 2 m apart, 100 sources from every direction, 500 Hz: the correlations
    # of each receiver with the first, stacked over 1 s segments (both sides: the sources lie
    # all round), then phase-shifted. An isotropic field's correlations converge slowly (their
    # coherence decays as J0(kx), about 0.13 on the far traces at 30 Hz): 30 s leaves the
    # ridge's median within 5 % in 22 draws of 30, 120 s in 28.
    causal, acausal = correlations(field_traces(duration_s=120.0))
    frequencies_hz, picked = ridge(causal + acausal)
    assert off_mode_0(DEEP_SOIL, frequencies_hz, picked) < 0.05


def test_one_sided_noise_still_makes_records_and_lopsided_correlations() -> None:
    traces = field_traces(FROM_THE_START)
    assert np.isfinite(traces).all() and traces.std() > 0
    # Its waves travel towards the line's end: they reach the first receiver first, so the
    # correlations hold them at positive lags, and the truth still holds on that side.
    causal, acausal = correlations(traces)
    far = slice(12, None)
    assert (causal[far] ** 2).sum() > 5 * (acausal[far] ** 2).sum()
    frequencies_hz, picked = ridge(causal)
    assert off_mode_0(DEEP_SOIL, frequencies_hz, picked) < 0.03
    # From beyond the line's end, the other side.
    causal, acausal = correlations(field_traces(FROM_THE_START.replace(azimuth_degrees=0.0)))
    assert (acausal[far] ** 2).sum() > 5 * (causal[far] ** 2).sum()


def test_a_source_s_azimuth_is_the_direction_it_lies_in_from_the_line_s_middle() -> None:
    def lag_of_the_last_receiver(azimuth_degrees: float) -> float:
        field = EVERY_DIRECTION.replace(
            source_count=1,
            min_distance_m=200.0,
            max_distance_m=200.0,
            azimuth_spread_degrees=0.0,
            azimuth_degrees=azimuth_degrees,
        )
        traces = field_traces(field, duration_s=10.0)
        return lag(traces[-1], traces[0], most=0.5)

    # Beyond the start (180), the waves reach the last receiver 46 m after the first (0.15 to
    # 0.25 s at the soil's velocities); beyond the end (0), before it; abeam (90, 270), with it.
    assert lag_of_the_last_receiver(180.0) > 0.1
    assert lag_of_the_last_receiver(0.0) < -0.1
    assert abs(lag_of_the_last_receiver(90.0)) < 0.01
    assert abs(lag_of_the_last_receiver(270.0)) < 0.01


def test_a_mode_with_a_cut_off_leaves_no_nan_and_is_in_the_records() -> None:
    assert np.isnan(
        phase_velocities(SOIL, 1, GRID_FREQUENCIES_HZ)
    ).any()  # Mode 1 has a cut-off in the band
    traces = field_traces(line=uniform(SOIL), duration_s=10.0)
    assert np.isfinite(traces).all() and traces.std() > 0


def test_a_source_among_the_receivers_is_floored_at_half_a_spacing() -> None:
    near = EVERY_DIRECTION.replace(source_count=20, min_distance_m=0.0, max_distance_m=3.0)
    traces = field_traces(near, duration_s=10.0)
    assert np.isfinite(traces).all()
    rms = np.sqrt((traces**2).mean(axis=1))
    assert rms[10:14].mean() > rms[[0, -1]].mean()  # the receivers nearest the sources loudest


def test_a_record_has_an_rms_of_1_and_a_seed_gives_the_same_record() -> None:
    traces = field_traces(duration_s=10.0)
    assert traces.shape == (24, 5_000) and traces.dtype == np.float64
    assert np.sqrt((traces**2).mean()) == pytest.approx(1.0)
    assert np.array_equal(traces, field_traces(duration_s=10.0))
    assert not np.array_equal(traces, field_traces(duration_s=10.0, seed=1))


def test_each_source_s_spectrum_is_its_own() -> None:
    # A source at one place, drawn again: only its spectrum changes, and the record's with it
    # (its tilt alone scales 10-20 Hz against 30-40 Hz by a fifth to five).
    field = EVERY_DIRECTION.replace(
        source_count=1,
        min_distance_m=150.0,
        max_distance_m=150.0,
        azimuth_spread_degrees=0.0,
        azimuth_degrees=180.0,
    )

    def low_over_high(seed: int) -> float:
        traces = field_traces(field, duration_s=10.0, seed=seed)
        # per 10 Hz
        power = (np.abs(np.fft.rfft(traces[0])) ** 2)[:2_500].reshape(-1, 100).sum(axis=1)
        return float(power[1] / power[3])  # 10-20 Hz over 30-40 Hz

    ratios = [low_over_high(seed) for seed in range(4)]
    assert max(ratios) > 2 * min(ratios)


# One source 150 m beyond the line's start (at x = -127 m), on SOIL: its record's spectrum at the
# first receiver and the last (127 and 173 m from it) over the band's bins, its band frequencies,
# and the waves of a vertical force there, by the definition.
ONE_SOURCE = EVERY_DIRECTION.replace(
    source_count=1,
    min_distance_m=150.0,
    max_distance_m=150.0,
    azimuth_spread_degrees=0.0,
    azimuth_degrees=180.0,
)


def _one_source() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    traces = passive_record(
        uniform(SOIL), RECEIVERS, SAMPLING_FREQUENCY_HZ, 10.0, ONE_SOURCE, np.random.default_rng(0),
        quality_factor=QUALITY_FACTOR, quantity="displacement",
    )  # fmt: skip
    frequencies_hz = np.fft.rfftfreq(traces.shape[1], 1 / SAMPLING_FREQUENCY_HZ)
    bins = np.flatnonzero((frequencies_hz >= 5.0) & (frequencies_hz <= 50.0))
    band_hz = frequencies_hz[bins]
    return np.fft.rfft(traces[[0, 23]], axis=1)[:, bins], band_hz, _waves(band_hz)


def _waves(band: np.ndarray) -> np.ndarray:
    """Each mode's excitation (its source's and its receiver's columns') times its far-field
    Green's function, summed over modes 0 and 1, read from GRID_FREQUENCIES_HZ at the shifted
    frequencies, at 127 and 173 m (rows) and the frequencies `band` (columns)."""
    grid, shift = passive._shifted_onto_grid(band, QUALITY_FACTOR)  # pyright: ignore[reportPrivateUsage]
    distances_m = np.array([[127.0], [173.0]])
    waves = np.zeros((2, band.size), dtype=np.complex128)
    for mode in (0, 1):
        slowness_s_per_m, group = (
            passive._between(values, *shift)  # pyright: ignore[reportPrivateUsage]
            for values in slownesses_at(SOIL, mode, grid)
        )
        excited = attenuated_excitations(
            passive._between(excitations(SOIL, mode, grid), *shift),  # pyright: ignore[reportPrivateUsage]
            band,
            QUALITY_FACTOR,
        )
        exists = np.isfinite(slowness_s_per_m)
        wavenumber_values_rad_per_m = wavenumbers(
            slowness_s_per_m[exists], group[exists], band[exists], QUALITY_FACTOR
        )
        waves[:, exists] += (
            mode_weights(slowness_s_per_m, band)[exists]
            * excited[exists]
            * green(wavenumber_values_rad_per_m, distances_m, far_field=True)
        )
    return waves


def test_a_fields_modes_are_mixed_as_a_vertical_force_excites_them() -> None:
    # A source's waves at two receivers, whatever its noise: their spectra's ratio is that of its
    # waves there.
    spectra, _, waves = _one_source()
    strong = np.abs(spectra[0]) > 0.1 * np.abs(spectra[0]).max()
    np.testing.assert_allclose(
        (spectra[1] / spectra[0])[strong], (waves[1] / waves[0])[strong], rtol=1e-9
    )


def test_a_field_sources_force_is_its_noises_half_integral() -> None:
    # As a shot's force is its wavelet's: the record is the source's noise (its draws replayed:
    # its azimuth's, its distance's and its tilt's, then its noise's) times (i2πf)^-1/2 times its
    # waves, to the record's one real scale (its RMS of 1).
    spectra, band, waves = _one_source()
    replayed = np.random.default_rng(0)
    replayed.random(1)  # the azimuth's draw
    replayed.uniform(150.0, 150.0, 1)  # the distance's
    (tilt,) = replayed.uniform(-1.0, 1.0, 1)
    shape = (band / math.sqrt(5.0 * 50.0)) ** tilt
    noise = (shape / math.sqrt(float(np.mean(shape**2)))) * (
        replayed.standard_normal(band.size) + 1j * replayed.standard_normal(band.size)
    )
    expected = noise * (2j * np.pi * band) ** -0.5 * waves[0]
    strong = np.abs(expected) > 0.1 * np.abs(expected).max()
    scales = spectra[0][strong] / expected[strong]
    assert scales[0].real > 0
    np.testing.assert_allclose(scales, scales[0].real, rtol=1e-9)


def test_a_vehicles_force_is_its_noises_half_integral() -> None:
    # As a shot's force is its wavelet's: the record is the waves of the vehicle's noise (its draw
    # replayed) times (i2πf)^-1/2, scaled as the module says.
    traces = vehicle_record(
        uniform(SOIL), RECEIVERS, SAMPLING_FREQUENCY_HZ, 2.0, 10.0, np.random.default_rng(5),
        quality_factor=QUALITY_FACTOR, quantity="displacement", pass_time_s=1.0,
    )  # fmt: skip
    track = passive._track(  # pyright: ignore[reportPrivateUsage]
        uniform(SOIL), RECEIVERS, 2.0, SAMPLING_FREQUENCY_HZ, 2.0, 10.0, QUALITY_FACTOR, 0.0, 5.0,
        1.0, (5.0, 40.0), 1.0,
    )  # fmt: skip
    replayed = np.random.default_rng(5)
    noise = replayed.standard_normal(track.bins.size) + 1j * replayed.standard_normal(
        track.bins.size
    )
    force = noise * (2j * np.pi * track.bin_frequencies_hz) ** -0.5
    expected = passive._vehicle_waves(track, force, 0) / passive._still_rms(track, force, 0)  # pyright: ignore[reportPrivateUsage]
    np.testing.assert_allclose(traces, expected, rtol=0, atol=1e-12 * np.abs(expected).max())


# Paths from lattice point to lattice point (of a metre and of 0.75 m: beyond the span, across
# it, a point) and off them.
PATHS = ((-120.0, 3.0), (46.5, 0.0), (12.0, 33.75), (-0.75, 46.5), (17.25, 17.25), (-3.3, 30.1))


def test_a_path_s_slowness_is_path_slowness_s_integral_of_1_over_c() -> None:
    # The field and the vehicle read every path from mode 0's and mode 1's integrals along the
    # line, for all paths at once: a path's slowness is path_slowness's, the shots' and the
    # truth's.
    frequencies_hz = GRID_FREQUENCIES_HZ[
        (GRID_FREQUENCIES_HZ >= 5.0) & (GRID_FREQUENCIES_HZ <= 50.0)
    ]
    for line in (fault_at(23.4), varying(DEEP_SOIL, (10.0, 40.0))):
        alongs = passive._alongs(line, RECEIVERS, frequencies_hz, 1.0)  # pyright: ignore[reportPrivateUsage]
        for mode, along in enumerate(mode_along.phase for mode_along in alongs):
            for start, end in PATHS:
                expected = path_slowness(line, start, end, mode, frequencies_hz)
                got = along.mean(np.array([start]), np.array([end]))[0]
                np.testing.assert_allclose(got, expected, rtol=1e-11, err_msg=f"{start} to {end}")


def test_the_grounds_a_path_crosses_hold_the_water_table() -> None:
    # A line's two dry grounds are what its change is between: no path crosses them once the
    # table is under the line, only what `column` gives.
    stiffer = layered(
        SOIL.thicknesses_m,
        (170.0, 280.0, 650.0),
        SOIL.compressional_velocities_m_per_s,
        SOIL.densities_kg_per_m3,
    )
    line = LineGround(
        change=LateralChange.FAULT,
        left=SOIL,
        right=stiffer,
        change_start_m=23.0,
        change_end_m=23.0,
        water_table_depth_m=2.0,
    )
    crossed = passive._columns(line, RECEIVERS, 1.0)  # pyright: ignore[reportPrivateUsage]
    layers = {layers_of(one) for one in crossed}
    assert layers_of(line.left) not in layers and layers_of(line.right) not in layers
    assert layers_of(line.column(-1.0)) in layers and layers_of(line.column(100.0)) in layers
    # under the table at 2 m
    assert all(one.compressional_velocities_m_per_s[1] >= 1_500.0 for one in crossed)


def test_a_line_under_a_water_table_carries_its_waves_through_the_saturated_grounds() -> None:
    dry = fault_at(23.0)
    wet = dry.replace(water_table_depth_m=1.0)
    records = [field_traces(line=line, duration_s=4.0, seed=5) for line in (dry, wet)]
    assert np.isfinite(records[1]).all() and records[1].std() > 0
    assert not np.allclose(records[0], records[1])  # the saturated mode 0 is not the dry one


def test_a_path_s_slowness_is_path_slowness_s_integral_at_the_step_of_the_lattice() -> None:
    # With the records on a lattice of 0.75 m (receivers 1.5 m apart), the integral along x takes
    # the grounds of that lattice, and a path's slowness is path_slowness's at that step: the
    # field, the vehicle, the shots and the truth read one ground and one integral.
    frequencies_hz = GRID_FREQUENCIES_HZ[
        (GRID_FREQUENCIES_HZ >= 5.0) & (GRID_FREQUENCIES_HZ <= 50.0)
    ]
    step = 0.75
    for line in (fault_at(23.4), varying(DEEP_SOIL, (10.0, 40.0))):
        alongs = passive._alongs(line, RECEIVERS, frequencies_hz, step)  # pyright: ignore[reportPrivateUsage]
        for mode, along in enumerate(mode_along.phase for mode_along in alongs):
            first_m = along.first_position_m
            assert first_m / step == round(first_m / step) and first_m < 0.0  # on the lattice
            for start, end in PATHS:
                expected = path_slowness(line, start, end, mode, frequencies_hz, step)
                got = along.mean(np.array([start]), np.array([end]))[0]
                np.testing.assert_allclose(got, expected, rtol=1e-11, err_msg=f"{start} to {end}")


def test_the_grounds_a_path_crosses_are_those_of_the_lattice_it_is_given() -> None:
    gradual = varying(DEEP_SOIL, (10.0, 40.0))
    metres = {layers_of(one) for one in passive._columns(gradual, RECEIVERS, 1.0)}  # pyright: ignore[reportPrivateUsage]
    lattice = {layers_of(one) for one in passive._columns(gradual, RECEIVERS, 0.75)}  # pyright: ignore[reportPrivateUsage]
    # 17 steps of 0.75 m; and a metre
    on_it, between = layers_of(gradual.column(12.75)), layers_of(gradual.column(13.0))
    assert on_it in lattice and between not in lattice
    assert on_it not in metres and between in metres
    # A point past the span each way: the ends' grounds.
    assert layers_of(gradual.column(-0.75)) in lattice
    assert layers_of(gradual.column(46.5)) in lattice
    assert len(lattice) > len(metres) > 0


def test_a_step_changes_nothing_on_a_line_whose_ground_does_not_change() -> None:
    line = uniform(DEEP_SOIL)
    field = field_traces(line=line, duration_s=4.0, seed=5, path_step_m=0.75)
    default = field_traces(line=line, duration_s=4.0, seed=5)
    np.testing.assert_allclose(field, default, rtol=1e-9, atol=1e-9 * np.abs(default).max())
    for heading in (0.0, 90.0):
        records = [
            vehicle_traces(12.0, line, 4.0, 3, heading_degrees=heading, **step)
            for step in ({}, {"path_step_m": 0.75})
        ]
        np.testing.assert_allclose(
            records[1], records[0], rtol=1e-9, atol=1e-9 * np.abs(records[0]).max()
        )


def test_a_step_reaches_the_records_of_a_line_that_changes() -> None:
    fault = fault_at(23.4)
    field = [
        field_traces(line=fault, duration_s=4.0, seed=5, path_step_m=path_step_m)
        for path_step_m in (1.0, 0.75)  # the default's, and another
    ]
    # A step moves the fault in a path's average by less than itself: 2 % of the peak, measured.
    assert not np.array_equal(field[0], field[1])
    np.testing.assert_allclose(field[1], field[0], atol=0.06 * np.abs(field[0]).max())
    vehicle = [vehicle_traces(12.0, fault, 4.0, 3, **step) for step in ({}, {"path_step_m": 0.75})]
    assert not np.array_equal(vehicle[0], vehicle[1])
    np.testing.assert_allclose(vehicle[1], vehicle[0], atol=0.06 * np.abs(vehicle[0]).max())


@pytest.mark.parametrize("path_step_m", [0.0, -0.5, np.nan, np.inf])
def test_a_step_that_is_no_step_is_refused_before_any_draw(path_step_m: float) -> None:
    rng = np.random.default_rng(0)
    state = rng.bit_generator.state
    with pytest.raises(ValueError, match="path_step_m"):
        passive_record(
            uniform(DEEP_SOIL), RECEIVERS, SAMPLING_FREQUENCY_HZ, 2.0, EVERY_DIRECTION, rng,
            quality_factor=QUALITY_FACTOR, quantity="displacement", path_step_m=path_step_m,
        )  # fmt: skip
    with pytest.raises(ValueError, match="path_step_m"):
        vehicle_record(
            uniform(DEEP_SOIL), RECEIVERS, SAMPLING_FREQUENCY_HZ, 2.0, 10.0, rng,
            quality_factor=QUALITY_FACTOR, quantity="displacement", path_step_m=path_step_m,
        )  # fmt: skip
    assert rng.bit_generator.state == state


def test_a_path_through_a_ground_lacking_a_mode_lacks_it() -> None:
    # SOIL has no mode 1 below 12.5 Hz, DEEP_SOIL has from 9 Hz: a path crossing SOIL lacks it
    # there.
    fault = fault_at(30.0)
    frequencies_hz = GRID_FREQUENCIES_HZ[
        (GRID_FREQUENCIES_HZ >= 10.0) & (GRID_FREQUENCIES_HZ <= 20.0)
    ]
    mode_1 = passive._alongs(fault, RECEIVERS, frequencies_hz, 1.0)[1]  # pyright: ignore[reportPrivateUsage]
    along, group = mode_1.phase, mode_1.group
    both = along.mean(np.array([10.0, 10.0]), np.array([25.0, 40.0]))
    np.testing.assert_array_equal(
        np.isnan(both[1]), np.isnan(path_slowness(fault, 10.0, 40.0, 1, frequencies_hz))
    )
    assert np.isfinite(both[0]).all() and np.isnan(both[1]).any()
    groups = group.mean(np.array([10.0, 10.0]), np.array([25.0, 40.0]))
    np.testing.assert_array_equal(np.isnan(groups), np.isnan(both))  # its group slowness too


@pytest.mark.parametrize(
    ("changes", "said"),
    [
        pytest.param({"source_count": 0}, "source_count", id="no source"),
        pytest.param({"min_distance_m": -1.0}, "min_distance_m", id="a negative distance"),
        pytest.param(
            {"min_distance_m": 50.0, "max_distance_m": 10.0}, "distances", id="reversed distances"
        ),
        pytest.param({"max_distance_m": np.inf}, "max_distance_m", id="an infinite distance"),
        pytest.param(
            {"azimuth_spread_degrees": 400.0}, "azimuth_spread_degrees", id="past a full turn"
        ),
        pytest.param({"azimuth_spread_degrees": -1.0}, "azimuth_spread_degrees", id="negative"),
        pytest.param({"azimuth_degrees": np.nan}, "azimuth_degrees", id="no azimuth"),
        pytest.param(
            {"min_frequency_hz": 40.0, "max_frequency_hz": 5.0}, "band", id="a reversed band"
        ),
        pytest.param({"min_frequency_hz": 0.0}, "min_frequency_hz", id="a band from 0 Hz"),
    ],
)
def test_a_passive_field_refuses_what_has_no_meaning(changes: dict[str, object], said: str) -> None:
    with pytest.raises(ValueError, match=said):
        EVERY_DIRECTION.replace(**changes)


@pytest.mark.parametrize(
    ("arguments", "said"),
    [
        pytest.param({"receiver_positions_m": np.array([5.0])}, "receivers", id="one receiver"),
        pytest.param({"receiver_positions_m": np.zeros(3)}, "apart", id="receivers in one place"),
        pytest.param({"sampling_frequency_hz": 0.0}, "sampling_frequency_hz", id="no sampling"),
        pytest.param({"duration_s": 0.0}, "duration_s", id="no record"),
        pytest.param({"sampling_frequency_hz": 80.0}, "Nyquist", id="a band the sampling aliases"),
        pytest.param({"duration_s": 0.01}, "no frequency", id="a band the record cannot hold"),
        pytest.param({"quality_factor": 0.0}, "quality_factor", id="no quality factor"),
        pytest.param(
            {"field": EVERY_DIRECTION.replace(min_frequency_hz=0.5)},
            "modes' grid",
            id="a band below the modes' grid",
        ),
        pytest.param(
            {"field": EVERY_DIRECTION.replace(max_frequency_hz=150.0)},
            "modes' grid",
            id="a band above the modes' grid",
        ),
    ],
)
def test_a_passive_record_refuses_a_record_it_cannot_make_and_draws_nothing(
    arguments: dict[str, Any], said: str
) -> None:
    rng = np.random.default_rng(0)
    state = rng.bit_generator.state
    call: dict[str, Any] = {
        "ground": uniform(DEEP_SOIL),
        "receiver_positions_m": RECEIVERS,
        "sampling_frequency_hz": SAMPLING_FREQUENCY_HZ,
        "duration_s": 2.0,
        "field": EVERY_DIRECTION,
        "rng": rng,
        "quality_factor": QUALITY_FACTOR,
        "quantity": "displacement",
    } | arguments
    with pytest.raises(ValueError, match=said):
        passive_record(**call)
    assert rng.bit_generator.state == state


def test_a_field_too_far_for_its_band_is_refused_and_one_at_the_grid_s_top_is_made() -> None:
    # 10,000 km away, Q leaves nothing of any frequency: the record would be all zeros. The one
    # refusal that comes after the draws (the sources' places are drawn first).
    far = EVERY_DIRECTION.replace(source_count=3, min_distance_m=1e7, max_distance_m=1e7)
    with pytest.raises(ValueError, match="reached"):
        field_traces(far, duration_s=2.0)
    # A band of one frequency, at the modes' grid's top: the record still holds it.
    top = EVERY_DIRECTION.replace(source_count=5, min_frequency_hz=119.5, max_frequency_hz=120.0)
    traces = field_traces(top, duration_s=1.0)
    assert np.isfinite(traces).all() and traces.std() > 0


def test_a_field_s_band_edges_on_its_record_s_bins_are_kept() -> None:
    # The field reads the modes from the two grid frequencies around each of its bins: a band
    # whose edges fall on the record's bins (5.5 and 40.25 Hz, a quarter hertz off
    # GRID_FREQUENCIES_HZ, in a 4 s record) keeps both, and nothing outside them.
    field = EVERY_DIRECTION.replace(source_count=5, min_frequency_hz=5.5, max_frequency_hz=40.25)
    traces = field_traces(field, duration_s=4.0)
    spectrum = np.abs(np.fft.rfft(traces, axis=1)).sum(axis=0)
    frequencies_hz = np.fft.rfftfreq(traces.shape[1], 1 / SAMPLING_FREQUENCY_HZ)
    assert np.isfinite(traces).all()
    assert spectrum[frequencies_hz == 5.5][0] > 0 and spectrum[frequencies_hz == 40.25][0] > 0
    outside = (frequencies_hz < 5.5) | (frequencies_hz > 40.25)
    assert spectrum[outside].max() < 1e-9 * spectrum.max()


def test_a_line_without_mode_0_is_refused_before_any_draw(monkeypatch: pytest.MonkeyPatch) -> None:
    def nothing(_column: VelocityModel, _mode: int, frequencies_hz: np.ndarray) -> np.ndarray:
        return np.full(np.shape(frequencies_hz), np.nan)

    monkeypatch.setattr(passive, "phase_velocities", nothing)
    rng = np.random.default_rng(0)
    state = rng.bit_generator.state
    with pytest.raises(ValueError, match="Mode 0 must exist"):
        passive_record(
            uniform(DEEP_SOIL), RECEIVERS, SAMPLING_FREQUENCY_HZ, 2.0, EVERY_DIRECTION, rng,
            quality_factor=QUALITY_FACTOR, quantity="displacement",
        )  # fmt: skip
    with pytest.raises(ValueError, match="Mode 0 must exist"):
        vehicle_record(
            uniform(DEEP_SOIL), RECEIVERS, SAMPLING_FREQUENCY_HZ, 2.0, 10.0, rng,
            quality_factor=QUALITY_FACTOR, quantity="displacement",
        )  # fmt: skip
    assert rng.bit_generator.state == state


# --- the shots' waves, shared


def test_the_far_field_is_the_green_s_function_a_wavelength_or_more_away() -> None:
    frequencies_hz = np.array([5.0, 20.0, 40.0])
    slowness_s_per_m = np.full(frequencies_hz.size, 1 / 200.0)
    wavenumber_values_rad_per_m = wavenumbers(
        slowness_s_per_m, slowness_s_per_m, frequencies_hz, QUALITY_FACTOR
    )
    for distance_m in (20.0, 100.0, 400.0):
        exact = green(wavenumber_values_rad_per_m, distance_m)
        far = green(wavenumber_values_rad_per_m, distance_m, far_field=True)
        # its error is ~1/(8kr)
        assert np.all(
            np.abs(far / exact - 1) < 1 / (4 * np.abs(wavenumber_values_rad_per_m) * distance_m)
        )
    np.testing.assert_allclose(
        2 * np.pi * frequencies_hz / np.real(wavenumber_values_rad_per_m),
        attenuated_velocities(np.full(frequencies_hz.size, 200.0), frequencies_hz, QUALITY_FACTOR),
    )
    assert np.all(np.imag(wavenumber_values_rad_per_m) < 0)  # damped along its way


def test_mode_weights_fade_each_path_s_mode_where_it_begins() -> None:
    frequencies_hz = GRID_FREQUENCIES_HZ[
        (GRID_FREQUENCIES_HZ >= 5.0) & (GRID_FREQUENCIES_HZ <= 30.0)
    ]
    slowness_s_per_m = np.stack(
        [
            1 / phase_velocities(SOIL, 1, frequencies_hz),
            1 / phase_velocities(SOIL, 0, frequencies_hz),
        ]
    )
    weights = mode_weights(slowness_s_per_m, frequencies_hz)
    assert not weights[np.isnan(slowness_s_per_m)].any()
    first = int(np.flatnonzero(np.isfinite(slowness_s_per_m[0]))[0])
    assert weights[0, first] < 0.05 and weights[0, -1] > 0.999  # Mode 1 fades in from its cut-off
    assert (weights[1] == 1.0).all()  # Mode 0 exists all along: nothing to fade


# --- the vehicle


def energy_peaks(traces: np.ndarray, smoothing_duration_s: float = 0.5) -> np.ndarray:
    """Each trace's time (s) of its largest energy, smoothed over `smoothing_duration_s` (s)."""
    window = np.ones(round(smoothing_duration_s * SAMPLING_FREQUENCY_HZ))
    energy = np.array([np.convolve(trace**2, window, mode="same") for trace in traces])
    return energy.argmax(axis=1) / SAMPLING_FREQUENCY_HZ


def test_an_along_vehicle_passes_the_first_receiver_before_the_last() -> None:
    traces = vehicle_traces(20.0)  # abeam of the line's middle at 5 s
    peaks = energy_peaks(traces)
    assert peaks[0] < peaks[-1]
    # It passes the receivers at its speed: 46 m in 2.3 s.
    slope = np.polyfit(RECEIVERS, peaks, 1)[0]
    assert slope == pytest.approx(1 / 20.0, rel=0.25)
    assert energy_peaks(vehicle_traces(-20.0))[0] > peaks[0]  # the other way, the other end


def test_an_across_vehicle_reaches_the_receivers_nearest_its_crossing_first() -> None:
    # Heading 90: it crosses the line 5 m before its middle (x = 18 m, receiver 9) at 5 s. From
    # there its waves reach the receivers on both sides later, the farther the later: a V, not a
    # sweep. Read by the waveforms' delays around the crossing (not by the energy's peaks, about
    # dx / v wide, c / v times the delays), within 10 m of it: farther, the second's change of
    # the paths' lengths spreads the delay over a range a correlation peak cannot single out.
    traces = vehicle_traces(20.0, heading_degrees=90.0)
    around = slice(round(4.5 * SAMPLING_FREQUENCY_HZ), round(5.5 * SAMPLING_FREQUENCY_HZ))
    lags = np.array(
        [lag(traces[index, around], traces[9, around], most=0.1) for index in range(4, 15)]
    )
    assert np.all(np.diff(lags[5:]) > 0) and np.all(np.diff(lags[:6]) < 0)
    np.testing.assert_allclose(lags, lags[::-1], atol=1e-4)  # the same at the same distance
    assert 10.0 / 400.0 < lags[0] < 10.0 / 200.0  # 10 m at about the waves' velocity


def test_a_vehicle_s_record_follows_the_true_mode_0_not_one_speed() -> None:
    # For 6 s the vehicle approaches the line's start from 140 m away (abeam of its middle at
    # 8 s): its waves sweep the spread from its start, and their correlations give the ground's
    # attenuated mode 0, which falls from 303 to 213 m/s over 10-40 Hz.
    traces = vehicle_traces(20.0, duration_s=8.0, pass_time_s=8.0)
    causal, _ = correlations(traces[:, : 6 * 500], band=(5.0, 40.0))
    frequencies_hz, picked = ridge(causal, min_frequency_hz=10.0, max_frequency_hz=38.0)
    assert off_mode_0(DEEP_SOIL, frequencies_hz, picked) < 0.03
    assert np.ptp(picked) > 0.2 * picked.mean()  # dispersive: no flat ridge at one speed


def test_the_vehicle_s_motion_delays_its_waves_from_where_it_was() -> None:
    # A half-space, Q off: waves of 279.75 m/s. Far before its pass, the vehicle's waves come
    # from the line's start and reach the last receiver 46 m later; far after, from its end.
    traces = vehicle_traces(30.0, line=uniform(HALF_SPACE), duration_s=20.0, quality_factor=1e6)
    early, late = slice(0, 4 * 500), slice(16 * 500, 20 * 500)
    expected = 46.0 / RAYLEIGH  # the vehicle 157 to 277 m away: within 0.1 % of the axis
    assert lag(traces[-1, early], traces[0, early], 0.3) == pytest.approx(expected, abs=1e-3)
    assert lag(traces[-1, late], traces[0, late], 0.3) == pytest.approx(-expected, abs=1e-3)


def tone_heard(
    line: LineGround, speed_m_per_s: float, quality_factor: float, pass_time_s: float
) -> tuple[float, float]:
    """A vehicle on `line` emitting one tone, the emission's frequency nearest 20 Hz: that
    frequency (Hz), and the one receiver 0 hears over the record's first 4 s."""
    track = passive._track(  # pyright: ignore[reportPrivateUsage]
        line, RECEIVERS, 2.0, SAMPLING_FREQUENCY_HZ, 4.0, speed_m_per_s, quality_factor, 0.0, 5.0,
        pass_time_s, (15.0, 25.0), 1.0,
    )  # fmt: skip
    frequencies_hz = np.fft.rfftfreq(track.emitted_sample_count, 1 / SAMPLING_FREQUENCY_HZ)[
        track.bins
    ]
    which = int(np.argmin(np.abs(frequencies_hz - 20.0)))
    tone = np.zeros(track.bins.size, dtype=np.complex128)
    tone[which] = 1.0
    trace = passive._vehicle_waves(track, tone, 0)[0]  # pyright: ignore[reportPrivateUsage]
    padded = np.abs(np.fft.rfft(trace * np.hanning(trace.size), 64 * trace.size))
    heard = np.fft.rfftfreq(64 * trace.size, 1 / SAMPLING_FREQUENCY_HZ)[np.argmax(padded)]
    return float(frequencies_hz[which]), float(heard)


def test_the_vehicle_s_motion_shifts_its_frequencies_by_doppler() -> None:
    # The vehicle 157 to 277 m before the line (or past it, leaving), emitting a tone f:
    # approaching, receiver 0 hears f' = f / (1 - v / c), leaving f / (1 + v / c), c the phase
    # velocity at the frequency heard. On a half-space with Q off, c = 279.75 m/s.
    mach = 30.0 / RAYLEIGH
    emitted, heard = tone_heard(uniform(HALF_SPACE), 30.0, 1e6, 10.0)
    assert heard == pytest.approx(emitted / (1 - mach), abs=0.01)
    emitted, heard = tone_heard(uniform(HALF_SPACE), 30.0, 1e6, -10.0)
    assert heard == pytest.approx(emitted / (1 + mach), abs=0.01)
    # On a dispersive ground, with Q: f' solves f' = f / (1 - v / c(f')), c the attenuated mode 0
    # at the frequency heard (mode 1, weaker, aside); not the 200 m/s of a vehicle of one speed.
    emitted, heard = tone_heard(uniform(DEEP_SOIL), 20.0, QUALITY_FACTOR, 10.0)
    candidates = np.linspace(emitted, 1.2 * emitted, 2_001)
    velocities_m_per_s = attenuated_phase_velocities(DEEP_SOIL, 0, candidates, QUALITY_FACTOR)
    expected = candidates[np.argmin(np.abs(candidates * (1 - 20.0 / velocities_m_per_s) - emitted))]
    assert heard == pytest.approx(expected, abs=0.02)
    assert abs(heard - emitted / (1 - 20.0 / 200.0)) > 0.2


def slownesses_at(
    ground: VelocityModel, mode: int, frequencies_hz: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The phase and group slowness (s/m) of `ground`'s mode at `frequencies_hz` (Hz): 1/c and 1/U,
    1/c where U is not defined; NaN where the mode is missing."""
    phase = phase_velocities(ground, mode, frequencies_hz)
    group = group_velocities(ground, mode, frequencies_hz)
    defined = np.isfinite(group) & (group > 0)
    return 1 / phase, np.where(defined, 1 / np.where(defined, group, 1.0), 1 / phase)


def test_a_vehicle_s_record_is_the_sum_of_its_emissions_through_the_ground() -> None:
    # The definition, summed directly: each sample of the vehicle's noise emitted where the
    # vehicle then is, a vertical force, through each mode's excitation and causal Green's
    # function (the Hankel form; its amplitude at the distance floored at 1 m, its phase at the
    # true one) along its path, with Q. The record evaluates that sum slice by slice in
    # frequency, its modes read from GRID_FREQUENCIES_HZ.
    line, receiver_positions_m, sampling_frequency_hz, duration_s = (
        uniform(SOIL),
        np.array([0.0, 18.0, 46.0]),
        200.0,
        2.0,
    )
    track = passive._track(  # pyright: ignore[reportPrivateUsage]
        line, receiver_positions_m, 2.0, sampling_frequency_hz, duration_s, 20.0, QUALITY_FACTOR,
        0.0, 5.0, 1.0, (5.0, 40.0), 1.0,
    )  # fmt: skip
    rng = np.random.default_rng(3)
    emitted = rng.standard_normal(track.bins.size) + 1j * rng.standard_normal(track.bins.size)
    fast = passive._vehicle_waves(track, emitted, 0)  # pyright: ignore[reportPrivateUsage]

    spectrum = np.zeros(track.emitted_sample_count // 2 + 1, dtype=np.complex128)
    spectrum[track.bins] = emitted
    noise = np.fft.irfft(spectrum, track.emitted_sample_count)
    emission_times_s = (
        track.start_time_s + np.arange(track.emitted_sample_count) / sampling_frequency_hz
    )
    along_m, across_m = track.position(emission_times_s)
    long_sample_count = track.emitted_sample_count + round(3.0 * sampling_frequency_hz)
    long_frequencies_hz = np.fft.rfftfreq(long_sample_count, 1 / sampling_frequency_hz)
    keep = np.flatnonzero(
        (long_frequencies_hz >= GRID_FREQUENCIES_HZ[0])
        & (long_frequencies_hz <= GRID_FREQUENCIES_HZ[-1])
    )
    frequencies_hz = long_frequencies_hz[keep]
    start = round(-track.start_time_s * sampling_frequency_hz)
    for receiver_index, receiver_m in enumerate(receiver_positions_m.tolist()):
        distances_m = np.hypot(along_m - receiver_m, across_m)
        floored_m = np.maximum(distances_m, 1.0)[:, None]
        received = np.zeros(long_frequencies_hz.size, dtype=np.complex128)
        for mode in (0, 1):
            shifted = shifted_frequencies(frequencies_hz, QUALITY_FACTOR)
            slowness_s_per_m, group = slownesses_at(SOIL, mode, shifted)
            excited = attenuated_excitations(
                vertical_force_excitations(SOIL, shifted, mode=mode), frequencies_hz, QUALITY_FACTOR
            )
            exists = np.isfinite(slowness_s_per_m)
            wavenumber_values_rad_per_m = wavenumbers(
                slowness_s_per_m[exists], group[exists], frequencies_hz[exists], QUALITY_FACTOR
            )
            delays_s = np.exp(
                -2j * np.pi * frequencies_hz[exists][None, :]
                * (emission_times_s[:, None] - track.start_time_s)
            )  # fmt: skip
            waves = green(wavenumber_values_rad_per_m[None, :], floored_m) * np.exp(
                1j * wavenumber_values_rad_per_m.real[None, :] * (floored_m - distances_m[:, None])  # pyright: ignore[reportAttributeAccessIssue]
            )
            summed = (noise[:, None] * delays_s * waves).sum(axis=0)
            weights = mode_weights(slowness_s_per_m, frequencies_hz)[exists]
            received[keep[exists]] += weights * excited[exists] * summed
        exact = np.fft.irfft(received, long_sample_count)[start : start + fast.shape[1]]
        error = np.sqrt(np.mean((fast[receiver_index] - exact) ** 2) / np.mean(exact**2))
        assert error < 0.03, receiver_m


def test_a_vehicle_s_record_starts_with_what_it_emitted_before() -> None:
    # Far from the line at the record's start, its waves take a second and more to arrive: they
    # were emitted before the record, so its first samples are as full as the next.
    traces = vehicle_traces(20.0, duration_s=6.0, pass_time_s=12.0)
    first, following = traces[:, :250], traces[:, 250:500]
    ratio = np.sqrt((first**2).mean() / (following**2).mean())
    assert 0.5 < ratio < 2.0


def test_a_still_vehicle_gives_its_nearest_receiver_an_rms_of_1() -> None:
    # Held still where it passes closest to the line's middle (x = 23 m, 5 m off), its nearest
    # receivers (22 and 24 m) hear an RMS of 1, which a line scales by the traffic's strength.
    traces = vehicle_traces(0.0, duration_s=20.0)
    rms = np.sqrt((traces**2).mean(axis=1))
    assert rms[11] == pytest.approx(1.0, rel=0.1) and rms[12] == pytest.approx(1.0, rel=0.1)
    assert rms[0] < 0.5


def test_every_bin_of_a_vehicle_s_band_is_heard_in_its_slice() -> None:
    # Each bin of the noise is heard in the slice of its nearest grid frequency, halves rounded as
    # the band's edges are. A band from 5.5 Hz ending a quarter hertz past GRID_FREQUENCIES_HZ, with
    # a bin on its top edge (40.25 Hz: 2000 samples emitted, a bin every 0.25 Hz), is made whole.
    band = (5.5, 40.25)

    def track(duration_s: float) -> passive._Track:  # pyright: ignore[reportPrivateUsage]
        return passive._track(  # pyright: ignore[reportPrivateUsage]
            uniform(DEEP_SOIL), RECEIVERS, 2.0, SAMPLING_FREQUENCY_HZ, duration_s, 0.0,
            QUALITY_FACTOR, 0.0, 5.0, 1.0, band, 1.0,
        )  # fmt: skip

    # a still vehicle's: any record's
    lead = track(2.0).emitted_sample_count - round(2.0 * SAMPLING_FREQUENCY_HZ)
    duration_s = (2_000 - lead) / SAMPLING_FREQUENCY_HZ
    rng = np.random.default_rng(0)
    traces = vehicle_record(
        uniform(DEEP_SOIL), RECEIVERS, SAMPLING_FREQUENCY_HZ, duration_s, 0.0, rng,
        quality_factor=QUALITY_FACTOR, quantity="displacement", min_frequency_hz=band[0],
        max_frequency_hz=band[1],
    )  # fmt: skip
    assert np.isfinite(traces).all() and traces.std() > 0
    whole = track(duration_s)
    assert whole.emitted_sample_count == 2_000 and whole.bin_frequencies_hz[-1] == 40.25
    assert np.all((whole.bin_slices >= 0) & (whole.bin_slices < whole.slices_hz.size))
    apart_hz = np.abs(whole.bin_frequencies_hz[:, None] - whole.slices_hz[None, :])
    nearest_hz = apart_hz[np.arange(apart_hz.shape[0]), whole.bin_slices]
    assert np.array_equal(nearest_hz, apart_hz.min(axis=1))


def test_a_vehicle_on_any_line_makes_finite_records_and_the_same_from_a_seed() -> None:
    fault = fault_at(23.4)  # SOIL's mode 1 has a cut-off
    for line in (uniform(SOIL), fault):
        for heading in (0.0, 90.0, 225.0):
            traces = vehicle_traces(15.0, line=line, duration_s=4.0, heading_degrees=heading)
            assert np.isfinite(traces).all() and traces.std() > 0 and traces.shape == (24, 2_000)
    traces = vehicle_traces(15.0, line=fault, duration_s=4.0)
    assert np.array_equal(traces, vehicle_traces(15.0, line=fault, duration_s=4.0))
    assert not np.array_equal(traces, vehicle_traces(15.0, line=fault, duration_s=4.0, seed=1))


def test_a_vehicle_too_fast_for_its_waves_is_refused_before_any_draw() -> None:
    # SOIL's slowest waves travel at 98 m/s: a vehicle past half of it is refused (the delay of
    # its waves, and their Doppler, would grow without bound as it nears them).
    rng = np.random.default_rng(0)
    state = rng.bit_generator.state
    with pytest.raises(ValueError, match="speed_m_per_s"):
        vehicle_record(
            uniform(SOIL), RECEIVERS, SAMPLING_FREQUENCY_HZ, 4.0, 55.0, rng,
            quality_factor=QUALITY_FACTOR, quantity="displacement",
        )  # fmt: skip
    assert rng.bit_generator.state == state


@pytest.mark.parametrize(
    ("arguments", "said"),
    [
        pytest.param({"speed_m_per_s": np.nan}, "speed_m_per_s", id="no speed"),
        pytest.param({"heading_degrees": np.inf}, "heading_degrees", id="no heading"),
        pytest.param({"offset_m": -1.0}, "offset_m", id="a negative offset"),
        pytest.param({"pass_time_s": np.nan}, "pass_time_s", id="no pass time"),
        pytest.param(
            {"min_frequency_hz": 40.0, "max_frequency_hz": 5.0}, "band", id="a reversed band"
        ),
        pytest.param({"max_frequency_hz": 150.0}, "band", id="a band above the modes' grid"),
        pytest.param({"sampling_frequency_hz": 80.0}, "Nyquist", id="a band the sampling aliases"),
        pytest.param(
            {"max_frequency_hz": 118.0, "speed_m_per_s": 30.0},
            "Doppler",
            id="a band shifted past 120 Hz",
        ),
        pytest.param(
            {"min_frequency_hz": 10.1, "max_frequency_hz": 10.2, "duration_s": 0.5},
            "no frequency",
            id="a band with no frequency",
        ),
        pytest.param({"receiver_positions_m": np.array([5.0])}, "receivers", id="one receiver"),
        pytest.param({"duration_s": 0.0}, "duration_s", id="no record"),
        pytest.param({"quality_factor": -1.0}, "quality_factor", id="a negative quality factor"),
    ],
)
def test_a_vehicle_record_refuses_what_it_cannot_make_and_draws_nothing(
    arguments: dict[str, Any], said: str
) -> None:
    rng = np.random.default_rng(0)
    state = rng.bit_generator.state
    call: dict[str, Any] = {
        "ground": uniform(DEEP_SOIL),
        "receiver_positions_m": RECEIVERS,
        "sampling_frequency_hz": SAMPLING_FREQUENCY_HZ,
        "duration_s": 2.0,
        "speed_m_per_s": 10.0,
        "rng": rng,
        "quality_factor": QUALITY_FACTOR,
        "quantity": "displacement",
    } | arguments
    with pytest.raises(ValueError, match=said):
        vehicle_record(**call)
    assert rng.bit_generator.state == state


def test_a_field_s_velocity_and_acceleration_are_its_displacement_s_derivatives() -> None:
    # The field is periodic over its record: its spectrum times (i2πf)^n, exactly, at an RMS of 1.
    def record(quantity: str) -> np.ndarray:
        return passive_record(
            uniform(DEEP_SOIL), RECEIVERS, SAMPLING_FREQUENCY_HZ, 4.0, EVERY_DIRECTION,
            np.random.default_rng(0), quality_factor=QUALITY_FACTOR, quantity=quantity,  # pyright: ignore[reportArgumentType]
        )  # fmt: skip

    displacement = record("displacement")
    frequencies_hz = np.fft.rfftfreq(displacement.shape[1], 1 / SAMPLING_FREQUENCY_HZ)
    for order, quantity in ((1, "velocity"), (2, "acceleration")):
        spectrum = np.fft.rfft(displacement) * (2j * np.pi * frequencies_hz) ** order
        derived = np.fft.irfft(spectrum, displacement.shape[1])
        expected = derived / np.sqrt(np.mean(derived**2))
        np.testing.assert_allclose(record(quantity), expected, rtol=0, atol=1e-9)


def test_a_vehicle_s_velocity_is_its_displacement_s_derivative() -> None:
    # Each slice's at the frequency it is heard at, its envelope slow: the record's shape within
    # 3 % of its RMS of the displacement's fourth-order differences (both at an RMS of 1), its
    # scale the still vehicle's in velocity.
    displacement = vehicle_traces()
    velocity_m_per_s = vehicle_traces(quantity="velocity")
    derived = (
        (
            8 * (displacement[:, 3:-1] - displacement[:, 1:-3])
            - (displacement[:, 4:] - displacement[:, :-4])
        )
        * SAMPLING_FREQUENCY_HZ
        / 12
    )
    inside_m_per_s = velocity_m_per_s[:, 2:-2]

    def shape(traces: np.ndarray) -> np.ndarray:
        return traces / np.sqrt(np.mean(traces**2))

    assert np.sqrt(np.mean((shape(inside_m_per_s) - shape(derived)) ** 2)) <= 0.03
    assert not np.allclose(shape(inside_m_per_s), shape(displacement[:, 2:-2]), atol=0.3)
