"""The passive records: noise sources whose waves travel through a line's ground along its modes 0
and 1, with the modal shots' constant Q (their wavenumbers, Green's function and fades, shared
from modal). A distant noise field (passive_record) is a passive line's ambient noise; a passing
vehicle (vehicle_record) is traffic, on any line. Every random draw comes from the numpy
Generator given, so a seed gives the same record to the last bit, and every argument is checked
before the first draw.

The physics' choices:
- A path's slowness is the shots' and the truth's (paths.path_slowness: the integral of 1/c over
  it divided by its length, 1/c linear between the points of the line's lattice, `path_step_m`
  apart), read for every path from one integral along the line (paths.SlownessAlong): on a
  straight path from a source off the line to a receiver, x varies linearly with the path's
  length (the ground varies along x only), so its slowness is that of x between the two; a path
  lacks a mode where a point it reads does. A line whose shots and truth take their grounds at a
  step passes it here too: the field, the vehicle, the shots and the truth read one integral of
  the same grounds. A path's group slowness is read so too (paths.group_slowness_along), and both
  at the frequencies Q shifts them to (modes.wavenumbers). The modes are computed at the grid's
  frequencies only, which every record shares (and the modes' cache with them), and are
  interpolated between them, where the truth is computed at the frequencies asked: where two modes
  nearly meet (an osculation, on grounds of strong contrasts), mode 0 changes within the grid's half
  hertz faster than that, and the records' phases there are approximate.
- Every source is a vertical force at the surface, as a shot is (modes): its force the causal
  half-integral of its noise, as a shot's is of its wavelet, so that on a uniform half-space its
  waves have its noise's spectrum; modes 0 and 1 excited as it excites them, the excitation between
  its column and each receiver's, computed at the grid's frequencies as the slowness is and read
  between them so too. Q then favours the mode of the faster group velocity far away (it loses less
  per metre).
- The noise field: each of its sources lies at an azimuth drawn uniformly within
  azimuth_spread_degrees around azimuth_degrees (the direction it lies in from the line's middle, in
  degrees counterclockwise from the line's direction: 0 beyond the line's end, 180 beyond its start,
  90 and 270 abeam on either side), at a distance drawn uniformly from min_distance_m to
  max_distance_m. Each emits stationary noise in the band, Gaussian at every frequency, its
  amplitude spectrum its own tilt (f / the band's centre)^alpha (alpha drawn in [-1, 1]) at the same
  mean power over the band as every other source's. Its waves reach a receiver in the far-field form
  √(2/(πkr))·e^(-i(kr + π/4)), r floored at half a receiver spacing: the sources are meant far (a
  wavelength or more), where the Hankel form tends to it; a nearer one is made all the same. The
  noise is periodic over the record, so its delays are circular and need no padding: the record is a
  stretch of a stationary field. Its spectrum is summed source by source (memory holds one source's
  spectrum beside the sum), the modes' slowness interpolated from the grid's frequencies to the
  record's; the record is scaled to an RMS of 1 over all its samples.
- The vehicle moves at `speed_m_per_s` (m/s; negative: the other way) on a straight track heading
  heading_degrees (0: along the line towards its end, 90: across it; counterclockwise, as the
  azimuths), its closest point to the line's middle `offset_m` (m) to the left of its heading (for
  heading 0, `offset_m` off the line; for heading 90, on the line, `offset_m` before its middle),
  reached `pass_time_s` (s) into the record. It emits noise in its band, flat, all the time: each
  instant of it emitted where the vehicle then is, through each mode's causal Green's function
  (the Hankel form: the vehicle passes within a wavelength of receivers); a track of point
  sources. The Green's function's amplitude is taken at distances floored at half a spacing, its
  delays and phase at the true ones (as the shots' body waves): the vehicle may drive over a
  receiver.
- That sum is taken slice by slice of the noise's spectrum (half a hertz wide, around the grid's
  frequencies): a slice's envelope reaches a receiver after its group delay along the path, at
  the frequency the Doppler shift makes it, f' with 2πf' = 2πf - Re k(f')·dr/dt (the mode's
  wavenumber at the frequency heard), times the mode's Green's function there and 1 / sqrt|det|
  of the sum's phase's Hessian (its stationary phase: the motion's compression of time, bent by
  the group delay's change with the Doppler shift). Summed directly instead, emission by
  emission, the record differs by 1 to 2 % of its RMS (3 % at half the speed limit below; 5 % at
  a receiver it drives over); modes read at the frequency emitted would differ by 4 to 10 %. The
  motion's delay and Doppler so come with the ground's dispersion and Q. A path's average can
  change faster than the motion lets a travel time change (at most the slowness under the vehicle
  times its speed: the eikonal equation), on a line whose ground changes along it: where later
  noise would arrive before earlier, the later is not heard. Only the noise that arrives after all
  the noise emitted before it is, compressed no more than the motion alone can.
- The vehicle must be slower than half the slowest velocity (phase or group) of its waves: of
  both modes, over the line's grounds and the frequencies its band is heard at. Its noise is
  emitted from before the record, early enough for the first of it to reach every receiver by the
  record's start along the slowest waves (so its start holds what was emitted earlier), a lead
  which grows as 1/(U - v), and the Doppler shift (to f / (1 - v/c)) with it. Its record is
  scaled so that the vehicle, held still at its closest point to the line's middle, gives its
  nearest receiver an RMS of 1: as it passes, about what that receiver hears (more as it comes,
  less as it goes).
- A record holds the ground's displacement, or its velocity or acceleration (its quantity, as the
  shots'): the field's spectrum times (i2πf)^n, exactly, its record periodic; each slice of a
  vehicle's times (i2πf')^n at the frequency f' it is heard at, its envelope slow beside it, and
  the still vehicle's scale so too."""

import math

import numpy as np

from sigpipe.algorithms.forward.waveform.modal.modes import (
    attenuated_excitations,
    green,
    half_integral_factors,
    mode_weights,
    shifted_frequencies,
    wavenumbers,
)
from sigpipe.algorithms.forward.waveform.modal.paths import (
    GRID_FREQUENCIES_HZ,
    ExcitationsAlong,
    SlownessAlong,
    change_span,
    excitations_along,
    group_slowness_along,
    lattice,
    phase_velocities,
    slowness_along,
)
from sigpipe.objects.forward.modeling import ORDER, MotionQuantity, PassiveField
from sigpipe.objects.grounds.ground import Ground
from sigpipe.objects.grounds.velocity_model import VelocityModel
from sigpipe.objects.model import Array, Model

# The modes the passive records hold.
_MODES = (0, 1)
# A noise source's amplitude spectrum is (f / the band's centre)^alpha, alpha drawn in this range.
_TILT_EXPONENTS = (-1.0, 1.0)
# A vehicle must be slower than this share of the slowest velocity of its waves.
_SPEED_SHARE = 0.5
# The grid's step (Hz): the vehicle's noise is sliced around the grid's frequencies, this wide.
_GRID_STEP_HZ = float(GRID_FREQUENCIES_HZ[1] - GRID_FREQUENCIES_HZ[0])
# The vehicle's emission is followed at times at most _LONGEST_EMISSION_STEP_S (s) apart (its
# slices' envelopes, a quarter of a hertz wide, are then read within 0.3 %), the vehicle moving
# at most _MOVE_SHARE of its distance to the nearest receiver between two, and the phase of its
# waves bending at most _BEND_ANGLE_DEGREES (0.01 rad) from a line between two; that distance is
# found every _FINE_STEP_S (s).
_LONGEST_EMISSION_STEP_S = 0.05
_MOVE_SHARE = 0.2
_BEND_ANGLE_DEGREES = math.degrees(0.01)
_FINE_STEP_S = 0.001
# Newton's steps for the frequency a receiver hears (each a slice's Doppler shift).
_NEWTON_STEPS = 6


def passive_record(
    ground: Ground,
    receiver_positions_m: np.ndarray,
    sampling_frequency_hz: float,
    duration_s: float,
    field: PassiveField,
    rng: np.random.Generator,
    *,
    quality_factor: float,
    quantity: MotionQuantity,
    path_step_m: float = 1.0,
) -> np.ndarray:
    """The traces (receivers, samples; float64) of the noise field `field` around `ground` at the
    receivers at `receiver_positions_m` (m along the line), sampled at `sampling_frequency_hz` (Hz)
    for `duration_s` (s), its waves through the line's mode 0 and mode 1 with the quality factor
    `quality_factor`, the grounds taken at the lattice of `path_step_m` (m), the record the ground's
    `quantity`; scaled to an RMS of 1. The physics is the module's."""
    receiver_positions_m = np.asarray(receiver_positions_m)
    spacing_m = _check_record(
        receiver_positions_m, sampling_frequency_hz, duration_s, quality_factor, path_step_m
    )
    low_hz, high_hz = field.min_frequency_hz, field.max_frequency_hz
    _check_band(low_hz, high_hz)
    _check_nyquist(high_hz, sampling_frequency_hz, "the field's band")
    sample_count = round(duration_s * sampling_frequency_hz)
    frequencies_hz = np.fft.rfftfreq(sample_count, 1 / sampling_frequency_hz)
    bins = np.flatnonzero((frequencies_hz >= low_hz) & (frequencies_hz <= high_hz))
    if bins.size == 0:
        raise ValueError(
            f"The band {low_hz:g} to {high_hz:g} Hz holds no frequency of a record of "
            f"{duration_s} s"
        )
    band_frequencies_hz = frequencies_hz[bins]
    grid_hz, shift = _shifted_onto_grid(band_frequencies_hz, quality_factor)
    _check_mode_0(_columns(ground, receiver_positions_m, path_step_m), grid_hz)

    azimuths_degrees = field.azimuth_degrees + field.azimuth_spread_degrees * (
        rng.random(field.source_count) - 0.5
    )
    middle_distances_m = rng.uniform(field.min_distance_m, field.max_distance_m, field.source_count)
    tilts = rng.uniform(*_TILT_EXPONENTS, field.source_count)
    middle_m = float(receiver_positions_m.max() + receiver_positions_m.min()) / 2
    source_positions_m = middle_m + middle_distances_m * np.cos(np.radians(azimuths_degrees))
    source_offsets_m = middle_distances_m * np.sin(np.radians(azimuths_degrees))

    alongs = _alongs(ground, receiver_positions_m, grid_hz, path_step_m)
    centre_hz = math.sqrt(low_hz * high_hz)
    half_integral = half_integral_factors(band_frequencies_hz)
    spectra = np.zeros((receiver_positions_m.size, frequencies_hz.size), dtype=np.complex128)
    for source in range(field.source_count):
        shape = (band_frequencies_hz / centre_hz) ** tilts[source]
        shape /= math.sqrt(float(np.mean(shape**2)))
        force = (shape * half_integral) * (
            rng.standard_normal(band_frequencies_hz.size)
            + 1j * rng.standard_normal(band_frequencies_hz.size)
        )
        distances_m = np.maximum(
            np.hypot(receiver_positions_m - source_positions_m[source], source_offsets_m[source]),
            spacing_m / 2,
        )[:, None]
        starts_m = np.full(receiver_positions_m.size, source_positions_m[source])
        waves = np.zeros((receiver_positions_m.size, band_frequencies_hz.size), dtype=np.complex128)
        for along in alongs:
            waves += _waves(
                _between(along.phase.mean(starts_m, receiver_positions_m), *shift),
                _between(along.group.mean(starts_m, receiver_positions_m), *shift),
                attenuated_excitations(
                    _between(along.excitations.between(starts_m, receiver_positions_m), *shift),
                    band_frequencies_hz,
                    quality_factor,
                ),
                band_frequencies_hz,
                quality_factor,
                distances_m,
                far_field=True,
            )
        spectra[:, bins] += force * waves
    if order := ORDER[quantity]:
        spectra *= (2j * np.pi * frequencies_hz) ** order
    traces = np.fft.irfft(spectra, sample_count, axis=1)
    rms = math.sqrt(float(np.mean(traces**2)))
    if not rms > 0:
        raise ValueError(
            "No wave of the field reached the receivers: its sources are too far for its band "
            f"at quality_factor = {quality_factor}"
        )
    return traces / rms


def vehicle_record(
    ground: Ground,
    receiver_positions_m: np.ndarray,
    sampling_frequency_hz: float,
    duration_s: float,
    speed_m_per_s: float,
    rng: np.random.Generator,
    *,
    quality_factor: float,
    quantity: MotionQuantity,
    heading_degrees: float = 0.0,
    offset_m: float = 5.0,
    pass_time_s: float | None = None,
    min_frequency_hz: float = 5.0,
    max_frequency_hz: float = 40.0,
    path_step_m: float = 1.0,
) -> np.ndarray:
    """The traces (receivers, samples; float64) of a vehicle passing the receivers on `ground` at
    `receiver_positions_m` (m along the line), sampled at `sampling_frequency_hz` (Hz) for
    `duration_s` (s): moving at `speed_m_per_s` (m/s) heading `heading_degrees` (0: along the line
    towards its end; 90: across it), its track's closest point to the line's middle `offset_m` (m)
    from it, reached `pass_time_s` (s) into the record (None: mid-record), emitting noise from
    `min_frequency_hz` to `max_frequency_hz` (Hz) whose waves travel the line's mode 0 and mode 1
    with the quality factor `quality_factor`, the grounds taken at the lattice of `path_step_m` (m),
    the record the ground's `quantity`. Scaled so that the vehicle held still at that closest point
    gives its nearest receiver an RMS of 1. The physics is the module's."""
    receiver_positions_m = np.asarray(receiver_positions_m)
    spacing_m = _check_record(
        receiver_positions_m, sampling_frequency_hz, duration_s, quality_factor, path_step_m
    )
    if not math.isfinite(speed_m_per_s):
        raise ValueError(f"speed_m_per_s must be finite, got {speed_m_per_s}")
    if not math.isfinite(heading_degrees):
        raise ValueError(f"heading_degrees must be finite, got {heading_degrees}")
    if not (math.isfinite(offset_m) and offset_m >= 0):
        raise ValueError(f"offset_m must be finite and >= 0, got {offset_m}")
    passing_s = duration_s / 2 if pass_time_s is None else pass_time_s
    if not math.isfinite(passing_s):
        raise ValueError(f"pass_time_s must be finite, got {pass_time_s}")
    _check_band(min_frequency_hz, max_frequency_hz)
    _check_nyquist(max_frequency_hz, sampling_frequency_hz, "the vehicle's band")
    track = _track(
        ground,
        receiver_positions_m,
        spacing_m,
        sampling_frequency_hz,
        duration_s,
        speed_m_per_s,
        quality_factor,
        heading_degrees,
        offset_m,
        passing_s,
        (min_frequency_hz, max_frequency_hz),
        path_step_m,
    )
    noise = rng.standard_normal(track.bins.size) + 1j * rng.standard_normal(track.bins.size)
    force = noise * half_integral_factors(track.bin_frequencies_hz)
    order = ORDER[quantity]
    return _vehicle_waves(track, force, order) / _still_rms(track, force, order)


def _check_band(min_frequency_hz: float, max_frequency_hz: float) -> None:
    if (
        not float(GRID_FREQUENCIES_HZ[0])
        <= min_frequency_hz
        < max_frequency_hz
        <= float(GRID_FREQUENCIES_HZ[-1])
    ):
        raise ValueError(
            f"A band must be min_frequency_hz < max_frequency_hz within the modes' grid "
            f"({GRID_FREQUENCIES_HZ[0]:g} "
            f"to {GRID_FREQUENCIES_HZ[-1]:g} Hz), got {min_frequency_hz} to {max_frequency_hz} Hz"
        )


def _check_record(
    receiver_positions_m: np.ndarray,
    sampling_frequency_hz: float,
    duration_s: float,
    quality_factor: float,
    path_step_m: float,
) -> float:
    """Raise ValueError on a record that cannot be made; return the receivers' spacing (m), the
    median gap between neighbours."""
    if (
        receiver_positions_m.ndim != 1
        or receiver_positions_m.size < 2
        or not np.isfinite(receiver_positions_m).all()
    ):
        raise ValueError(
            f"A record needs at least 2 receivers, got positions {receiver_positions_m}"
        )
    spacing_m = float(np.median(np.diff(np.sort(receiver_positions_m))))
    if not spacing_m > 0:
        raise ValueError(f"The receivers must stand apart, got positions {receiver_positions_m}")
    if not (math.isfinite(sampling_frequency_hz) and sampling_frequency_hz > 0):
        raise ValueError(f"sampling_frequency_hz must be > 0, got {sampling_frequency_hz}")
    if not (math.isfinite(duration_s) and duration_s * sampling_frequency_hz >= 1):
        raise ValueError(f"duration_s must hold a sample at least, got {duration_s}")
    if not quality_factor > 0:
        raise ValueError(f"quality_factor must be > 0, got {quality_factor}")
    if not (math.isfinite(path_step_m) and path_step_m > 0):
        raise ValueError(f"path_step_m must be finite and > 0, got {path_step_m}")
    return spacing_m


def _check_nyquist(highest_frequency_hz: float, sampling_frequency_hz: float, what: str) -> None:
    if not highest_frequency_hz < sampling_frequency_hz / 2:
        raise ValueError(
            f"The record's Nyquist frequency ({sampling_frequency_hz / 2:g} Hz) must be above "
            f"{what} "
            f"({highest_frequency_hz:g} Hz)"
        )


def _grid_over(low_hz: float, high_hz: float) -> np.ndarray:
    """The grid's frequencies (Hz) from the last at or below `low_hz` to the first at or above
    `high_hz`, two at least."""
    first = math.floor((low_hz - GRID_FREQUENCIES_HZ[0]) / _GRID_STEP_HZ)
    last = max(math.ceil((high_hz - GRID_FREQUENCIES_HZ[0]) / _GRID_STEP_HZ), first + 1)
    if last > GRID_FREQUENCIES_HZ.size - 1:
        first, last = first - 1, GRID_FREQUENCIES_HZ.size - 1
    return GRID_FREQUENCIES_HZ[first : last + 1]


def _nearest_on_grid(frequencies_hz: np.ndarray) -> np.ndarray:
    """The index in GRID_FREQUENCIES_HZ of the grid frequency nearest each of `frequencies_hz` (Hz),
    halves to the even index."""
    return np.rint((frequencies_hz - GRID_FREQUENCIES_HZ[0]) / _GRID_STEP_HZ).astype(np.int64)


def _shifted_onto_grid(
    frequencies_hz: np.ndarray, quality_factor: float
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """The grid frequencies (Hz) the modes are computed at for waves of `quality_factor` at
    `frequencies_hz` (Hz, increasing, within the grid's range): those over
    modes.shifted_frequencies(frequencies, quality_factor), where the waves read their curves; and
    where each shifted frequency lies on them (the index of the one below it, and its share of the
    way to the next: `_between`)."""
    shifted = shifted_frequencies(frequencies_hz, quality_factor)
    grid_hz = _grid_over(float(shifted[0]), float(shifted[-1]))
    below = np.clip(np.searchsorted(grid_hz, shifted, side="right") - 1, 0, grid_hz.size - 2)
    return grid_hz, (below, (shifted - grid_hz[below]) / (grid_hz[below + 1] - grid_hz[below]))


def _between(values: np.ndarray, below: np.ndarray, fraction: np.ndarray) -> np.ndarray:
    """values (any, then grid frequencies) read linearly between the frequencies `below` and the
    next, `fraction` of the way (`_shifted_onto_grid`): NaN where either is."""
    return values[..., below] * (1 - fraction) + values[..., below + 1] * fraction


def _columns(
    ground: Ground, receiver_positions_m: np.ndarray, path_step_m: float
) -> list[VelocityModel]:
    """Every column a path along `ground` can cross: the column at every point of the lattice of
    `path_step_m` over the span its receivers and its changes cover, one past it each way (its two
    ends', and a channel's lens, which is at least a metre wide, so wider than a step of a metre or
    less), the water table in them."""
    span_m = change_span(ground, receiver_positions_m)
    return [ground.column(position) for position in lattice(span_m, path_step_m).tolist()]


class _ModeAlong(Model):
    """A mode's phase and group slowness and its excitations along a line (paths)."""

    phase: SlownessAlong
    group: SlownessAlong
    excitations: ExcitationsAlong


def _alongs(
    ground: Ground, receiver_positions_m: np.ndarray, frequencies_hz: np.ndarray, path_step_m: float
) -> tuple[_ModeAlong, ...]:
    """Each passive mode's phase and group slowness and excitations along `ground` at
    `frequencies_hz` (Hz), on its lattice of `path_step_m` over the span its receivers and its
    changes cover: every path of the field or of a vehicle, however far its source, reads them."""
    span_m = change_span(ground, receiver_positions_m)
    return tuple(
        _ModeAlong(
            phase=slowness_along(ground, span_m, mode, frequencies_hz, path_step_m),
            group=group_slowness_along(ground, span_m, mode, frequencies_hz, path_step_m),
            excitations=excitations_along(ground, span_m, mode, frequencies_hz, path_step_m),
        )
        for mode in _MODES
    )


def _check_mode_0(columns: list[VelocityModel], frequencies_hz: np.ndarray) -> None:
    """Raise ValueError unless mode 0 exists in all of `columns` at some of `frequencies_hz` (Hz):
    then every path has it there, and the record holds waves."""
    shared = np.ones(frequencies_hz.size, dtype=bool)
    for column in columns:
        shared &= np.isfinite(phase_velocities(column, 0, frequencies_hz))
    if not shared.any():
        raise ValueError(
            "Mode 0 must exist under the whole line at some frequency from "
            f"{frequencies_hz[0]:g} to {frequencies_hz[-1]:g} Hz"
        )


def _waves(
    slowness_s_per_m: np.ndarray,
    group_slowness_s_per_m: np.ndarray,
    excitations_m_per_n: np.ndarray,
    frequencies_hz: np.ndarray,
    quality_factor: float,
    distances_m: np.ndarray,
    *,
    far_field: bool = False,
) -> np.ndarray:
    """A mode's waves (complex, the shape of `slowness_s_per_m`, whose last axis is
    `frequencies_hz`, Hz) at `distances_m` (m, broadcast against it): its weights times its
    `excitations_m_per_n` (m/N, the paths') times its Green's function of `quality_factor` along the
    paths' slowness and group slowness (at the shifted frequencies); 0 where it is missing."""
    exists = np.isfinite(slowness_s_per_m) & np.isfinite(group_slowness_s_per_m)
    existing_frequencies_hz = np.broadcast_to(frequencies_hz, slowness_s_per_m.shape)[exists]
    existing_distances_m = np.broadcast_to(distances_m, slowness_s_per_m.shape)[exists]
    wavenumber_values_rad_per_m = wavenumbers(
        slowness_s_per_m[exists],
        group_slowness_s_per_m[exists],
        existing_frequencies_hz,
        quality_factor,
    )
    wave = np.zeros(slowness_s_per_m.shape, dtype=np.complex128)
    amplitudes = mode_weights(slowness_s_per_m, frequencies_hz) * excitations_m_per_n
    wave[exists] = amplitudes[exists] * green(
        wavenumber_values_rad_per_m, existing_distances_m, far_field=far_field
    )
    return wave


class _Track(Model):
    """A vehicle's track over a line, and the frequencies and times its waves are taken at: the
    line's receivers (their spacing), the record (its sampling frequency and samples), the vehicle's
    speed (m/s, signed), its heading's direction, the track's closest point to the line's middle and
    when it is there (s), the quality factor, the step (m) of the lattice the grounds are taken at;
    the grid frequencies its noise is sliced around and the ones its waves are taken at (the slices
    and their Doppler shifts), mode 0's and mode 1's phase and group slowness along the line and
    their excitations (`alongs`) at the grid frequencies over those that Q shifts them to, and where
    the shifted ones lie on them (`shift`: _shifted_onto_grid), the largest real wavenumber of its
    waves (rad/m), the most the motion can compress their time (1 / (1 - |speed|·S), S their largest
    group slowness), and its emission: from `start_time_s` (s, before the record),
    `emitted_sample_count` samples, its spectrum at the rfft bins `bins` (the band's), of
    frequencies `bin_frequencies_hz` (Hz), each heard in the slice `bin_slices` (the slices' index
    of its nearest grid frequency)."""

    receiver_positions_m: Array
    spacing_m: float
    sampling_frequency_hz: float
    sample_count: int
    speed_m_per_s: float
    direction: tuple[float, float]
    closest_m: tuple[float, float]
    pass_time_s: float
    quality_factor: float
    path_step_m: float
    slices_hz: Array
    grid_hz: Array
    shift: tuple[Array, Array]
    alongs: tuple[_ModeAlong, ...]
    max_wavenumber_rad_per_m: float
    compression: float
    start_time_s: float
    emitted_sample_count: int
    bins: Array
    bin_frequencies_hz: Array
    bin_slices: Array

    def position(self, times_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The vehicle's position (along the line, and off it; m) at `times_s` (s)."""
        travelled = self.speed_m_per_s * (times_s - self.pass_time_s)
        return (
            self.closest_m[0] + travelled * self.direction[0],
            self.closest_m[1] + travelled * self.direction[1],
        )


def _track(
    ground: Ground,
    receiver_positions_m: np.ndarray,
    spacing_m: float,
    sampling_frequency_hz: float,
    duration_s: float,
    speed_m_per_s: float,
    quality_factor: float,
    heading_degrees: float,
    offset_m: float,
    pass_time_s: float,
    band_hz: tuple[float, float],
    path_step_m: float,
) -> _Track:
    """The track of a vehicle as vehicle_record's arguments (checked) give it. ValueError for a
    vehicle too fast for its waves, or whose Doppler shift takes its band out of the modes' grid
    or past the record's Nyquist frequency."""
    heading = math.radians(heading_degrees)
    direction = (math.cos(heading), math.sin(heading))
    middle_m = float(receiver_positions_m.max() + receiver_positions_m.min()) / 2
    half_m = float(receiver_positions_m.max() - receiver_positions_m.min()) / 2
    closest_m = (middle_m - offset_m * direction[1], offset_m * direction[0])
    first, last = (int(index) for index in _nearest_on_grid(np.array(band_hz)))
    slices_hz = GRID_FREQUENCIES_HZ[first : last + 1]
    columns = _columns(ground, receiver_positions_m, path_step_m)
    _check_mode_0(columns, slices_hz)
    # The modes are read over the frequencies the slices are heard at: f / (1 ± |speed|·S), S
    # the largest phase slowness there; the vehicle is slower than its slowest waves' share.
    low_index, high_index = first - 1, last + 1
    while True:
        grid_hz = GRID_FREQUENCIES_HZ[
            max(low_index, 0) : min(high_index, GRID_FREQUENCIES_HZ.size - 1) + 1
        ]
        phase, group = _slowest(columns, grid_hz, quality_factor)
        if not abs(speed_m_per_s) * max(phase, group) < _SPEED_SHARE:
            raise ValueError(
                f"The vehicle must be slower than {_SPEED_SHARE:g} of the slowest velocity of its "
                f"waves ({1 / max(phase, group):.1f} m/s), got speed_m_per_s={speed_m_per_s}"
            )
        doppler = abs(speed_m_per_s) * phase
        wider = (
            math.floor((slices_hz[0] / (1 + doppler) - GRID_FREQUENCIES_HZ[0]) / _GRID_STEP_HZ) - 1,
            math.ceil((slices_hz[-1] / (1 - doppler) - GRID_FREQUENCIES_HZ[0]) / _GRID_STEP_HZ) + 1,
        )
        if wider[0] >= low_index and wider[1] <= high_index:
            break
        low_index, high_index = min(low_index, wider[0]), max(high_index, wider[1])
    if (
        slices_hz[0] / (1 + doppler) < GRID_FREQUENCIES_HZ[0]
        or slices_hz[-1] / (1 - doppler) > GRID_FREQUENCIES_HZ[-1]
    ):
        raise ValueError(
            f"The vehicle's Doppler shift takes its band ({band_hz[0]:g} to {band_hz[1]:g} Hz) "
            f"out of the modes' grid ({GRID_FREQUENCIES_HZ[0]:g} to "
            f"{GRID_FREQUENCIES_HZ[-1]:g} Hz) at speed {speed_m_per_s}"
        )
    _check_nyquist(
        band_hz[1] / (1 - doppler),
        sampling_frequency_hz,
        "the vehicle's band shifted by its Doppler",
    )
    # Emitted from before the record: by the record's start its first noise has reached every
    # receiver through the slowest waves (the later noise arrives later, the vehicle being slower
    # than them). Then it starts at most offset + half + |speed| (lead + |pass_time_s|) from a
    # receiver, which they cross in the lead: lead >= reach·S / (1 - |speed|·S).
    reach_m = offset_m + half_m + abs(speed_m_per_s) * abs(pass_time_s)
    lead = reach_m * group / (1 - abs(speed_m_per_s) * group)
    lead_sample_count = math.ceil(lead * sampling_frequency_hz)
    sample_count = round(duration_s * sampling_frequency_hz)
    emitted_sample_count = sample_count + lead_sample_count
    frequencies_hz = np.fft.rfftfreq(emitted_sample_count, 1 / sampling_frequency_hz)
    bins = np.flatnonzero((frequencies_hz >= band_hz[0]) & (frequencies_hz <= band_hz[1]))
    if bins.size == 0:
        raise ValueError(
            f"The vehicle's band {band_hz[0]:g} to {band_hz[1]:g} Hz holds no frequency"
        )
    curves, shift = _shifted_onto_grid(grid_hz, quality_factor)
    return _Track(
        receiver_positions_m=receiver_positions_m,
        spacing_m=spacing_m,
        sampling_frequency_hz=sampling_frequency_hz,
        sample_count=sample_count,
        speed_m_per_s=speed_m_per_s,
        direction=direction,
        closest_m=closest_m,
        pass_time_s=pass_time_s,
        quality_factor=quality_factor,
        path_step_m=path_step_m,
        slices_hz=slices_hz,
        grid_hz=grid_hz,
        shift=shift,
        alongs=_alongs(ground, receiver_positions_m, curves, path_step_m),
        max_wavenumber_rad_per_m=2 * math.pi * float(grid_hz[-1]) * phase,
        compression=1 / (1 - abs(speed_m_per_s) * group),
        start_time_s=-lead_sample_count / sampling_frequency_hz,
        emitted_sample_count=emitted_sample_count,
        bins=bins,
        bin_frequencies_hz=frequencies_hz[bins],
        # The rounding of the band's edges: monotonic, it keeps every bin within the slices.
        bin_slices=_nearest_on_grid(frequencies_hz[bins]) - first,
    )


def _slowest(
    columns: list[VelocityModel], frequencies_hz: np.ndarray, quality_factor: float
) -> tuple[float, float]:
    """The largest phase and group slowness (s/m, attenuated) of mode 0 and mode 1 over `columns`
    at `frequencies_hz` (Hz, the grid's), their curves computed on GRID_FREQUENCIES_HZ and read at
    the shifted frequencies."""
    phase = group = 0.0
    angular_frequencies_rad_per_s = 2 * np.pi * frequencies_hz
    curves, shift = _shifted_onto_grid(frequencies_hz, quality_factor)
    for column in columns:
        for mode in (0, 1):
            slowness_s_per_m = _between(1 / phase_velocities(column, mode, curves), *shift)
            if not np.isfinite(slowness_s_per_m).any():
                continue
            # The real part of the wavenumbers takes no group slowness.
            real_wavenumbers_rad_per_m = np.real(
                wavenumbers(slowness_s_per_m, slowness_s_per_m, frequencies_hz, quality_factor)
            )
            phase = max(
                phase, float(np.nanmax(real_wavenumbers_rad_per_m / angular_frequencies_rad_per_s))
            )
            groups = _attenuated_group_slowness(
                real_wavenumbers_rad_per_m, angular_frequencies_rad_per_s
            )
            if np.isfinite(groups).any():
                group = max(group, float(np.nanmax(groups)))
    return phase, group


def _attenuated_group_slowness(
    real_wavenumbers_rad_per_m: np.ndarray, angular_frequencies_rad_per_s: np.ndarray
) -> np.ndarray:
    """d Re(k) / d ω along the last axis (s/m): central differences where both neighbours are
    known, one-sided where one is; NaN where Re(k) is, or both its neighbours are."""
    slope_s_per_m = np.diff(real_wavenumbers_rad_per_m, axis=-1) / np.diff(
        angular_frequencies_rad_per_s
    )
    ahead = np.full(real_wavenumbers_rad_per_m.shape, np.nan)
    behind = np.full(real_wavenumbers_rad_per_m.shape, np.nan)
    ahead[..., :-1] = slope_s_per_m
    behind[..., 1:] = slope_s_per_m
    known = np.isfinite(ahead), np.isfinite(behind)
    one = np.where(known[0], ahead, behind)
    return np.where(known[0] & known[1], (ahead + behind) / 2, one)


def _read(values: np.ndarray, at: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """values (paths, frequencies) on the uniform axis `axis`, read at `at` (paths, any):
    linearly, NaN outside the axis and where a neighbour is NaN."""
    position = (at - axis[0]) / (axis[1] - axis[0])
    inside = (position >= 0) & (position <= axis.size - 1)
    below = np.clip(np.floor(np.where(inside, position, 0.0)).astype(np.int64), 0, axis.size - 2)
    into = np.where(inside, position - below, 0.0)
    rows = np.arange(values.shape[0])[:, None]
    read = values[rows, below] * (1 - into) + values[rows, below + 1] * into
    return np.where(inside, read, np.nan)


def _emission_times(track: _Track) -> np.ndarray:
    """The times (s) the vehicle's emission is followed at, from its start to the record's end: at
    most _LONGEST_EMISSION_STEP_S apart, nearer where the vehicle nears a receiver."""
    end_s = track.sample_count / track.sampling_frequency_hz
    fine_s = np.linspace(
        track.start_time_s, end_s, math.ceil((end_s - track.start_time_s) / _FINE_STEP_S) + 1
    )
    steps_s = np.full(fine_s.size, _LONGEST_EMISSION_STEP_S)
    if track.speed_m_per_s != 0:
        along_m, across_m = track.position(fine_s)
        receivers_m = np.sort(track.receiver_positions_m)
        after = np.clip(np.searchsorted(receivers_m, along_m), 1, receivers_m.size - 1)
        gaps_m = np.minimum(
            np.abs(along_m - receivers_m[after - 1]), np.abs(along_m - receivers_m[after])
        )
        nearest_m = np.maximum(np.hypot(gaps_m, across_m), track.spacing_m / 2)
        speed_m_per_s = abs(track.speed_m_per_s)
        bend_s = np.sqrt(
            8
            * np.radians(_BEND_ANGLE_DEGREES)
            * nearest_m
            / (track.max_wavenumber_rad_per_m * speed_m_per_s**2)
        )
        steps_s = np.minimum(steps_s, np.minimum(_MOVE_SHARE * nearest_m / speed_m_per_s, bend_s))
    rates_hz = 1 / steps_s
    count = np.concatenate(([0.0], np.cumsum((rates_hz[1:] + rates_hz[:-1]) / 2 * np.diff(fine_s))))
    return np.interp(np.linspace(0.0, count[-1], math.ceil(count[-1]) + 2), count, fine_s)


def _envelopes(track: _Track, emitted: np.ndarray, times_s: np.ndarray) -> np.ndarray:
    """Each slice's complex envelope of the force whose spectrum at the band's bins is `emitted`,
    at `times_s` (times, slices): the slice's part of the noise is its real part times
    exp(2πi·f·t), f the slice's frequency."""
    envelopes = np.zeros((times_s.size, track.slices_hz.size), dtype=np.complex128)
    for slice_index, centre_hz in enumerate(track.slices_hz.tolist()):
        mine = track.bin_slices == slice_index
        if not mine.any():
            continue
        turns = np.exp(
            2j
            * np.pi
            * np.outer(times_s - track.start_time_s, track.bin_frequencies_hz[mine] - centre_hz)
        )
        # numpy's own sum, not a BLAS product: the same to the last bit at any thread count.
        envelopes[:, slice_index] = np.einsum("tb,b->t", turns, emitted[mine])
    return (
        envelopes
        * (2 / track.emitted_sample_count)
        * np.exp(-2j * np.pi * track.slices_hz * track.start_time_s)
    )


def _vehicle_waves(track: _Track, emitted: np.ndarray, order: int) -> np.ndarray:
    """The traces (receivers, samples) of the vehicle of `track` emitting the force whose spectrum
    at its band's bins is `emitted`, unscaled: each mode's slices heard at each receiver,
    differentiated `order` times (the module's physics)."""
    emission_times_s = _emission_times(track)
    envelopes = _envelopes(track, emitted, emission_times_s)
    along_m, across_m = track.position(emission_times_s)
    record_times_s = np.arange(track.sample_count) / track.sampling_frequency_hz
    floor_m = track.spacing_m / 2
    traces = np.zeros((track.receiver_positions_m.size, track.sample_count))
    for receiver_index, receiver_m in enumerate(track.receiver_positions_m.tolist()):
        along_offsets_m = along_m - receiver_m
        distances_m = np.hypot(along_offsets_m, across_m)
        towards = along_offsets_m * track.direction[0] + across_m * track.direction[1]
        rate_m_per_s = np.where(
            distances_m > 0,
            track.speed_m_per_s * towards / np.where(distances_m > 0, distances_m, 1.0),
            0.0,
        )
        ends_m = np.full(emission_times_s.size, receiver_m)
        for mode_along in track.alongs:
            slowness_s_per_m = _between(mode_along.phase.mean(along_m, ends_m), *track.shift)
            if np.isfinite(slowness_s_per_m).any():
                slownesses_s_per_m = (
                    slowness_s_per_m,
                    _between(mode_along.group.mean(along_m, ends_m), *track.shift),
                )
                excited = attenuated_excitations(
                    _between(mode_along.excitations.between(along_m, ends_m), *track.shift),
                    track.grid_hz,
                    track.quality_factor,
                )
                traces[receiver_index] += _heard(
                    track,
                    emission_times_s,
                    envelopes,
                    slownesses_s_per_m,
                    excited,
                    (distances_m, np.maximum(distances_m, floor_m)),
                    rate_m_per_s,
                    record_times_s,
                    order,
                )
    return traces


def _heard(
    track: _Track,
    emission_times_s: np.ndarray,
    envelopes: np.ndarray,
    slownesses_s_per_m: tuple[np.ndarray, np.ndarray],
    excitations_m_per_n: np.ndarray,
    distances_m: tuple[np.ndarray, np.ndarray],
    rate_m_per_s: np.ndarray,
    record_times_s: np.ndarray,
    order: int,
) -> np.ndarray:
    """One mode of the vehicle at one receiver, at the record's `record_times_s` (s): emitted at
    `emission_times_s` (s) at the distances d (m) changing at the rate `rate_m_per_s` (m/s), along
    paths of the elastic phase and group slowness `slownesses_s_per_m` and of the
    `excitations_m_per_n` (m/N) (times, the track's grid; each read at the frequency Q shifts its
    frequency to), each slice's envelope `envelopes` (times, slices) heard after its group delay at
    the frequency its Doppler shift makes it, with the mode's excitation and Green's function
    there (its amplitude at the distances d floored: `distances_m` is both, the true and the
    floored) and the compression of time, differentiated `order` times at that frequency."""
    slowness_s_per_m, group_slowness_s_per_m = slownesses_s_per_m
    true_distances_m, floored_distances_m = distances_m
    angular_frequencies_rad_per_s = 2 * np.pi * track.grid_hz
    amplitudes = mode_weights(slowness_s_per_m, track.grid_hz) * excitations_m_per_n
    real_wavenumbers_rad_per_m = np.real(
        wavenumbers(slowness_s_per_m, group_slowness_s_per_m, track.grid_hz, track.quality_factor)
    )
    group = _attenuated_group_slowness(real_wavenumbers_rad_per_m, angular_frequencies_rad_per_s)
    emitted = 2 * np.pi * track.slices_hz
    received = np.broadcast_to(emitted, (emission_times_s.size, emitted.size)).copy()
    for _ in range(_NEWTON_STEPS):  # 2πf' = 2πf - Re k(f')·dr/dt
        doppler = (
            received
            - emitted
            + _read(real_wavenumbers_rad_per_m, received, angular_frequencies_rad_per_s)
            * rate_m_per_s[:, None]
        )
        received = received - doppler / (
            1 + _read(group, received, angular_frequencies_rad_per_s) * rate_m_per_s[:, None]
        )
    there = (
        _read(slowness_s_per_m, received, angular_frequencies_rad_per_s),
        _read(group, received, angular_frequencies_rad_per_s),
        _read(amplitudes, received, angular_frequencies_rad_per_s),
    )
    # The elastic group slowness, which damps.
    damping = _read(group_slowness_s_per_m, received, angular_frequencies_rad_per_s)
    ok = np.isfinite(there[0]) & np.isfinite(there[1]) & np.isfinite(received) & (there[2] > 0)
    ok &= np.isfinite(damping)
    heard_wavenumbers_rad_per_m = np.zeros(ok.shape, dtype=np.complex128)
    heard_wavenumbers_rad_per_m[ok] = wavenumbers(
        there[0][ok], damping[ok], received[ok] / (2 * np.pi), track.quality_factor
    )
    wave = np.zeros(ok.shape, dtype=np.complex128)
    wave[ok] = there[2][ok] * green(
        heard_wavenumbers_rad_per_m[ok], np.broadcast_to(floored_distances_m[:, None], ok.shape)[ok]
    )
    wave[ok] *= (1j * received[ok]) ** order
    trace = np.zeros(record_times_s.size)
    for slice_index in range(emitted.size):
        valid = ok[:, slice_index]
        if not valid.any():
            continue
        # Where the mode is missing, the delay and the phase are carried over from where it is:
        # it adds nothing there, and the times stay in order.
        delay_s = np.interp(
            emission_times_s,
            emission_times_s[valid],
            (there[1][:, slice_index] * true_distances_m)[valid],
        )
        bent = (
            received[:, slice_index] * there[1][:, slice_index]
            - heard_wavenumbers_rad_per_m[:, slice_index].real
        ) * true_distances_m
        phase = np.interp(emission_times_s, emission_times_s[valid], bent[valid])
        phase = phase + emitted[slice_index] * emission_times_s
        arrival_s = emission_times_s + delay_s
        # A path's average can change faster than the motion lets a travel time change (by the
        # eikonal equation, at most the slowness where the vehicle is times its speed), most where
        # the ground changes along the line: later noise would then arrive before earlier. The
        # later is not heard: only the noise that arrives after all the noise emitted before it
        # is, compressed no more than the motion alone can.
        kept = np.concatenate(([True], arrival_s[1:] > np.maximum.accumulate(arrival_s)[:-1]))
        # The stationary phase's amplitude, 1 / sqrt|det| of its phase's Hessian: the geometric
        # mean of the time's compression along the arrivals (which the group delay's change with
        # the Doppler shift bends) and of the motion's own, 1 / (1 + S·dr/dt).
        warped = np.minimum(np.gradient(emission_times_s[kept], arrival_s[kept]), track.compression)
        moving = 1 / (
            1
            + np.interp(emission_times_s, emission_times_s[valid], there[1][valid, slice_index])
            * rate_m_per_s
        )
        amplitude = (
            wave[:, slice_index]
            * np.exp(1j * heard_wavenumbers_rad_per_m[:, slice_index].real * floored_distances_m)
            * envelopes[:, slice_index]
        )
        amplitude = np.sqrt(warped * moving[kept]) * np.where(valid, amplitude, 0.0)[kept]
        heard = np.interp(record_times_s, arrival_s[kept], amplitude)
        trace += np.real(
            heard * np.exp(1j * np.interp(record_times_s, arrival_s[kept], phase[kept]))
        )
    return trace


def _still_rms(track: _Track, emitted: np.ndarray, order: int) -> float:
    """The RMS of the force whose spectrum at the band's bins is `emitted` heard at the receiver
    nearest the track's closest point to the line's middle, from the vehicle held still there
    (each slice through the modes at its frequency, as the vehicle's), differentiated `order`
    times."""
    along_m, across_m = track.closest_m
    nearest = int(np.argmin(np.hypot(track.receiver_positions_m - along_m, across_m)))
    receiver_m = float(track.receiver_positions_m[nearest])
    distances_m = np.array([[max(math.hypot(receiver_m - along_m, across_m), track.spacing_m / 2)]])
    at = np.searchsorted(track.grid_hz, track.slices_hz)
    heard = np.zeros(track.slices_hz.size, dtype=np.complex128)
    starts_m, ends_m = np.array([along_m]), np.array([receiver_m])
    for mode_along in track.alongs:
        excited = attenuated_excitations(
            _between(mode_along.excitations.between(starts_m, ends_m), *track.shift),
            track.grid_hz,
            track.quality_factor,
        )
        heard += _waves(
            _between(mode_along.phase.mean(starts_m, ends_m), *track.shift),
            _between(mode_along.group.mean(starts_m, ends_m), *track.shift),
            excited,
            track.grid_hz,
            track.quality_factor,
            distances_m,
        )[0, at]
    heard *= (2j * np.pi * track.slices_hz) ** order
    power = np.abs(emitted * heard[track.bin_slices]) ** 2
    return math.sqrt(2 * float(np.sum(power))) / track.emitted_sample_count
