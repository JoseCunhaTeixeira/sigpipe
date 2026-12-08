"""The passive records: noise sources whose waves travel through a line's ground along its modes 0
and 1, with the modal shots' constant Q (their wavenumbers, Green's function and fades, shared
from modal). A distant noise field (passive_record) is a passive line's ambient noise; a passing
vehicle (vehicle_record) is traffic, on any line. Every random draw comes from the numpy
Generator given, so a seed gives the same record to the last bit, and every argument is checked
before the first draw.

The physics' choices:
- A path's slowness is the shots' and the truth's (paths.path_slowness: the integral of 1/c over
  it divided by its length, 1/c linear between the points of the line's lattice, `path_step`
  apart), read for every path from one integral along the line (paths.SlownessAlong): on a
  straight path from a source off the line to a receiver, x varies linearly with the path's
  length (the ground varies along x only), so its slowness is that of x between the two; a path
  lacks a mode where a point it reads does. A line whose shots and truth take their grounds at a
  step passes it here too: the field, the vehicle, the shots and the truth read one integral of
  the same grounds. A path's group slowness is read so too (paths.group_slowness_along), and both
  at the frequencies Q shifts them to (modes.wavenumbers). The modes are computed at GRID's
  frequencies only, which every record shares (and the modes' cache with them), and are
  interpolated between them, where the truth is computed at the frequencies asked: where two modes
  nearly meet (an osculation, on grounds of strong contrasts), mode 0 changes within GRID's half
  hertz faster than that, and the records' phases there are approximate.
- Every source is a vertical force at the surface, as a shot is (modes): its force the causal
  half-integral of its noise, as a shot's is of its wavelet, so that on a uniform half-space its
  waves have its noise's spectrum; modes 0 and 1 excited as it excites them, the excitation between
  its column and each receiver's, computed at GRID's frequencies as the slowness is and read between
  them so too. Q then favours the mode of the faster group velocity far away (it loses less per
  metre).
- The noise field: each of its sources lies at an azimuth drawn uniformly within
  azimuth_spread_degrees around azimuth_degrees (the direction it lies in from the line's middle, in
  degrees counterclockwise from the line's direction: 0 beyond the line's end, 180 beyond its start,
  90 and 270 abeam on either side), at a distance drawn uniformly from min_distance to max_distance.
  Each emits stationary noise in the band, Gaussian at every frequency, its amplitude spectrum its
  own tilt (f / the band's centre)^alpha (alpha drawn in [-1, 1]) at the same mean power over the
  band as every other source's. Its waves reach a receiver in the far-field form
  √(2/(πkr))·e^(-i(kr + π/4)), r floored at half a receiver spacing: the sources are meant far (a
  wavelength or more), where the Hankel form tends to it; a nearer one is made all the same. The
  noise is periodic over the record, so its delays are circular and need no padding: the record is a
  stretch of a stationary field. Its spectrum is summed source by source (memory holds one source's
  spectrum beside the sum), the modes' slowness interpolated from GRID's frequencies to the
  record's; the record is scaled to an RMS of 1 over all its samples.
- The vehicle moves at `speed` (m/s; negative: the other way) on a straight track heading
  heading_degrees (0: along the line towards its end, 90: across it; counterclockwise, as the
  azimuths), its closest point to the line's middle `offset` (m) to the left of its heading (for
  heading 0, `offset` off the line; for heading 90, on the line, `offset` before its middle),
  reached `pass_time` (s) into the record. It emits noise in its band, flat, all the time: each
  instant of it emitted where the vehicle then is, through each mode's causal Green's function
  (the Hankel form: the vehicle passes within a wavelength of receivers); a track of point
  sources. The Green's function's amplitude is taken at distances floored at half a spacing, its
  delays and phase at the true ones (as the shots' body waves): the vehicle may drive over a
  receiver.
- That sum is taken slice by slice of the noise's spectrum (half a hertz wide, around GRID's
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
    GRID,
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
# GRID's step (Hz): the vehicle's noise is sliced around GRID's frequencies, this wide.
_GRID_STEP = float(GRID[1] - GRID[0])
# The vehicle's emission is followed at times at most _LONGEST_EMISSION_STEP (s) apart (its
# slices' envelopes, a quarter of a hertz wide, are then read within 0.3 %), the vehicle moving
# at most _MOVE_SHARE of its distance to the nearest receiver between two, and the phase of its
# waves bending at most _BEND_ANGLE radians from a line between two; that distance is found every
# _FINE_STEP (s).
_LONGEST_EMISSION_STEP = 0.05
_MOVE_SHARE = 0.2
_BEND_ANGLE = 0.01
_FINE_STEP = 0.001
# Newton's steps for the frequency a receiver hears (each a slice's Doppler shift).
_NEWTON_STEPS = 6


def passive_record(
    ground: Ground,
    receiver_positions: np.ndarray,
    sampling_frequency: float,
    duration: float,
    field: PassiveField,
    rng: np.random.Generator,
    *,
    quality_factor: float,
    quantity: MotionQuantity,
    path_step: float = 1.0,
) -> np.ndarray:
    """The traces (receivers, samples; float64) of the noise field `field` around `ground` at the
    receivers at `receiver_positions` (m along the line), sampled at `sampling_frequency` (Hz) for
    `duration` (s), its waves through the line's mode 0 and mode 1 with the quality factor
    `quality_factor`, the grounds taken at the lattice of `path_step` (m), the record the ground's
    `quantity`; scaled to an RMS of 1. The physics is the module's."""
    receiver_positions = np.asarray(receiver_positions)
    spacing = _check_record(
        receiver_positions, sampling_frequency, duration, quality_factor, path_step
    )
    low, high = field.min_frequency, field.max_frequency
    _check_band(low, high)
    _check_nyquist(high, sampling_frequency, "the field's band")
    sample_count = round(duration * sampling_frequency)
    frequencies = np.fft.rfftfreq(sample_count, 1 / sampling_frequency)
    bins = np.flatnonzero((frequencies >= low) & (frequencies <= high))
    if bins.size == 0:
        raise ValueError(
            f"The band {low:g} to {high:g} Hz holds no frequency of a record of {duration} s"
        )
    band_frequencies = frequencies[bins]
    grid, shift = _shifted_onto_grid(band_frequencies, quality_factor)
    _check_mode_0(_columns(ground, receiver_positions, path_step), grid)

    azimuths = np.radians(
        field.azimuth_degrees
        + field.azimuth_spread_degrees * (rng.random(field.source_count) - 0.5)
    )
    middle_distances = rng.uniform(field.min_distance, field.max_distance, field.source_count)
    tilts = rng.uniform(*_TILT_EXPONENTS, field.source_count)
    middle = float(receiver_positions.max() + receiver_positions.min()) / 2
    source_positions = middle + middle_distances * np.cos(azimuths)
    source_offsets = middle_distances * np.sin(azimuths)

    alongs = _alongs(ground, receiver_positions, grid, path_step)
    centre = math.sqrt(low * high)
    half_integral = half_integral_factors(band_frequencies)
    spectra = np.zeros((receiver_positions.size, frequencies.size), dtype=np.complex128)
    for source in range(field.source_count):
        shape = (band_frequencies / centre) ** tilts[source]
        shape /= math.sqrt(float(np.mean(shape**2)))
        force = (shape * half_integral) * (
            rng.standard_normal(band_frequencies.size)
            + 1j * rng.standard_normal(band_frequencies.size)
        )
        distances = np.maximum(
            np.hypot(receiver_positions - source_positions[source], source_offsets[source]),
            spacing / 2,
        )[:, None]
        starts = np.full(receiver_positions.size, source_positions[source])
        waves = np.zeros((receiver_positions.size, band_frequencies.size), dtype=np.complex128)
        for along in alongs:
            waves += _waves(
                _between(along.phase.mean(starts, receiver_positions), *shift),
                _between(along.group.mean(starts, receiver_positions), *shift),
                attenuated_excitations(
                    _between(along.excitations.between(starts, receiver_positions), *shift),
                    band_frequencies,
                    quality_factor,
                ),
                band_frequencies,
                quality_factor,
                distances,
                far_field=True,
            )
        spectra[:, bins] += force * waves
    if order := ORDER[quantity]:
        spectra *= (2j * np.pi * frequencies) ** order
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
    receiver_positions: np.ndarray,
    sampling_frequency: float,
    duration: float,
    speed: float,
    rng: np.random.Generator,
    *,
    quality_factor: float,
    quantity: MotionQuantity,
    heading_degrees: float = 0.0,
    offset: float = 5.0,
    pass_time: float | None = None,
    min_frequency: float = 5.0,
    max_frequency: float = 40.0,
    path_step: float = 1.0,
) -> np.ndarray:
    """The traces (receivers, samples; float64) of a vehicle passing the receivers on `ground` at
    `receiver_positions` (m along the line), sampled at `sampling_frequency` (Hz) for `duration`
    (s): moving at `speed` (m/s) heading `heading_degrees` (0: along the line towards its end; 90:
    across it), its track's closest point to the line's middle `offset` (m) from it, reached
    `pass_time` (s) into the record (None: mid-record), emitting noise from `min_frequency` to
    `max_frequency` (Hz) whose waves travel the line's mode 0 and mode 1 with the quality factor
    `quality_factor`, the grounds taken at the lattice of `path_step` (m), the record the ground's
    `quantity`. Scaled so that the vehicle held still at that closest point gives its nearest
    receiver an RMS of 1. The physics is the module's."""
    receiver_positions = np.asarray(receiver_positions)
    spacing = _check_record(
        receiver_positions, sampling_frequency, duration, quality_factor, path_step
    )
    if not math.isfinite(speed):
        raise ValueError(f"speed must be finite, got {speed}")
    if not math.isfinite(heading_degrees):
        raise ValueError(f"heading_degrees must be finite, got {heading_degrees}")
    if not (math.isfinite(offset) and offset >= 0):
        raise ValueError(f"offset must be finite and >= 0, got {offset}")
    passing = duration / 2 if pass_time is None else pass_time
    if not math.isfinite(passing):
        raise ValueError(f"pass_time must be finite, got {pass_time}")
    _check_band(min_frequency, max_frequency)
    _check_nyquist(max_frequency, sampling_frequency, "the vehicle's band")
    track = _track(
        ground,
        receiver_positions,
        spacing,
        sampling_frequency,
        duration,
        speed,
        quality_factor,
        heading_degrees,
        offset,
        passing,
        (min_frequency, max_frequency),
        path_step,
    )
    noise = rng.standard_normal(track.bins.size) + 1j * rng.standard_normal(track.bins.size)
    force = noise * half_integral_factors(track.bin_frequencies)
    order = ORDER[quantity]
    return _vehicle_waves(track, force, order) / _still_rms(track, force, order)


def _check_band(min_frequency: float, max_frequency: float) -> None:
    if not float(GRID[0]) <= min_frequency < max_frequency <= float(GRID[-1]):
        raise ValueError(
            f"A band must be min_frequency < max_frequency within the modes' grid ({GRID[0]:g} "
            f"to {GRID[-1]:g} Hz), got {min_frequency} to {max_frequency} Hz"
        )


def _check_record(
    receiver_positions: np.ndarray,
    sampling_frequency: float,
    duration: float,
    quality_factor: float,
    path_step: float,
) -> float:
    """Raise ValueError on a record that cannot be made; return the receivers' spacing (m), the
    median gap between neighbours."""
    if (
        receiver_positions.ndim != 1
        or receiver_positions.size < 2
        or not np.isfinite(receiver_positions).all()
    ):
        raise ValueError(f"A record needs at least 2 receivers, got positions {receiver_positions}")
    spacing = float(np.median(np.diff(np.sort(receiver_positions))))
    if not spacing > 0:
        raise ValueError(f"The receivers must stand apart, got positions {receiver_positions}")
    if not (math.isfinite(sampling_frequency) and sampling_frequency > 0):
        raise ValueError(f"sampling_frequency must be > 0, got {sampling_frequency}")
    if not (math.isfinite(duration) and duration * sampling_frequency >= 1):
        raise ValueError(f"duration must hold a sample at least, got {duration}")
    if not quality_factor > 0:
        raise ValueError(f"quality_factor must be > 0, got {quality_factor}")
    if not (math.isfinite(path_step) and path_step > 0):
        raise ValueError(f"path_step must be finite and > 0, got {path_step}")
    return spacing


def _check_nyquist(highest_frequency: float, sampling_frequency: float, what: str) -> None:
    if not highest_frequency < sampling_frequency / 2:
        raise ValueError(
            f"The record's Nyquist frequency ({sampling_frequency / 2:g} Hz) must be above {what} "
            f"({highest_frequency:g} Hz)"
        )


def _grid_over(low: float, high: float) -> np.ndarray:
    """GRID's frequencies (Hz) from the last at or below `low` to the first at or above `high`,
    two at least."""
    first = math.floor((low - GRID[0]) / _GRID_STEP)
    last = max(math.ceil((high - GRID[0]) / _GRID_STEP), first + 1)
    if last > GRID.size - 1:
        first, last = first - 1, GRID.size - 1
    return GRID[first : last + 1]


def _nearest_on_grid(frequencies: np.ndarray) -> np.ndarray:
    """The index in GRID of the GRID frequency nearest each of `frequencies` (Hz), halves to the
    even index."""
    return np.rint((frequencies - GRID[0]) / _GRID_STEP).astype(np.int64)


def _shifted_onto_grid(
    frequencies: np.ndarray, quality_factor: float
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """The GRID frequencies (Hz) the modes are computed at for waves of `quality_factor` at
    `frequencies` (Hz, increasing, within GRID's range): those over
    modes.shifted_frequencies(frequencies, quality_factor), where the waves read their curves; and
    where each shifted frequency lies on them (the index of the one below it, and its share of the
    way to the next: `_between`)."""
    shifted = shifted_frequencies(frequencies, quality_factor)
    grid = _grid_over(float(shifted[0]), float(shifted[-1]))
    below = np.clip(np.searchsorted(grid, shifted, side="right") - 1, 0, grid.size - 2)
    return grid, (below, (shifted - grid[below]) / (grid[below + 1] - grid[below]))


def _between(values: np.ndarray, below: np.ndarray, fraction: np.ndarray) -> np.ndarray:
    """values (any, then GRID frequencies) read linearly between the frequencies `below` and the
    next, `fraction` of the way (`_shifted_onto_grid`): NaN where either is."""
    return values[..., below] * (1 - fraction) + values[..., below + 1] * fraction


def _columns(
    ground: Ground, receiver_positions: np.ndarray, path_step: float
) -> list[VelocityModel]:
    """Every column a path along `ground` can cross: the column at every point of the lattice of
    `path_step` over the span its receivers and its changes cover, one past it each way (its two
    ends', and a channel's lens, which is at least a metre wide, so wider than a step of a metre or
    less), the water table in them."""
    span = change_span(ground, receiver_positions)
    return [ground.column(position) for position in lattice(span, path_step).tolist()]


class _ModeAlong(Model):
    """A mode's phase and group slowness and its excitations along a line (paths)."""

    phase: SlownessAlong
    group: SlownessAlong
    excitations: ExcitationsAlong


def _alongs(
    ground: Ground, receiver_positions: np.ndarray, frequencies: np.ndarray, path_step: float
) -> tuple[_ModeAlong, ...]:
    """Each passive mode's phase and group slowness and excitations along `ground` at
    `frequencies` (Hz), on its lattice of `path_step` over the span its receivers and its changes
    cover: every path of the field or of a vehicle, however far its source, reads them."""
    span = change_span(ground, receiver_positions)
    return tuple(
        _ModeAlong(
            phase=slowness_along(ground, span, mode, frequencies, path_step),
            group=group_slowness_along(ground, span, mode, frequencies, path_step),
            excitations=excitations_along(ground, span, mode, frequencies, path_step),
        )
        for mode in _MODES
    )


def _check_mode_0(columns: list[VelocityModel], frequencies: np.ndarray) -> None:
    """Raise ValueError unless mode 0 exists in all of `columns` at some of `frequencies` (Hz):
    then every path has it there, and the record holds waves."""
    shared = np.ones(frequencies.size, dtype=bool)
    for column in columns:
        shared &= np.isfinite(phase_velocities(column, 0, frequencies))
    if not shared.any():
        raise ValueError(
            "Mode 0 must exist under the whole line at some frequency from "
            f"{frequencies[0]:g} to {frequencies[-1]:g} Hz"
        )


def _waves(
    slowness: np.ndarray,
    group_slowness: np.ndarray,
    excitations: np.ndarray,
    frequencies: np.ndarray,
    quality_factor: float,
    distances: np.ndarray,
    *,
    far_field: bool = False,
) -> np.ndarray:
    """A mode's waves (complex, the shape of `slowness`, whose last axis is `frequencies`, Hz) at
    `distances` (m, broadcast against it): its weights times its `excitations` (m/N, the paths')
    times its Green's function of `quality_factor` along the paths' slowness and group slowness
    (at the shifted frequencies); 0 where it is missing."""
    exists = np.isfinite(slowness) & np.isfinite(group_slowness)
    existing_frequencies = np.broadcast_to(frequencies, slowness.shape)[exists]
    existing_distances = np.broadcast_to(distances, slowness.shape)[exists]
    wavenumber_values = wavenumbers(
        slowness[exists], group_slowness[exists], existing_frequencies, quality_factor
    )
    wave = np.zeros(slowness.shape, dtype=np.complex128)
    amplitudes = mode_weights(slowness, frequencies) * excitations
    wave[exists] = amplitudes[exists] * green(
        wavenumber_values, existing_distances, far_field=far_field
    )
    return wave


class _Track(Model):
    """A vehicle's track over a line, and the frequencies and times its waves are taken at: the
    line's receivers (their spacing), the record (its sampling frequency and samples), the vehicle's
    speed (m/s, signed), its heading's direction, the track's closest point to the line's middle and
    when it is there (s), the quality factor, the step (m) of the lattice the grounds are taken at;
    the GRID frequencies its noise is sliced around and the ones its waves are taken at (the slices
    and their Doppler shifts), mode 0's and mode 1's phase and group slowness along the line and
    their excitations (`alongs`) at the GRID frequencies over those that Q shifts them to, and where
    the shifted ones lie on them (`shift`: _shifted_onto_grid), the largest real wavenumber of its
    waves (rad/m), the most the motion can compress their time (1 / (1 - |speed|·S), S their largest
    group slowness), and its emission: from `start_time` (s, before the record),
    `emitted_sample_count` samples, its spectrum at the rfft bins `bins` (the band's), of
    frequencies `bin_frequencies` (Hz), each heard in the slice `bin_slices` (the slices' index of
    its nearest GRID frequency)."""

    receiver_positions: Array
    spacing: float
    sampling_frequency: float
    sample_count: int
    speed: float
    direction: tuple[float, float]
    closest: tuple[float, float]
    pass_time: float
    quality_factor: float
    path_step: float
    slices: Array
    grid: Array
    shift: tuple[Array, Array]
    alongs: tuple[_ModeAlong, ...]
    max_wavenumber: float
    compression: float
    start_time: float
    emitted_sample_count: int
    bins: Array
    bin_frequencies: Array
    bin_slices: Array

    def position(self, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The vehicle's position (along the line, and off it; m) at `times` (s)."""
        travelled = self.speed * (times - self.pass_time)
        return (
            self.closest[0] + travelled * self.direction[0],
            self.closest[1] + travelled * self.direction[1],
        )


def _track(
    ground: Ground,
    receiver_positions: np.ndarray,
    spacing: float,
    sampling_frequency: float,
    duration: float,
    speed: float,
    quality_factor: float,
    heading_degrees: float,
    offset: float,
    pass_time: float,
    band: tuple[float, float],
    path_step: float,
) -> _Track:
    """The track of a vehicle as vehicle_record's arguments (checked) give it. ValueError for a
    vehicle too fast for its waves, or whose Doppler shift takes its band out of the modes' grid
    or past the record's Nyquist frequency."""
    heading = math.radians(heading_degrees)
    direction = (math.cos(heading), math.sin(heading))
    middle = float(receiver_positions.max() + receiver_positions.min()) / 2
    half = float(receiver_positions.max() - receiver_positions.min()) / 2
    closest = (middle - offset * direction[1], offset * direction[0])
    first, last = (int(index) for index in _nearest_on_grid(np.array(band)))
    slices = GRID[first : last + 1]
    columns = _columns(ground, receiver_positions, path_step)
    _check_mode_0(columns, slices)
    # The modes are read over the frequencies the slices are heard at: f / (1 ± |speed|·S), S
    # the largest phase slowness there; the vehicle is slower than its slowest waves' share.
    low_index, high_index = first - 1, last + 1
    while True:
        grid = GRID[max(low_index, 0) : min(high_index, GRID.size - 1) + 1]
        phase, group = _slowest(columns, grid, quality_factor)
        if not abs(speed) * max(phase, group) < _SPEED_SHARE:
            raise ValueError(
                f"The vehicle must be slower than {_SPEED_SHARE:g} of the slowest velocity of its "
                f"waves ({1 / max(phase, group):.1f} m/s), got speed {speed}"
            )
        doppler = abs(speed) * phase
        wider = (
            math.floor((slices[0] / (1 + doppler) - GRID[0]) / _GRID_STEP) - 1,
            math.ceil((slices[-1] / (1 - doppler) - GRID[0]) / _GRID_STEP) + 1,
        )
        if wider[0] >= low_index and wider[1] <= high_index:
            break
        low_index, high_index = min(low_index, wider[0]), max(high_index, wider[1])
    if slices[0] / (1 + doppler) < GRID[0] or slices[-1] / (1 - doppler) > GRID[-1]:
        raise ValueError(
            f"The vehicle's Doppler shift takes its band ({band[0]:g} to {band[1]:g} Hz) out of "
            f"the modes' grid ({GRID[0]:g} to {GRID[-1]:g} Hz) at speed {speed}"
        )
    _check_nyquist(
        band[1] / (1 - doppler), sampling_frequency, "the vehicle's band shifted by its Doppler"
    )
    # Emitted from before the record: by the record's start its first noise has reached every
    # receiver through the slowest waves (the later noise arrives later, the vehicle being slower
    # than them). Then it starts at most offset + half + |speed| (lead + |pass_time|) from a
    # receiver, which they cross in the lead: lead >= reach·S / (1 - |speed|·S).
    reach = offset + half + abs(speed) * abs(pass_time)
    lead = reach * group / (1 - abs(speed) * group)
    lead_sample_count = math.ceil(lead * sampling_frequency)
    sample_count = round(duration * sampling_frequency)
    emitted_sample_count = sample_count + lead_sample_count
    frequencies = np.fft.rfftfreq(emitted_sample_count, 1 / sampling_frequency)
    bins = np.flatnonzero((frequencies >= band[0]) & (frequencies <= band[1]))
    if bins.size == 0:
        raise ValueError(f"The vehicle's band {band[0]:g} to {band[1]:g} Hz holds no frequency")
    curves, shift = _shifted_onto_grid(grid, quality_factor)
    return _Track(
        receiver_positions=receiver_positions,
        spacing=spacing,
        sampling_frequency=sampling_frequency,
        sample_count=sample_count,
        speed=speed,
        direction=direction,
        closest=closest,
        pass_time=pass_time,
        quality_factor=quality_factor,
        path_step=path_step,
        slices=slices,
        grid=grid,
        shift=shift,
        alongs=_alongs(ground, receiver_positions, curves, path_step),
        max_wavenumber=2 * math.pi * float(grid[-1]) * phase,
        compression=1 / (1 - abs(speed) * group),
        start_time=-lead_sample_count / sampling_frequency,
        emitted_sample_count=emitted_sample_count,
        bins=bins,
        bin_frequencies=frequencies[bins],
        # The rounding of the band's edges: monotonic, it keeps every bin within the slices.
        bin_slices=_nearest_on_grid(frequencies[bins]) - first,
    )


def _slowest(
    columns: list[VelocityModel], frequencies: np.ndarray, quality_factor: float
) -> tuple[float, float]:
    """The largest phase and group slowness (s/m, attenuated) of mode 0 and mode 1 over `columns`
    at `frequencies` (Hz, GRID's), their curves computed on GRID and read at the shifted
    frequencies."""
    phase = group = 0.0
    angular_frequencies = 2 * np.pi * frequencies
    curves, shift = _shifted_onto_grid(frequencies, quality_factor)
    for column in columns:
        for mode in (0, 1):
            slowness = _between(1 / phase_velocities(column, mode, curves), *shift)
            if not np.isfinite(slowness).any():
                continue
            # The real part of the wavenumbers takes no group slowness.
            real_wavenumbers = np.real(wavenumbers(slowness, slowness, frequencies, quality_factor))
            phase = max(phase, float(np.nanmax(real_wavenumbers / angular_frequencies)))
            groups = _attenuated_group_slowness(real_wavenumbers, angular_frequencies)
            if np.isfinite(groups).any():
                group = max(group, float(np.nanmax(groups)))
    return phase, group


def _attenuated_group_slowness(
    real_wavenumbers: np.ndarray, angular_frequencies: np.ndarray
) -> np.ndarray:
    """d Re(k) / d ω along the last axis (s/m): central differences where both neighbours are
    known, one-sided where one is; NaN where Re(k) is, or both its neighbours are."""
    slope = np.diff(real_wavenumbers, axis=-1) / np.diff(angular_frequencies)
    ahead = np.full(real_wavenumbers.shape, np.nan)
    behind = np.full(real_wavenumbers.shape, np.nan)
    ahead[..., :-1] = slope
    behind[..., 1:] = slope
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
    most _LONGEST_EMISSION_STEP apart, nearer where the vehicle nears a receiver."""
    end = track.sample_count / track.sampling_frequency
    fine = np.linspace(track.start_time, end, math.ceil((end - track.start_time) / _FINE_STEP) + 1)
    steps = np.full(fine.size, _LONGEST_EMISSION_STEP)
    if track.speed != 0:
        along, across = track.position(fine)
        receivers = np.sort(track.receiver_positions)
        after = np.clip(np.searchsorted(receivers, along), 1, receivers.size - 1)
        gaps = np.minimum(np.abs(along - receivers[after - 1]), np.abs(along - receivers[after]))
        nearest = np.maximum(np.hypot(gaps, across), track.spacing / 2)
        speed = abs(track.speed)
        bend = np.sqrt(8 * _BEND_ANGLE * nearest / (track.max_wavenumber * speed**2))
        steps = np.minimum(steps, np.minimum(_MOVE_SHARE * nearest / speed, bend))
    density = 1 / steps
    count = np.concatenate(([0.0], np.cumsum((density[1:] + density[:-1]) / 2 * np.diff(fine))))
    return np.interp(np.linspace(0.0, count[-1], math.ceil(count[-1]) + 2), count, fine)


def _envelopes(track: _Track, emitted: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Each slice's complex envelope of the force whose spectrum at the band's bins is `emitted`,
    at `times` (times, slices): the slice's part of the noise is its real part times
    exp(2πi·f·t), f the slice's frequency."""
    envelopes = np.zeros((times.size, track.slices.size), dtype=np.complex128)
    for slice_index, centre in enumerate(track.slices.tolist()):
        mine = track.bin_slices == slice_index
        if not mine.any():
            continue
        turns = np.exp(
            2j * np.pi * np.outer(times - track.start_time, track.bin_frequencies[mine] - centre)
        )
        # numpy's own sum, not a BLAS product: the same to the last bit at any thread count.
        envelopes[:, slice_index] = np.einsum("tb,b->t", turns, emitted[mine])
    return (
        envelopes
        * (2 / track.emitted_sample_count)
        * np.exp(-2j * np.pi * track.slices * track.start_time)
    )


def _vehicle_waves(track: _Track, emitted: np.ndarray, order: int) -> np.ndarray:
    """The traces (receivers, samples) of the vehicle of `track` emitting the force whose spectrum
    at its band's bins is `emitted`, unscaled: each mode's slices heard at each receiver,
    differentiated `order` times (the module's physics)."""
    emission_times = _emission_times(track)
    envelopes = _envelopes(track, emitted, emission_times)
    along, across = track.position(emission_times)
    record_times = np.arange(track.sample_count) / track.sampling_frequency
    floor = track.spacing / 2
    traces = np.zeros((track.receiver_positions.size, track.sample_count))
    for receiver_index, receiver in enumerate(track.receiver_positions.tolist()):
        along_offsets = along - receiver
        distances = np.hypot(along_offsets, across)
        towards = along_offsets * track.direction[0] + across * track.direction[1]
        rate = np.where(
            distances > 0, track.speed * towards / np.where(distances > 0, distances, 1.0), 0.0
        )
        ends = np.full(emission_times.size, receiver)
        for mode_along in track.alongs:
            slowness = _between(mode_along.phase.mean(along, ends), *track.shift)
            if np.isfinite(slowness).any():
                slownesses = slowness, _between(mode_along.group.mean(along, ends), *track.shift)
                excited = attenuated_excitations(
                    _between(mode_along.excitations.between(along, ends), *track.shift),
                    track.grid,
                    track.quality_factor,
                )
                traces[receiver_index] += _heard(
                    track,
                    emission_times,
                    envelopes,
                    slownesses,
                    excited,
                    (distances, np.maximum(distances, floor)),
                    rate,
                    record_times,
                    order,
                )
    return traces


def _heard(
    track: _Track,
    emission_times: np.ndarray,
    envelopes: np.ndarray,
    slownesses: tuple[np.ndarray, np.ndarray],
    excitations: np.ndarray,
    distances: tuple[np.ndarray, np.ndarray],
    rate: np.ndarray,
    record_times: np.ndarray,
    order: int,
) -> np.ndarray:
    """One mode of the vehicle at one receiver, at the record's `record_times` (s): emitted at
    `emission_times` (s) at the distances d (m) changing at the rate `rate` (m/s), along paths of
    the elastic phase and group slowness `slownesses` and of the `excitations` (m/N) (times, the
    track's grid; each read at the frequency Q shifts its frequency to), each slice's envelope
    `envelopes` (times, slices) heard after its group delay at the frequency its Doppler shift
    makes it, with the mode's excitation and Green's function there (its amplitude at the
    distances d floored: `distances` is both, the true and the floored) and the compression of
    time, differentiated `order` times at that frequency."""
    slowness, group_slowness = slownesses
    true_distances, floored_distances = distances
    angular_frequencies = 2 * np.pi * track.grid
    amplitudes = mode_weights(slowness, track.grid) * excitations
    real_wavenumbers = np.real(
        wavenumbers(slowness, group_slowness, track.grid, track.quality_factor)
    )
    group = _attenuated_group_slowness(real_wavenumbers, angular_frequencies)
    emitted = 2 * np.pi * track.slices
    received = np.broadcast_to(emitted, (emission_times.size, emitted.size)).copy()
    for _ in range(_NEWTON_STEPS):  # 2πf' = 2πf - Re k(f')·dr/dt
        doppler = (
            received
            - emitted
            + _read(real_wavenumbers, received, angular_frequencies) * rate[:, None]
        )
        received = received - doppler / (
            1 + _read(group, received, angular_frequencies) * rate[:, None]
        )
    there = (
        _read(slowness, received, angular_frequencies),
        _read(group, received, angular_frequencies),
        _read(amplitudes, received, angular_frequencies),
    )
    # The elastic group slowness, which damps.
    damping = _read(group_slowness, received, angular_frequencies)
    ok = np.isfinite(there[0]) & np.isfinite(there[1]) & np.isfinite(received) & (there[2] > 0)
    ok &= np.isfinite(damping)
    heard_wavenumbers = np.zeros(ok.shape, dtype=np.complex128)
    heard_wavenumbers[ok] = wavenumbers(
        there[0][ok], damping[ok], received[ok] / (2 * np.pi), track.quality_factor
    )
    wave = np.zeros(ok.shape, dtype=np.complex128)
    wave[ok] = there[2][ok] * green(
        heard_wavenumbers[ok], np.broadcast_to(floored_distances[:, None], ok.shape)[ok]
    )
    wave[ok] *= (1j * received[ok]) ** order
    trace = np.zeros(record_times.size)
    for slice_index in range(emitted.size):
        valid = ok[:, slice_index]
        if not valid.any():
            continue
        # Where the mode is missing, the delay and the phase are carried over from where it is:
        # it adds nothing there, and the times stay in order.
        delay = np.interp(
            emission_times,
            emission_times[valid],
            (there[1][:, slice_index] * true_distances)[valid],
        )
        bent = (
            received[:, slice_index] * there[1][:, slice_index]
            - heard_wavenumbers[:, slice_index].real
        ) * true_distances
        phase = np.interp(emission_times, emission_times[valid], bent[valid])
        phase = phase + emitted[slice_index] * emission_times
        arrival = emission_times + delay
        # A path's average can change faster than the motion lets a travel time change (by the
        # eikonal equation, at most the slowness where the vehicle is times its speed), most where
        # the ground changes along the line: later noise would then arrive before earlier. The
        # later is not heard: only the noise that arrives after all the noise emitted before it
        # is, compressed no more than the motion alone can.
        kept = np.concatenate(([True], arrival[1:] > np.maximum.accumulate(arrival)[:-1]))
        # The stationary phase's amplitude, 1 / sqrt|det| of its phase's Hessian: the geometric
        # mean of the time's compression along the arrivals (which the group delay's change with
        # the Doppler shift bends) and of the motion's own, 1 / (1 + S·dr/dt).
        warped = np.minimum(np.gradient(emission_times[kept], arrival[kept]), track.compression)
        moving = 1 / (
            1
            + np.interp(emission_times, emission_times[valid], there[1][valid, slice_index]) * rate
        )
        amplitude = (
            wave[:, slice_index]
            * np.exp(1j * heard_wavenumbers[:, slice_index].real * floored_distances)
            * envelopes[:, slice_index]
        )
        amplitude = np.sqrt(warped * moving[kept]) * np.where(valid, amplitude, 0.0)[kept]
        heard = np.interp(record_times, arrival[kept], amplitude)
        trace += np.real(heard * np.exp(1j * np.interp(record_times, arrival[kept], phase[kept])))
    return trace


def _still_rms(track: _Track, emitted: np.ndarray, order: int) -> float:
    """The RMS of the force whose spectrum at the band's bins is `emitted` heard at the receiver
    nearest the track's closest point to the line's middle, from the vehicle held still there
    (each slice through the modes at its frequency, as the vehicle's), differentiated `order`
    times."""
    along, across = track.closest
    nearest = int(np.argmin(np.hypot(track.receiver_positions - along, across)))
    receiver = float(track.receiver_positions[nearest])
    distances = np.array([[max(math.hypot(receiver - along, across), track.spacing / 2)]])
    at = np.searchsorted(track.grid, track.slices)
    heard = np.zeros(track.slices.size, dtype=np.complex128)
    starts, ends = np.array([along]), np.array([receiver])
    for mode_along in track.alongs:
        excited = attenuated_excitations(
            _between(mode_along.excitations.between(starts, ends), *track.shift),
            track.grid,
            track.quality_factor,
        )
        heard += _waves(
            _between(mode_along.phase.mean(starts, ends), *track.shift),
            _between(mode_along.group.mean(starts, ends), *track.shift),
            excited,
            track.grid,
            track.quality_factor,
            distances,
        )[0, at]
    heard *= (2j * np.pi * track.slices) ** order
    power = np.abs(emitted * heard[track.bin_slices]) ** 2
    return math.sqrt(2 * float(np.sum(power))) / track.emitted_sample_count
