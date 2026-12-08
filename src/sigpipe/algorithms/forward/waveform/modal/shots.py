"""The modal shot: a shot gather over a ground along a line, and its truth. The surface waves are
summed mode by mode in the Hankel form, so the near field is in them; the body waves and the air
wave are the wavelet placed at their arrival times, from the layers under the shot. The modes'
waves come from modes, which the passive records sum too.

The physics' choices:
- A shot is a vertical force at the surface pushing down, its time function (N) the wavelet's
  causal half-integral, as SPECFEM2D's: each mode is excited as the force excites it (modes: its
  excitation between the shot's column and each receiver's, m/N, and its Green's function), times
  its strength over its band in the content (ModeExcitation, the line's factor: 1 is the physics
  alone). On a uniform half-space its waves far off are so the wavelet's band turned by a
  quarter period; a layered ground's excitations tilt it. A record is the ground's motion,
  downward positive, in metres (or m/s, m/s²).
- Each arrival lies at the wavelet's time zero (objects.forward.wavelet): a band's onset, nothing of a
  body wave or of the air wave coming before it; a zero-phase wavelet's peak, what leads it
  before. The surface waves' is their wave's turned back by a quarter period (their spectrum
  times i; on a uniform half-space, the wavelet itself, delayed): the record's, its Hilbert
  transform, spreads on both sides of it (on the half-space below, 13 to 26 % of its peak and 1
  to 2 % of its energy before it), and a zero-phase wavelet's turned-back wave peaks on it.
- The modes are computed at the record's frequencies from where the wavelet's bottom edge has
  faded to GRID's top (paths.GRID, within which the wavelet's band must lie), and mode 0 must
  exist at each of them along every path: it is drawn to exist on GRID, and a shot whose paths
  lack it at a frequency between is refused. The record is synthesised long enough for waves a
  tenth as slow as the slowest Vs to cross the spread, then cut to its duration, so that mode 0
  arriving after it does not wrap round to its start; the higher modes' Airy phases can be
  slower still, and wrap round to its first milliseconds at about 1e-3 of their peak. The spread
  is the farthest receiver's distance, or `reach` where that is more: the shots of one line pass
  the same `reach`, so that their records are padded alike, have the same frequencies and share
  the modes' curves (computed once for the line, not once a shot).
- A path's slowness is the integral of 1/c along it over its length, 1/c the ground's at each
  point of the line's lattice (the multiples of `path_step`) and linear between them
  (paths.path_slowness), and its group slowness that of 1/U (paths.group_slowness_along): travel
  times add up along the line, so a window's receivers are all delayed alike by a change the
  shot's paths cross before them, and the window images the truth under it. A shot reads its
  paths from one integral along the line (paths.SlownessAlong), over its receivers and the
  ground's change, beyond which the ground does not change: on a line whose ground changes at
  every point (a varying one), it takes each mode's curve of the ground at each lattice point
  there, wherever the shot stands, and the shots of a line share them.
- A band wavelet's sharp onset needs frequencies past GRID's top, which the modes lack: the
  surface waves turned back start a little before their arrival (the attenuated group velocity
  at GRID's top). On a half-space at Q 30, 1 to 2 ms before it: 3.2 % of the peak on a trace 4 m
  from the shot (6e-4 of the energy) and 1.1 % at 50 m for a wavelet whose top edge ends inside
  GRID (its highest frequency; a max frequency up to 66.6 Hz); 4.7 % and 1.5 % for 80 Hz; 16 %
  and 3.7 % (1.5e-2 of the energy at 4 m) for 120 Hz. On a layered ground the modes' dispersion
  spreads their start too: a band's low frequencies, fast but long and weakly excited, reach a
  trace before the time its fastest group velocity gives (on a soil 6 m thick over bedrock, from
  3 to 49 m: 1.3 to 4.3 % of the peak and 1e-4 to 6e-4 of the energy with Q off, 2.1 to 4.9 % and
  4e-4 to 1.2e-3 at Q 30). Where a mode's excitation changes fast with frequency, as where its
  curve swings by a strong contrast (mode 0's grows 70 times from 11.5 to 13.7 Hz on 5 m of Vs
  150 over Vs 450), the mode spreads on both sides of its arrival, the longer the sharper the
  step (modes: an excitation is a zero-phase filter). What falls before the shot is cut, as a
  record starting at the shot cuts it, so a late shot is the same record, later: on a soil whose
  mode 0 steps a thousandfold from 15 to 25 Hz, 12 % of the 20 Hz on a trace 60 m off at Q 10.
- A body wave or the air wave at a receiver is the wavelet times its strength, times the mode 0
  part's peak over the gather (over all of it, however long the record), times r_near / r (r
  floored at half a spacing, r_near the nearest receiver's): its strength is its amplitude on the
  nearest trace relative to mode 0's peak, on any geometry, falling as 1/r beyond. Head waves
  fall so too where they exist, rather than as r^-1/2·L^-3/2 (L past the critical point), which
  is singular at the critical distance. A shot exciting no mode 0 takes the mode 0 that the
  wavelet alone would give (at strength 1 at every frequency: the physics alone).
- The body waves' times are kinematic, from the ground under the shot (the true offsets, not
  floored): the direct P, each interface's P and S head waves on their intercept-time lines
  beyond their critical distances, each interface's P reflection on the hyperbola of the layers
  above it (t0 and v_rms), and the air wave.
- A record holds the ground's displacement, or its velocity or acceleration (its quantity): the
  whole record, surface and body waves, made in displacement on the padded record, then
  differentiated there once or twice (its spectrum times (i2πf)^n) and cut, so that the waves
  after its end do not wrap round to its start. The strengths are the displacement's."""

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
    change_span,
    excitations_along,
    group_slowness_along,
    slowness_along,
)
from sigpipe.objects.forward.modeling import ORDER, MotionQuantity, ShotContent, ShotTruth
from sigpipe.objects.forward.wavelet import Wavelet, gaussian_band, wavelet_at
from sigpipe.objects.grounds.ground import Ground
from sigpipe.objects.grounds.velocity_model import VelocityModel

# The air wave's velocity (m/s), and the frequency (Hz) it is high-passed above.
AIR_VELOCITY = 343.0
AIR_HIGH_PASS_FREQUENCY = 30.0
# The share of a trace's surface-wave energy before its window, and after it.
_ENERGY_OUTSIDE = 0.005
# The slowest waves a record is synthesised long enough for, as a share of the slowest Vs along
# the line: the modes' group velocities fall to a fifth of it and below, at their Airy phases.
_SLOWEST_SHARE = 0.1


def modal_shot(
    ground: Ground,
    source_position: float,
    receiver_positions: np.ndarray,
    sampling_frequency: float,
    duration: float,
    wavelet: Wavelet,
    content: ShotContent,
    shot_time: float,
    *,
    quantity: MotionQuantity,
    reach: float | None = None,
    path_step: float = 1.0,
) -> tuple[np.ndarray, ShotTruth]:
    """The traces (receivers, samples; float64) of a shot at `source_position` (m along `ground`)
    into receivers at `receiver_positions` (m), sampled at `sampling_frequency` (Hz) for
    `duration` (s), and their truth. The shot is at `shot_time` (s) within the record (a trigger
    error when > 0): every arrival in the truth is a time within the record. `reach` (m) is the
    distance the record is padded for where it is more than the farthest receiver's (None: that
    one): the same for the shots of a line, it gives them the same frequencies. `path_step` (m) is
    the step at which a path's grounds are taken (see the module), and `quantity` what the record
    holds (the ground's displacement, velocity or acceleration). The physics is the module's."""
    receiver_positions = np.asarray(receiver_positions)
    spacing = _check(
        receiver_positions,
        source_position,
        sampling_frequency,
        duration,
        wavelet,
        content,
        shot_time,
        reach,
        path_step,
    )
    sample_count = round(duration * sampling_frequency)
    offsets = np.abs(receiver_positions - source_position)
    distances = np.maximum(offsets, spacing / 2)

    # The record synthesised: long enough for the slowest waves to cross the spread, and the
    # wavelet's tail after them.
    spread = float(distances.max()) if reach is None else max(float(distances.max()), reach)
    padded_duration = (
        duration + spread / (_SLOWEST_SHARE * ground.slowest_shear_velocity) + wavelet.duration
    )
    padded_sample_count = math.ceil(padded_duration * sampling_frequency)  # fast at any length
    frequencies = np.fft.rfftfreq(padded_sample_count, 1 / sampling_frequency)
    low = max(float(GRID[0]), wavelet.lowest_frequency)
    computed = np.flatnonzero(
        (frequencies >= low) & (frequencies <= GRID[-1]) & (frequencies < sampling_frequency / 2)
    )
    computed_frequencies = frequencies[computed]
    # The wavelet from its time zero, what leads it wrapped round to the record's end.
    times = np.arange(padded_sample_count) / sampling_frequency
    padded_end = padded_sample_count / sampling_frequency
    times[times >= padded_end - wavelet.lead_time] -= padded_end
    # The force: the wavelet's causal half-integral from its time zero, at the shot's time.
    force = (
        np.fft.rfft(wavelet_at(wavelet, times))[computed]
        * half_integral_factors(computed_frequencies)
        * np.exp(-2j * np.pi * computed_frequencies * shot_time)
    )

    def mode_part(mode: int, strengths: np.ndarray) -> np.ndarray:
        return _mode(
            ground,
            source_position,
            receiver_positions,
            distances,
            computed_frequencies,
            computed,
            force * strengths,
            mode,
            content.quality_factor,
            path_step,
        )

    surface = np.zeros((receiver_positions.size, padded_sample_count))
    mode_0_peak = 0.0
    for mode in sorted({excited.mode for excited in content.mode_excitations}):
        strengths = sum(
            (
                excited.strength
                * gaussian_band(computed_frequencies, excited.min_frequency, excited.max_frequency)
                for excited in content.mode_excitations
                if excited.mode == mode
            ),
            start=np.zeros(computed_frequencies.size),
        )
        if not strengths.any():
            continue
        part = np.fft.irfft(mode_part(mode, strengths), padded_sample_count, axis=1)
        surface += part
        if mode == 0:
            mode_0_peak = float(np.abs(part).max())  # over all of it, however long the record

    arrivals = {  # the arrivals the record holds: those of a strength above 0
        name: shot_time + onset
        for name, onset in body_arrivals(ground.column(source_position), offsets).items()
        if _strength(name, content) > 0
    }
    body = np.zeros((receiver_positions.size, padded_sample_count))
    if arrivals:
        if mode_0_peak == 0:  # no mode 0 excited: the mode 0 that the wavelet alone would give
            alone = mode_part(0, np.ones(computed_frequencies.size))
            mode_0_peak = float(np.abs(np.fft.irfft(alone, padded_sample_count, axis=1)).max())
        body = _body(
            arrivals,
            distances,
            mode_0_peak,
            wavelet,
            content,
            padded_sample_count,
            sampling_frequency,
        )
    surface, body = (
        derivative(part, ORDER[quantity], sampling_frequency)[:, :sample_count]
        for part in (surface, body)
    )
    # Nothing before the wavelet's onset at the shot (its time zero, its lead time on).
    surface[:, : max(0, math.ceil((shot_time - wavelet.lead_time) * sampling_frequency))] = 0.0
    truth = ShotTruth(
        surface_window=_surface_window(surface, sampling_frequency),
        arrivals=arrivals,
        surface=surface,
        body=body,
    )
    return surface + body, truth


def _check(
    receiver_positions: np.ndarray,
    source_position: float,
    sampling_frequency: float,
    duration: float,
    wavelet: Wavelet,
    content: ShotContent,
    shot_time: float,
    reach: float | None,
    path_step: float,
) -> float:
    """Raise ValueError on a shot that `modal_shot` cannot make; return the receivers' spacing
    (m), the median gap between neighbours."""
    if (
        receiver_positions.ndim != 1
        or receiver_positions.size < 2
        or not np.isfinite(receiver_positions).all()
    ):
        raise ValueError(f"A shot needs at least 2 receivers, got positions {receiver_positions}")
    spacing = float(np.median(np.diff(np.sort(receiver_positions))))
    if not spacing > 0:
        raise ValueError(f"The receivers must stand apart, got positions {receiver_positions}")
    if not math.isfinite(source_position):
        raise ValueError(f"source_position must be finite, got {source_position}")
    if not sampling_frequency > 0:
        raise ValueError(f"sampling_frequency must be > 0, got {sampling_frequency}")
    if not duration * sampling_frequency >= 1:
        raise ValueError(f"duration must hold a sample at least, got {duration}")
    if not 0 <= shot_time < duration:
        raise ValueError(f"shot_time must be within the record, got {shot_time}")
    if reach is not None and not (math.isfinite(reach) and reach >= 0):
        raise ValueError(f"reach must be finite and >= 0, got {reach}")
    if not (math.isfinite(path_step) and path_step > 0):
        raise ValueError(f"path_step must be finite and > 0, got {path_step}")
    check_band(wavelet)
    highest = wavelet.highest_frequency
    if sampling_frequency / 2 < highest:
        raise ValueError(
            f"The record's Nyquist frequency ({sampling_frequency / 2:g} Hz) must be above the "
            f"wavelet's band and its top edge ({highest:g} Hz)"
        )
    if content.air_wave > 0 and wavelet.max_frequency <= AIR_HIGH_PASS_FREQUENCY:
        raise ValueError(
            f"An air wave needs a wavelet reaching above {AIR_HIGH_PASS_FREQUENCY:g} Hz, got a "
            f"max frequency of {wavelet.max_frequency} Hz"
        )
    return spacing


def check_band(wavelet: Wavelet) -> None:
    """ValueError unless `wavelet`'s band (its min to max frequency) lies within the modes' GRID,
    where the modal generator knows them."""
    if not float(GRID[0]) <= wavelet.min_frequency < wavelet.max_frequency <= float(GRID[-1]):
        raise ValueError(
            f"A wavelet's band ({wavelet.min_frequency:.3g} to {wavelet.max_frequency:.3g} Hz) "
            f"must lie within the modes' grid ({GRID[0]:g} to {GRID[-1]:g} Hz)"
        )


def _mode(
    ground: Ground,
    source_position: float,
    receiver_positions: np.ndarray,
    distances: np.ndarray,
    frequencies: np.ndarray,
    computed: np.ndarray,
    spectrum: np.ndarray,
    mode: int,
    quality_factor: float,
    path_step: float,
) -> np.ndarray:
    """The spectra of one mode at the record's frequencies (receivers, frequencies; 0 where not
    `computed`): at each receiver, the force's `spectrum` (at `frequencies`, the `computed` ones)
    times the mode's excitations between the shot's column and the receiver's and its Green's
    function at `distances` (m), its wavenumber that of `quality_factor` along its path's slowness
    and group slowness, all at the shifted frequencies (on the lattice of `path_step`), and its
    fades where it begins and ends. ValueError where mode 0 is missing along a path at a frequency
    of the record: it is guaranteed on GRID only, and a gap would leave a hole in the record and its
    truth."""
    span = change_span(ground, receiver_positions)
    shifted = shifted_frequencies(frequencies, quality_factor)
    sources = np.full(receiver_positions.size, source_position)
    slowness = slowness_along(ground, span, mode, shifted, path_step).mean(
        sources, receiver_positions
    )
    exists = np.isfinite(slowness)
    if mode == 0 and not exists.all():
        missing = frequencies[~exists.all(axis=0)]
        raise ValueError(
            f"The fundamental mode is missing along the shot's paths at {missing[0]:g} Hz (and "
            f"{missing.size - 1} other frequencies of the record): it is drawn to exist on "
            "paths.GRID only"
        )
    group = group_slowness_along(ground, span, mode, shifted, path_step).mean(
        sources, receiver_positions
    )
    excited = attenuated_excitations(
        excitations_along(ground, span, mode, shifted, path_step).between(
            sources, receiver_positions
        ),
        frequencies,
        quality_factor,
    )
    rows, columns = np.nonzero(exists)
    wave = green(
        wavenumbers(slowness[exists], group[exists], frequencies[columns], quality_factor),
        distances[rows],
    )
    full = np.zeros((receiver_positions.size, int(computed[-1]) + 1), dtype=np.complex128)
    weights = mode_weights(slowness, frequencies)[exists]
    full[rows, computed[columns]] = spectrum[columns] * weights * excited[exists] * wave
    return full


def body_arrivals(column: VelocityModel, offsets: np.ndarray) -> dict[str, np.ndarray]:
    """The arrival times (s after the shot) at `offsets` (m) of the body waves of `column` and of
    the air wave, named as ShotTruth's arrivals."""
    thicknesses = np.array(column.thicknesses[:-1])  # the layers above the half-space
    compressional_velocities = np.array(column.compressional_velocities)
    shear_velocities = np.array(column.shear_velocities)
    arrivals = {"direct_p": offsets / compressional_velocities[0]}
    for k in range(1, column.layer_count):  # the interface under layer k - 1
        above = thicknesses[:k]
        arrivals[f"head_p_{k}"] = _head_wave(
            above, compressional_velocities[:k], float(compressional_velocities[k]), offsets
        )
        arrivals[f"head_s_{k}"] = _head_wave(
            above, shear_velocities[:k], float(shear_velocities[k]), offsets
        )
        # The two-way vertical time, and the layers' rms velocity.
        two_way_time = 2 * float((above / compressional_velocities[:k]).sum())
        rms_velocity = math.sqrt(
            2 * float((above * compressional_velocities[:k]).sum()) / two_way_time
        )
        arrivals[f"reflection_{k}"] = np.sqrt(two_way_time**2 + (offsets / rms_velocity) ** 2)
    arrivals["air"] = offsets / AIR_VELOCITY
    return arrivals


def _head_wave(
    thicknesses: np.ndarray, velocities: np.ndarray, refractor: float, offsets: np.ndarray
) -> np.ndarray:
    """The onsets (s) at `offsets` (m) of the head wave along a refractor of velocity `refractor`
    (m/s) under layers of `thicknesses` (m) and `velocities`: x / refractor plus the intercept
    time, from the critical distance on (NaN before it); NaN everywhere when a layer above is as
    fast as the refractor, which then makes none."""
    if not (velocities < refractor).all():
        return np.full(offsets.shape, np.nan)
    sine = velocities / refractor  # of each layer's critical angle
    cosine = np.sqrt(1 - sine**2)
    intercept = 2 * float((thicknesses * cosine / velocities).sum())
    critical = 2 * float((thicknesses * sine / cosine).sum())
    return np.where(offsets >= critical, offsets / refractor + intercept, np.nan)


def _body(
    arrivals: dict[str, np.ndarray],
    distances: np.ndarray,
    mode_0_peak: float,
    wavelet: Wavelet,
    content: ShotContent,
    sample_count: int,
    sampling_frequency: float,
) -> np.ndarray:
    """The body waves and the air wave (receivers, `sample_count` samples): the wavelet's time
    zero at each arrival's times (s), times its strength, the mode 0 part's peak and r_near / r.
    The air wave's wavelet is the wavelet above AIR_HIGH_PASS_FREQUENCY."""
    body = np.zeros((distances.size, sample_count))
    times = np.arange(sample_count) / sampling_frequency
    fall_off = mode_0_peak * float(distances.min()) / distances
    for name, onset in arrivals.items():
        strength = _strength(name, content)
        present = np.isfinite(onset)
        if strength == 0 or not present.any():
            continue
        high_pass_frequency = AIR_HIGH_PASS_FREQUENCY if name == "air" else 0.0
        shape = wavelet_at(wavelet, times[None, :] - onset[present, None], high_pass_frequency)
        body[present] += (strength * fall_off[present])[:, None] * shape
    return body


def _strength(name: str, content: ShotContent) -> float:
    """The strength in `content` of the arrival `name` (as ShotTruth's arrivals are named)."""
    if name == "direct_p":
        return content.direct_p_wave
    if name == "air":
        return content.air_wave
    return content.head_waves if name.startswith("head_") else content.reflections


def derivative(traces: np.ndarray, order: int, sampling_frequency: float) -> np.ndarray:
    """`traces` (receivers, samples at `sampling_frequency`) differentiated `order` times in time,
    as a periodic record: their spectrum times (i2πf)^order; the traces themselves where order is
    0."""
    if order == 0:
        return traces
    sample_count = traces.shape[1]
    frequencies = np.fft.rfftfreq(sample_count, 1 / sampling_frequency)
    spectrum = np.fft.rfft(traces, axis=1) * (2j * np.pi * frequencies) ** order
    return np.fft.irfft(spectrum, sample_count, axis=1)


def surface_level(traces: np.ndarray, window: np.ndarray, sampling_frequency: float) -> float:
    """A shot's level, what its noise is relative to: the median trace's RMS of `traces`
    (receivers, samples) within their surface-wave `window` (ShotTruth.surface_window: s, NaN on a
    trace without surface waves). ValueError where no trace has a window."""
    rows = np.flatnonzero(np.isfinite(window[:, 0]))
    if rows.size == 0:
        raise ValueError(
            "A shot holds no surface waves (its content excites no mode within its wavelet's "
            "band), so its noise has no level to be set by"
        )
    first = np.rint(window[rows, 0] * sampling_frequency).astype(np.int64)
    last = np.rint(window[rows, 1] * sampling_frequency).astype(np.int64)
    rms = [
        math.sqrt(float(np.mean(traces[trace, start : end + 1] ** 2)))
        for trace, start, end in zip(rows.tolist(), first.tolist(), last.tolist(), strict=True)
    ]
    return float(np.median(rms))


def _surface_window(surface: np.ndarray, sampling_frequency: float) -> np.ndarray:
    """Each trace's surface-wave window (receivers, 2; s): the first samples by which it holds
    _ENERGY_OUTSIDE and 1 - _ENERGY_OUTSIDE of its energy; NaN on a trace that holds none."""
    energy = np.cumsum(surface**2, axis=1)
    total = energy[:, -1:]
    start = np.argmax(energy >= _ENERGY_OUTSIDE * total, axis=1)
    end = np.argmax(energy >= (1 - _ENERGY_OUTSIDE) * total, axis=1)
    window = np.column_stack((start, end)) / sampling_frequency
    window[total[:, 0] == 0] = np.nan
    return window
