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
  faded to the grid's top (paths.GRID_FREQUENCIES_HZ, within which the wavelet's band must lie), and
  mode 0 must exist at each of them along every path: it is drawn to exist on GRID_FREQUENCIES_HZ,
  and a shot whose paths lack it at a frequency between is refused. The record is synthesised long
  enough for waves a tenth as slow as the slowest Vs to cross the spread, then cut to its duration,
  so that mode 0 arriving after it does not wrap round to its start; the higher modes' Airy phases
  can be slower still, and wrap round to its first milliseconds at about 1e-3 of their peak. The
  spread is the farthest receiver's distance, or `reach` where that is more: the shots of one line
  pass the same `reach`, so that their records are padded alike, have the same frequencies and share
  the modes' curves (computed once for the line, not once a shot).
- A path's slowness is the integral of 1/c along it over its length, 1/c the ground's at each
  point of the line's lattice (the multiples of `path_step_m`) and linear between them
  (paths.path_slowness), and its group slowness that of 1/U (paths.group_slowness_along): travel
  times add up along the line, so a window's receivers are all delayed alike by a change the
  shot's paths cross before them, and the window images the truth under it. A shot reads its
  paths from one integral along the line (paths.SlownessAlong), over its receivers and the
  ground's change, beyond which the ground does not change: on a line whose ground changes at
  every point (a varying one), it takes each mode's curve of the ground at each lattice point
  there, wherever the shot stands, and the shots of a line share them.
- A band wavelet's sharp onset needs frequencies past the grid's top, which the modes lack: the
  surface waves turned back start a little before their arrival (the attenuated group velocity
  at the grid's top). On a half-space at Q 30, 1 to 2 ms before it: 3.2 % of the peak on a trace 4 m
  from the shot (6e-4 of the energy) and 1.1 % at 50 m for a wavelet whose top edge ends inside
  GRID_FREQUENCIES_HZ (its highest frequency; a max frequency up to 66.6 Hz); 4.7 % and 1.5 % for 80
  Hz; 16 % and 3.7 % (1.5e-2 of the energy at 4 m) for 120 Hz. On a layered ground the modes'
  dispersion spreads their start too: a band's low frequencies, fast but long and weakly excited,
  reach a trace before the time its fastest group velocity gives (on a soil 6 m thick over bedrock,
  from 3 to 49 m: 1.3 to 4.3 % of the peak and 1e-4 to 6e-4 of the energy with Q off, 2.1 to 4.9 %
  and 4e-4 to 1.2e-3 at Q 30). Where a mode's excitation changes fast with frequency, as where its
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
    GRID_FREQUENCIES_HZ,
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
AIR_VELOCITY_M_PER_S = 343.0
AIR_HIGH_PASS_FREQUENCY_HZ = 30.0
# The share of a trace's surface-wave energy before its window, and after it.
_ENERGY_OUTSIDE = 0.005
# The slowest waves a record is synthesised long enough for, as a share of the slowest Vs along
# the line: the modes' group velocities fall to a fifth of it and below, at their Airy phases.
_SLOWEST_SHARE = 0.1


def modal_shot(
    ground: Ground,
    source_position_m: float,
    receiver_positions_m: np.ndarray,
    sampling_frequency_hz: float,
    duration_s: float,
    wavelet: Wavelet,
    content: ShotContent,
    shot_time_s: float,
    *,
    quantity: MotionQuantity,
    reach_m: float | None = None,
    path_step_m: float = 1.0,
) -> tuple[np.ndarray, ShotTruth]:
    """The traces (receivers, samples; float64) of a shot at `source_position_m` (m along `ground`)
    into receivers at `receiver_positions_m` (m), sampled at `sampling_frequency_hz` (Hz) for
    `duration_s` (s), and their truth. The shot is at `shot_time_s` (s) within the record (a trigger
    error when > 0): every arrival in the truth is a time within the record. `reach_m` (m) is the
    distance the record is padded for where it is more than the farthest receiver's (None: that
    one): the same for the shots of a line, it gives them the same frequencies. `path_step_m` (m) is
    the step at which a path's grounds are taken (see the module), and `quantity` what the record
    holds (the ground's displacement, velocity or acceleration). The physics is the module's."""
    receiver_positions_m = np.asarray(receiver_positions_m)
    spacing_m = _check(
        receiver_positions_m,
        source_position_m,
        sampling_frequency_hz,
        duration_s,
        wavelet,
        content,
        shot_time_s,
        reach_m,
        path_step_m,
    )
    sample_count = round(duration_s * sampling_frequency_hz)
    offsets_m = np.abs(receiver_positions_m - source_position_m)
    distances_m = np.maximum(offsets_m, spacing_m / 2)

    # The record synthesised: long enough for the slowest waves to cross the spread, and the
    # wavelet's tail after them.
    spread_m = (
        float(distances_m.max()) if reach_m is None else max(float(distances_m.max()), reach_m)
    )
    padded_duration_s = (
        duration_s
        + spread_m / (_SLOWEST_SHARE * ground.slowest_shear_velocity_m_per_s)
        + wavelet.duration_s
    )
    padded_sample_count = math.ceil(padded_duration_s * sampling_frequency_hz)  # fast at any length
    frequencies_hz = np.fft.rfftfreq(padded_sample_count, 1 / sampling_frequency_hz)
    low_hz = max(float(GRID_FREQUENCIES_HZ[0]), wavelet.lowest_frequency_hz)
    computed = np.flatnonzero(
        (frequencies_hz >= low_hz)
        & (frequencies_hz <= GRID_FREQUENCIES_HZ[-1])
        & (frequencies_hz < sampling_frequency_hz / 2)
    )
    computed_frequencies_hz = frequencies_hz[computed]
    # The wavelet from its time zero, what leads it wrapped round to the record's end.
    times_s = np.arange(padded_sample_count) / sampling_frequency_hz
    padded_end_s = padded_sample_count / sampling_frequency_hz
    times_s[times_s >= padded_end_s - wavelet.lead_time_s] -= padded_end_s
    # The force: the wavelet's causal half-integral from its time zero, at the shot's time.
    force = (
        np.fft.rfft(wavelet_at(wavelet, times_s))[computed]
        * half_integral_factors(computed_frequencies_hz)
        * np.exp(-2j * np.pi * computed_frequencies_hz * shot_time_s)
    )

    def mode_part(mode: int, strengths: np.ndarray) -> np.ndarray:
        return _mode(
            ground,
            source_position_m,
            receiver_positions_m,
            distances_m,
            computed_frequencies_hz,
            computed,
            force * strengths,
            mode,
            content.quality_factor,
            path_step_m,
        )

    surface = np.zeros((receiver_positions_m.size, padded_sample_count))
    mode_0_peak = 0.0
    for mode in sorted({excited.mode for excited in content.mode_excitations}):
        strengths = sum(
            (
                excited.strength
                * gaussian_band(
                    computed_frequencies_hz, excited.min_frequency_hz, excited.max_frequency_hz
                )
                for excited in content.mode_excitations
                if excited.mode == mode
            ),
            start=np.zeros(computed_frequencies_hz.size),
        )
        if not strengths.any():
            continue
        part = np.fft.irfft(mode_part(mode, strengths), padded_sample_count, axis=1)
        surface += part
        if mode == 0:
            mode_0_peak = float(np.abs(part).max())  # over all of it, however long the record

    arrival_times_s = {  # the arrivals the record holds: those of a strength above 0
        name: shot_time_s + onset
        for name, onset in body_arrivals(ground.column(source_position_m), offsets_m).items()
        if _strength(name, content) > 0
    }
    body = np.zeros((receiver_positions_m.size, padded_sample_count))
    if arrival_times_s:
        if mode_0_peak == 0:  # no mode 0 excited: the mode 0 that the wavelet alone would give
            alone = mode_part(0, np.ones(computed_frequencies_hz.size))
            mode_0_peak = float(np.abs(np.fft.irfft(alone, padded_sample_count, axis=1)).max())
        body = _body(
            arrival_times_s,
            distances_m,
            mode_0_peak,
            wavelet,
            content,
            padded_sample_count,
            sampling_frequency_hz,
        )
    surface, body = (
        derivative(part, ORDER[quantity], sampling_frequency_hz)[:, :sample_count]
        for part in (surface, body)
    )
    # Nothing before the wavelet's onset at the shot (its time zero, its lead time on).
    surface[:, : max(0, math.ceil((shot_time_s - wavelet.lead_time_s) * sampling_frequency_hz))] = (
        0.0
    )
    truth = ShotTruth(
        surface_window_s=_surface_window(surface, sampling_frequency_hz),
        arrival_times_s=arrival_times_s,
        surface=surface,
        body=body,
    )
    return surface + body, truth


def _check(
    receiver_positions_m: np.ndarray,
    source_position_m: float,
    sampling_frequency_hz: float,
    duration_s: float,
    wavelet: Wavelet,
    content: ShotContent,
    shot_time_s: float,
    reach_m: float | None,
    path_step_m: float,
) -> float:
    """Raise ValueError on a shot that `modal_shot` cannot make; return the receivers' spacing
    (m), the median gap between neighbours."""
    if (
        receiver_positions_m.ndim != 1
        or receiver_positions_m.size < 2
        or not np.isfinite(receiver_positions_m).all()
    ):
        raise ValueError(f"A shot needs at least 2 receivers, got positions {receiver_positions_m}")
    spacing_m = float(np.median(np.diff(np.sort(receiver_positions_m))))
    if not spacing_m > 0:
        raise ValueError(f"The receivers must stand apart, got positions {receiver_positions_m}")
    if not math.isfinite(source_position_m):
        raise ValueError(f"source_position_m must be finite, got {source_position_m}")
    if not sampling_frequency_hz > 0:
        raise ValueError(f"sampling_frequency_hz must be > 0, got {sampling_frequency_hz}")
    if not duration_s * sampling_frequency_hz >= 1:
        raise ValueError(f"duration_s must hold a sample at least, got {duration_s}")
    if not 0 <= shot_time_s < duration_s:
        raise ValueError(f"shot_time_s must be within the record, got {shot_time_s}")
    if reach_m is not None and not (math.isfinite(reach_m) and reach_m >= 0):
        raise ValueError(f"reach_m must be finite and >= 0, got {reach_m}")
    if not (math.isfinite(path_step_m) and path_step_m > 0):
        raise ValueError(f"path_step_m must be finite and > 0, got {path_step_m}")
    check_band(wavelet)
    highest_hz = wavelet.highest_frequency_hz
    if sampling_frequency_hz / 2 < highest_hz:
        raise ValueError(
            f"The record's Nyquist frequency ({sampling_frequency_hz / 2:g} Hz) must be above the "
            f"wavelet's band and its top edge ({highest_hz:g} Hz)"
        )
    if content.air_wave > 0 and wavelet.max_frequency_hz <= AIR_HIGH_PASS_FREQUENCY_HZ:
        raise ValueError(
            f"An air wave needs a wavelet reaching above {AIR_HIGH_PASS_FREQUENCY_HZ:g} Hz, got a "
            f"max frequency of {wavelet.max_frequency_hz} Hz"
        )
    return spacing_m


def check_band(wavelet: Wavelet) -> None:
    """ValueError unless `wavelet`'s band (its min to max frequency) lies within the modes'
    GRID_FREQUENCIES_HZ, where the modal generator knows them."""
    if (
        not float(GRID_FREQUENCIES_HZ[0])
        <= wavelet.min_frequency_hz
        < wavelet.max_frequency_hz
        <= float(GRID_FREQUENCIES_HZ[-1])
    ):
        raise ValueError(
            f"A wavelet's band ({wavelet.min_frequency_hz:.3g} to {wavelet.max_frequency_hz:.3g} "
            "Hz) "
            f"must lie within the modes' grid ({GRID_FREQUENCIES_HZ[0]:g} to "
            f"{GRID_FREQUENCIES_HZ[-1]:g} Hz)"
        )


def _mode(
    ground: Ground,
    source_position_m: float,
    receiver_positions_m: np.ndarray,
    distances_m: np.ndarray,
    frequencies_hz: np.ndarray,
    computed: np.ndarray,
    spectrum: np.ndarray,
    mode: int,
    quality_factor: float,
    path_step_m: float,
) -> np.ndarray:
    """The spectra of one mode at the record's frequencies (receivers, frequencies; 0 where not
    `computed`): at each receiver, the force's `spectrum` (at `frequencies_hz`, the `computed` ones)
    times the mode's excitations between the shot's column and the receiver's and its Green's
    function at `distances_m` (m), its wavenumber that of `quality_factor` along its path's slowness
    and group slowness, all at the shifted frequencies (on the lattice of `path_step_m`), and its
    fades where it begins and ends. ValueError where mode 0 is missing along a path at a frequency
    of the record: it is guaranteed on GRID_FREQUENCIES_HZ only, and a gap would leave a hole in the
    record and its truth."""
    span_m = change_span(ground, receiver_positions_m)
    shifted = shifted_frequencies(frequencies_hz, quality_factor)
    sources_m = np.full(receiver_positions_m.size, source_position_m)
    slowness_s_per_m = slowness_along(ground, span_m, mode, shifted, path_step_m).mean(
        sources_m, receiver_positions_m
    )
    exists = np.isfinite(slowness_s_per_m)
    if mode == 0 and not exists.all():
        missing_hz = frequencies_hz[~exists.all(axis=0)]
        raise ValueError(
            f"The fundamental mode is missing along the shot's paths at {missing_hz[0]:g} Hz (and "
            f"{missing_hz.size - 1} other frequencies of the record): it is drawn to exist on "
            "paths.GRID_FREQUENCIES_HZ only"
        )
    group = group_slowness_along(ground, span_m, mode, shifted, path_step_m).mean(
        sources_m, receiver_positions_m
    )
    excited = attenuated_excitations(
        excitations_along(ground, span_m, mode, shifted, path_step_m).between(
            sources_m, receiver_positions_m
        ),
        frequencies_hz,
        quality_factor,
    )
    rows, columns = np.nonzero(exists)
    wave = green(
        wavenumbers(
            slowness_s_per_m[exists], group[exists], frequencies_hz[columns], quality_factor
        ),
        distances_m[rows],
    )
    full = np.zeros((receiver_positions_m.size, int(computed[-1]) + 1), dtype=np.complex128)
    weights = mode_weights(slowness_s_per_m, frequencies_hz)[exists]
    full[rows, computed[columns]] = spectrum[columns] * weights * excited[exists] * wave
    return full


def body_arrivals(column: VelocityModel, offsets_m: np.ndarray) -> dict[str, np.ndarray]:
    """The arrival times (s after the shot) at `offsets_m` (m) of the body waves of `column` and of
    the air wave, named as ShotTruth's arrival_times_s."""
    thicknesses_m = np.array(column.thicknesses_m[:-1])  # the layers above the half-space
    compressional_velocities_m_per_s = np.array(column.compressional_velocities_m_per_s)
    shear_velocities_m_per_s = np.array(column.shear_velocities_m_per_s)
    arrival_times_s = {"direct_p": offsets_m / compressional_velocities_m_per_s[0]}
    for k in range(1, column.layer_count):  # the interface under layer k - 1
        above_m = thicknesses_m[:k]
        arrival_times_s[f"head_p_{k}"] = _head_wave(
            above_m,
            compressional_velocities_m_per_s[:k],
            float(compressional_velocities_m_per_s[k]),
            offsets_m,
        )
        arrival_times_s[f"head_s_{k}"] = _head_wave(
            above_m, shear_velocities_m_per_s[:k], float(shear_velocities_m_per_s[k]), offsets_m
        )
        # The two-way vertical time, and the layers' rms velocity.
        two_way_time_s = 2 * float((above_m / compressional_velocities_m_per_s[:k]).sum())
        rms_velocity_m_per_s = math.sqrt(
            2 * float((above_m * compressional_velocities_m_per_s[:k]).sum()) / two_way_time_s
        )
        arrival_times_s[f"reflection_{k}"] = np.sqrt(
            two_way_time_s**2 + (offsets_m / rms_velocity_m_per_s) ** 2
        )
    arrival_times_s["air"] = offsets_m / AIR_VELOCITY_M_PER_S
    return arrival_times_s


def _head_wave(
    thicknesses_m: np.ndarray,
    velocities_m_per_s: np.ndarray,
    refractor_velocity_m_per_s: float,
    offsets_m: np.ndarray,
) -> np.ndarray:
    """The onsets (s) at `offsets_m` (m) of the head wave along a refractor of velocity
    `refractor_velocity_m_per_s` (m/s) under layers of `thicknesses_m` (m) and `velocities_m_per_s`:
    x / refractor plus the intercept time, from the critical distance on (NaN before it); NaN
    everywhere when a layer above is as fast as the refractor, which then makes none."""
    if not (velocities_m_per_s < refractor_velocity_m_per_s).all():
        return np.full(offsets_m.shape, np.nan)
    sine = velocities_m_per_s / refractor_velocity_m_per_s  # of each layer's critical angle
    cosine = np.sqrt(1 - sine**2)
    intercept_s = 2 * float((thicknesses_m * cosine / velocities_m_per_s).sum())
    critical_m = 2 * float((thicknesses_m * sine / cosine).sum())
    return np.where(
        offsets_m >= critical_m, offsets_m / refractor_velocity_m_per_s + intercept_s, np.nan
    )


def _body(
    arrival_times_s: dict[str, np.ndarray],
    distances_m: np.ndarray,
    mode_0_peak: float,
    wavelet: Wavelet,
    content: ShotContent,
    sample_count: int,
    sampling_frequency_hz: float,
) -> np.ndarray:
    """The body waves and the air wave (receivers, `sample_count` samples): the wavelet's time
    zero at each arrival's times (s), times its strength, the mode 0 part's peak and r_near / r.
    The air wave's wavelet is the wavelet above AIR_HIGH_PASS_FREQUENCY_HZ."""
    body = np.zeros((distances_m.size, sample_count))
    times_s = np.arange(sample_count) / sampling_frequency_hz
    fall_off = mode_0_peak * float(distances_m.min()) / distances_m
    for name, onset in arrival_times_s.items():
        strength = _strength(name, content)
        present = np.isfinite(onset)
        if strength == 0 or not present.any():
            continue
        high_pass_frequency_hz = AIR_HIGH_PASS_FREQUENCY_HZ if name == "air" else 0.0
        shape = wavelet_at(wavelet, times_s[None, :] - onset[present, None], high_pass_frequency_hz)
        body[present] += (strength * fall_off[present])[:, None] * shape
    return body


def _strength(name: str, content: ShotContent) -> float:
    """The strength in `content` of the arrival `name` (as ShotTruth's arrival_times_s are
    named)."""
    if name == "direct_p":
        return content.direct_p_wave
    if name == "air":
        return content.air_wave
    return content.head_waves if name.startswith("head_") else content.reflections


def derivative(traces: np.ndarray, order: int, sampling_frequency_hz: float) -> np.ndarray:
    """`traces` (receivers, samples at `sampling_frequency_hz`) differentiated `order` times in
    time, as a periodic record: their spectrum times (i2πf)^order; the traces themselves where order
    is 0."""
    if order == 0:
        return traces
    sample_count = traces.shape[1]
    frequencies_hz = np.fft.rfftfreq(sample_count, 1 / sampling_frequency_hz)
    spectrum = np.fft.rfft(traces, axis=1) * (2j * np.pi * frequencies_hz) ** order
    return np.fft.irfft(spectrum, sample_count, axis=1)


def surface_level(traces: np.ndarray, window_s: np.ndarray, sampling_frequency_hz: float) -> float:
    """A shot's level, what its noise is relative to: the median trace's RMS of `traces`
    (receivers, samples) within their surface-wave `window_s` (ShotTruth.surface_window_s, NaN on a
    trace without surface waves). ValueError where no trace has a window."""
    rows = np.flatnonzero(np.isfinite(window_s[:, 0]))
    if rows.size == 0:
        raise ValueError(
            "A shot holds no surface waves (its content excites no mode within its wavelet's "
            "band), so its noise has no level to be set by"
        )
    first = np.rint(window_s[rows, 0] * sampling_frequency_hz).astype(np.int64)
    last = np.rint(window_s[rows, 1] * sampling_frequency_hz).astype(np.int64)
    rms = [
        math.sqrt(float(np.mean(traces[trace, start : end + 1] ** 2)))
        for trace, start, end in zip(rows.tolist(), first.tolist(), last.tolist(), strict=True)
    ]
    return float(np.median(rms))


def _surface_window(surface: np.ndarray, sampling_frequency_hz: float) -> np.ndarray:
    """Each trace's surface-wave window (receivers, 2; s): the first samples by which it holds
    _ENERGY_OUTSIDE and 1 - _ENERGY_OUTSIDE of its energy; NaN on a trace that holds none."""
    energy = np.cumsum(surface**2, axis=1)
    total = energy[:, -1:]
    start = np.argmax(energy >= _ENERGY_OUTSIDE * total, axis=1)
    end = np.argmax(energy >= (1 - _ENERGY_OUTSIDE) * total, axis=1)
    window = np.column_stack((start, end)) / sampling_frequency_hz
    window[total[:, 0] == 0] = np.nan
    return window
