"""The modal shot: a shot gather over a ground along a line, and its truth. The surface waves are
summed mode by mode in the Hankel form, so the near field is in them; the body waves and the air
wave are the wavelet placed at their arrival times, from the layers under the shot. The modes'
wavenumbers, Green's function and fades are public (wavenumbers, green, mode_weights): the
passive records' modes are the same.

The physics' choices:
- Each arrival lies at the wavelet's time zero (objects.wavelet): a band's onset, nothing of a
  body wave or of the air wave coming before it; a zero-phase wavelet's peak, what leads it
  before.
- A mode at distance r is its 2-D Green's function, -i·H0⁽²⁾(kr), times √(iπk/2), the causal
  half-derivative that makes its far field e^(-ikr)/√r: the wavelet times the mode's excitation,
  spread as 1/√r and damped. The Hankel function alone, or a real √k, would put a time-reversed
  tail before each arrival.
- Its wavenumber is that of one constant Q in every layer, which gives every velocity of the
  ground Kjartansson's factor (f / Q_REFERENCE_FREQUENCY)^gamma, gamma = arctan(1/Q) / π: the
  mode at f is the elastic one at the shifted frequency f_s = f·(f / Q_REFERENCE_FREQUENCY)^-gamma
  (shifted_frequencies), k = 2π·f_s·S - i·2π·f_s·tan(π·gamma / 2)·S_U, S and S_U the path's
  elastic phase and group slowness at f_s (to first order in 1/Q, the records' and the truth's
  alike). It damps by the group velocity, about exp(-ω·r/(2Q·U)), and its dispersion goes with
  its damping, so it is causal, where a damping without its phase would smear each arrival
  before its time (22 % of the peak on a half-space's 49 m trace at Q 30). Where U is not defined
  (a mode's first frequency), 1/c stands for 1/U. The price is the dispersion: a mode travels at
  its elastic phase velocity at Q_REFERENCE_FREQUENCY, faster above it and slower below, by about
  gamma·(c/U)·ln(f / Q_REFERENCE_FREQUENCY) (2.5 % faster at 100 Hz for Q 30 on a half-space, c/U
  times that where the mode is dispersive), so the truth of its velocity is
  attenuated_phase_velocities.
- A mode fades in from the frequency below which it is missing, and out to the one above which
  it is, as the wavelet's edges fade (over a fifth of that frequency): a higher mode leaks into
  the half-space at its cut-off, and one stopping short would ring through the record.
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
  surface waves start a little before their arrival (the attenuated group velocity at GRID's
  top). On a half-space at Q 30, 1 to 2 ms before it: 3.3 % of the peak on a trace 4 m from the
  shot (3e-4 of the energy) and 0.5 % at 50 m for a wavelet whose top edge ends inside GRID (its
  highest frequency; a max frequency up to 66.6 Hz); 4.8 % and 0.8 % for 80 Hz;
  16 % and 5 % (1.5e-2 of the energy at 4 m) for 120 Hz. On a layered ground the modes'
  dispersion spreads their start too: a band's low frequencies, fast but long, reach a trace
  before the time its fastest group velocity gives (on a soil 6 m thick over bedrock, from 3 to
  49 m: 7 to 14 % of the peak and 0.2 to 1.1 % of the energy with Q off, 8 to 30 % and 0.4 to
  2.3 % at Q 30, as the damping by the group velocity lowers the peak more than them). What falls
  before the shot is cut, as a record starting at the shot cuts it, so a late shot is the same
  record, later.
- A body wave or the air wave at a receiver is the wavelet times its strength, times the mode 0
  part's peak over the gather (over all of it, however long the record), times r_near / r (r
  floored at half a spacing, r_near the nearest receiver's): its strength is its amplitude on the
  nearest trace relative to mode 0's peak, on any geometry, falling as 1/r beyond. Head waves
  fall so too where they exist, rather than as r^-1/2·L^-3/2 (L past the critical point), which
  is singular at the critical distance. A shot exciting no mode 0 takes the mode 0 that the
  wavelet alone would give (excited at 1 at every frequency).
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
from scipy.special import hankel2

from sigpipe.algorithms.forward.paths import (
    GRID,
    change_span,
    group_slowness_along,
    phase_velocities,
    slowness_along,
)
from sigpipe.objects.ground import Ground
from sigpipe.objects.modeling import ORDER, Quantity, ShotContent, ShotTruth
from sigpipe.objects.velocity_model import VelocityModel
from sigpipe.objects.wavelet import EDGE_WIDTH, Wavelet, gaussian_band, wavelet_at

# The air wave's velocity (m/s), and the frequency (Hz) it is high-passed above.
AIR_VELOCITY = 343.0
AIR_HIGH_PASS_FREQUENCY = 30.0
# The frequency (Hz) at which a mode travels at its elastic phase velocity under constant Q:
# faster above it, slower below (see attenuated_phase_velocities).
Q_REFERENCE_FREQUENCY = 10.0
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
    quantity: Quantity,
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
    spectrum = np.fft.rfft(wavelet_at(wavelet, times))[computed]
    spectrum = spectrum * np.exp(-2j * np.pi * computed_frequencies * shot_time)

    def mode_part(mode: int, excitation: np.ndarray) -> np.ndarray:
        return _mode(
            ground,
            source_position,
            receiver_positions,
            distances,
            computed_frequencies,
            computed,
            spectrum * excitation,
            mode,
            content.quality_factor,
            path_step,
        )

    surface = np.zeros((receiver_positions.size, padded_sample_count))
    mode_0_peak = 0.0
    for mode in sorted({excited.mode for excited in content.mode_excitations}):
        excitation = sum(
            (
                excited.strength
                * gaussian_band(computed_frequencies, excited.min_frequency, excited.max_frequency)
                for excited in content.mode_excitations
                if excited.mode == mode
            ),
            start=np.zeros(computed_frequencies.size),
        )
        if not excitation.any():
            continue
        part = np.fft.irfft(mode_part(mode, excitation), padded_sample_count, axis=1)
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


def shifted_frequencies(frequencies: np.ndarray, quality_factor: float) -> np.ndarray:
    """The frequencies (Hz) at which a mode of `quality_factor` takes its elastic curves, for
    `frequencies` (Hz, positive): f·(f / Q_REFERENCE_FREQUENCY)^-gamma, gamma = arctan(1/Q) / π.
    One Q in every layer gives every velocity of the ground the factor
    (f / Q_REFERENCE_FREQUENCY)^gamma, and a ground whose velocities are all s times another's has
    at f the modes the other has at f / s, s times as fast: the mode at f is the elastic one at
    the shifted frequency. Increasing where `frequencies` is."""
    checked = _positive(frequencies, quality_factor)
    return checked * (checked / Q_REFERENCE_FREQUENCY) ** -_gamma(quality_factor)


def attenuated_velocities(
    elastic: np.ndarray, frequencies: np.ndarray, quality_factor: float
) -> np.ndarray:
    """The phase velocities (m/s) at which a mode travels in a record of `quality_factor` at
    `frequencies` (Hz, positive), from its elastic ones `elastic` at the shifted frequencies
    (shifted_frequencies): elastic times (f / Q_REFERENCE_FREQUENCY)^gamma with gamma = arctan(1/Q)
    / π, the factor one constant Q gives every velocity (Kjartansson's). A ground's are
    attenuated_phase_velocities; a path's (a line's truth of mode 0) come from its elastic
    slowness at the shifted frequencies. NaN stays NaN."""
    checked = _positive(frequencies, quality_factor)
    return np.asarray(elastic) * (checked / Q_REFERENCE_FREQUENCY) ** _gamma(quality_factor)


def attenuated_phase_velocities(
    column: VelocityModel, mode: int, frequencies: np.ndarray, quality_factor: float
) -> np.ndarray:
    """The phase velocities (m/s) at which mode `mode` of `column` travels in a record of
    `quality_factor`, at `frequencies` (Hz, positive and increasing): attenuated_velocities of its
    elastic ones at the shifted frequencies, the truth of the record's mode. NaN where the mode is
    missing."""
    elastic = phase_velocities(column, mode, shifted_frequencies(frequencies, quality_factor))
    return attenuated_velocities(elastic, frequencies, quality_factor)


def wavenumbers(
    slowness: np.ndarray,
    group_slowness: np.ndarray,
    frequencies: np.ndarray,
    quality_factor: float,
) -> np.ndarray:
    """A mode's wavenumbers (rad/m, complex) of `quality_factor` at `frequencies` (Hz, positive)
    along paths of elastic slowness `slowness` and group slowness `group_slowness` (s/m), both the
    paths' at the shifted frequencies, broadcast together: k = 2π·f_s·S - i·2π·f_s·tan(π·gamma /
    2)·S_U, gamma = arctan(1/Q) / π: one constant Q's wavenumber to first order in 1/Q. Its real
    part is ω over the attenuated phase velocity; its imaginary part damps the wave by the group
    velocity, about exp(-ω·r/(2Q·U)), and goes with the real part's dispersion (it is causal).
    Where S_U = S (a half-space), it is Kjartansson's ω·S·(f / Q_REFERENCE_FREQUENCY)^-gamma·(1 -
    i·tan(π·gamma / 2)). NaN where either slowness is."""
    angular_frequencies = 2 * np.pi * shifted_frequencies(frequencies, quality_factor)
    loss = math.tan(math.pi * _gamma(quality_factor) / 2)  # damping per radian, of 1/U
    return angular_frequencies * (np.asarray(slowness) - 1j * loss * np.asarray(group_slowness))


def green(
    wavenumbers: np.ndarray, distances: np.ndarray | float, *, far_field: bool = False
) -> np.ndarray:
    """A mode's causal 2-D Green's function at `distances` (m, > 0) for its `wavenumbers` (rad/m,
    complex: `wavenumbers`), broadcast together: -i·H0⁽²⁾(kr) times √(iπk/2), the causal
    half-derivative that makes its far field exp(-ikr)/√r (spread as 1/√r, damped, nothing before
    its time). With `far_field`, that far field, which it tends to a wavelength or more away."""
    if far_field:
        return np.exp(-1j * wavenumbers * distances) / np.sqrt(distances)
    return (
        np.exp(-0.25j * np.pi)
        * np.sqrt(np.pi * wavenumbers / 2)
        * hankel2(0, wavenumbers * distances)
    )


def mode_weights(slowness: np.ndarray, frequencies: np.ndarray) -> np.ndarray:
    """A mode's weights along paths of slowness `slowness` (s/m, NaN where the mode is missing),
    its last axis `frequencies` (Hz, increasing): 1 where it exists, fading in from each frequency
    below which it is missing and out to each above which it is over a fifth of that frequency (a
    higher mode leaks into the half-space at its cut-off), 0 where it is missing."""
    exists = np.isfinite(slowness)
    frequencies = np.asarray(frequencies)
    rows = exists.reshape(-1, frequencies.size)
    if rows.shape[0] == 0 or (rows == rows[0]).all():  # every path alike: one fade
        fades = _fades(rows[0], frequencies) if rows.shape[0] else np.zeros(frequencies.size)
        return np.broadcast_to(fades, exists.shape).copy()
    # Each pattern of where the mode exists faded once, the patterns told apart by their bits.
    packed = np.ascontiguousarray(np.packbits(rows, axis=1))
    keys = packed.view(np.dtype((np.void, packed.shape[1]))).ravel()
    _, first, which = np.unique(keys, return_index=True, return_inverse=True)
    weights = np.array([_fades(rows[i], frequencies) for i in first.tolist()])
    return weights[which.ravel()].reshape(exists.shape)


def _gamma(quality_factor: float) -> float:
    """Kjartansson's gamma of `quality_factor`: the phase velocity goes as the frequency to the
    power gamma."""
    return math.atan(1 / quality_factor) / math.pi


def _positive(frequencies: np.ndarray, quality_factor: float) -> np.ndarray:
    """`frequencies` (Hz) as an array; ValueError unless they are positive and the quality factor
    above 0."""
    if not quality_factor > 0:
        raise ValueError(f"quality_factor must be > 0, got {quality_factor}")
    checked = np.asarray(frequencies)
    if not (checked > 0).all():
        raise ValueError(f"The frequencies must be positive, got {frequencies}")
    return checked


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
    `computed`): at each receiver, `spectrum` (at `frequencies`, the `computed` ones) times the
    mode's causal 2-D Green's function at `distances` (m), its wavenumber that of `quality_factor`
    along its path's slowness and group slowness at the shifted frequencies (on the lattice of
    `path_step`), and its fades where it begins and ends. ValueError where mode 0 is missing along
    a path at a frequency of the record: it is guaranteed on GRID only, and a gap would leave a
    hole in the record and its truth."""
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
    rows, columns = np.nonzero(exists)
    wave = green(
        wavenumbers(slowness[exists], group[exists], frequencies[columns], quality_factor),
        distances[rows],
    )
    full = np.zeros((receiver_positions.size, int(computed[-1]) + 1), dtype=np.complex128)
    weights = mode_weights(slowness, frequencies)[exists]
    full[rows, computed[columns]] = spectrum[columns] * weights * wave
    return full


def _fades(exists: np.ndarray, frequencies: np.ndarray) -> np.ndarray:
    """1 where a mode exists at `frequencies` (Hz, increasing) and 0 where not, fading in from
    each frequency below which it is missing and out to each above which it is, over a fifth of
    that frequency (the half-Gaussian of the wavelet's edges)."""
    weight = np.zeros(frequencies.size)
    bounds = np.flatnonzero(np.diff(np.concatenate(([0], exists.astype(np.int64), [0]))))
    for start, stop in zip(bounds[::2].tolist(), bounds[1::2].tolist(), strict=True):
        run = np.ones(stop - start)
        if start > 0:
            below = frequencies[start - 1]
            run *= 1 - np.exp(
                -0.5 * ((frequencies[start:stop] - below) / (EDGE_WIDTH * below)) ** 2
            )
        if stop < frequencies.size:
            above = frequencies[stop]
            run *= 1 - np.exp(
                -0.5 * ((above - frequencies[start:stop]) / (EDGE_WIDTH * above)) ** 2
            )
        weight[start:stop] = run
    return weight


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
