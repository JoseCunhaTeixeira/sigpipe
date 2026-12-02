"""The synthetic shots: a shot gather over a line's ground, and its truth. The surface waves are
summed mode by mode in the Hankel form, so the near field is in them; the body waves and the air
wave are the wavelet placed at their arrival times, from the layers under the shot. The modes'
wavenumbers, Green's function and fades are public (wavenumbers, green, mode_weights): the
passive records' modes are the same.

The physics' choices:
- The wavelet is causal (see Wavelet): every arrival in the truth is an onset, and nothing of a
  body wave or of the air wave comes before it.
- A mode at distance r is its 2-D Green's function, -i·H0⁽²⁾(kr), times √(iπk/2), the causal
  half-derivative that makes its far field e^(-ikr)/√r: the wavelet times the mode's excitation,
  spread as 1/√r and damped. The Hankel function alone, or a real √k, would put a time-reversed
  tail before each arrival.
- Its wavenumber is Kjartansson's, of constant Q:
  k = ω·S·(f / Q_REFERENCE_HZ)^-gamma·(1 - i·tan(π·gamma / 2)), gamma = arctan(1/Q) / π,
  S the path's elastic slowness. It damps as exp(-ω·S·r/(2Q)) does, and is causal, where a
  damping without phase would smear each arrival before its time (22 % of the peak on a
  half-space's 49 m trace at Q 30). The price is its dispersion: a mode travels at its elastic
  phase velocity at Q_REFERENCE_HZ, faster above it and slower below (2.5 % faster at 100 Hz for
  Q 30), so the truth of its velocity is attenuated_velocities.
- A mode fades in from the frequency below which it is missing, and out to the one above which
  it is, as the wavelet's edges fade (over a fifth of that frequency): a higher mode leaks into
  the half-space at its cut-off, and one stopping short would ring through the record.
- The modes are computed at the record's frequencies from where the wavelet's bottom edge has
  faded to GRID's top, and M0 must exist at each of them along every path: it is drawn to exist
  on GRID, and a shot whose paths lack it at a frequency between is refused. The record is
  synthesised long enough for waves a tenth as slow as the slowest Vs to cross the spread, then
  cut to its duration, so that M0 arriving after it does not wrap round to its start; the higher
  modes' Airy phases can be slower still, and wrap round to its first milliseconds at about 1e-3
  of their peak. The spread is the farthest receiver's distance, or `reach_m` where that is
  more: the shots of one line pass the same `reach_m`, so that their records are padded alike,
  have the same frequencies and share the modes' curves (computed once for the line, not once a
  shot).
- A path's slowness is the integral of 1/c along it over its length, 1/c the ground's at each
  point of the line's lattice (the multiples of `step_m`) and linear between them
  (modes.path_slowness): travel times add up along the line, so a window's receivers are all
  delayed alike by a change the shot's paths cross before them, and the window images the truth
  under it. A shot reads its paths from one integral along the line (modes.SlownessAlong), over
  its receivers and the ground's change, beyond which the ground does not change: on a line
  whose ground changes at every point (a gradual one), it takes each mode's curve of the ground
  at each lattice point there, wherever the shot stands, and the shots of a line share them.
- The wavelet's sharp onset needs frequencies past GRID's top, which the modes lack: the surface
  waves start a little before their arrival (the attenuated group velocity at GRID's top). On a
  half-space at Q 30, 1 to 2 ms before it: 3.3 % of the peak on a trace 4 m from the shot (3e-4
  of the energy) and 0.5 % at 50 m for a wavelet whose top edge ends inside GRID (top_hz; fmax up
  to 66.6 Hz, the library's); 4.8 % and 0.8 % for fmax 80 Hz; 16 % and 5 % (1.5e-2 of the energy
  at 4 m) for 120 Hz. On a layered ground the modes' dispersion spreads their start too: a band's
  low frequencies, fast but long, reach a trace before the time its fastest group velocity
  gives (8 to 20 % of the peak, 0.4 to 1 % of the energy, on a soil 6 m thick over bedrock, from
  3 to 49 m). What falls before the shot is cut, as a record starting at the shot cuts it, so a
  late shot is the same record, later.
- A body wave or the air wave at a receiver is the wavelet times its strength, times the M0
  part's peak over the gather (over all of it, however long the record), times r_near / r (r
  floored at half a spacing, r_near the nearest receiver's): its strength is its amplitude on
  the nearest trace relative to M0's peak, on any geometry, falling as 1/r beyond. Head waves
  fall so too where they exist, rather than as r^-1/2·L^-3/2 (L past the critical point), which
  is singular at the critical distance. A shot exciting no M0 takes the M0 that the wavelet alone
  would give (excited at 1 at every frequency).
- The body waves' times are kinematic, from the ground under the shot (the true offsets, not
  floored): the direct P, each interface's P and S head waves on their intercept-time lines
  beyond their critical distances, each interface's P reflection on the hyperbola of the layers
  above it (t0 and v_rms), and the air wave."""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import hankel2

from sigpipe.synthetic.grounds import Ground, LineGround
from sigpipe.synthetic.modes import GRID, change_span, slowness_along

# The air wave's velocity (m/s), and the frequency (Hz) it is high-passed above.
AIR_VELOCITY = 343.0
AIR_HIGH_PASS = 30.0
# The frequency (Hz) at which a mode travels at its elastic phase velocity under constant Q:
# faster above it, slower below (see attenuated_velocities).
Q_REFERENCE_HZ = 10.0
# A band's Gaussian edges are a fifth of their edge's frequency wide (their sigma), and four of
# them out (exp(-8)) it holds nothing more.
_EDGE = 0.2
_REACH = 4.0
# The share of a trace's surface-wave energy before its window, and after it.
_OUTSIDE = 0.005
# The slowest waves a record is synthesised long enough for, as a share of the slowest Vs along
# the line: the modes' group velocities fall to a fifth of it and below, at their Airy phases.
_SLOWEST = 0.1
# The wavelet's table, read by linear interpolation: samples per second per hertz of fmax, and a
# length (s) of at least _TABLE_S and _TABLE_PERIODS periods of fmin, over which its high-pass's
# tail fades. Its tail is cut below _TAIL of its peak, where it leaves 3e-4 of its in-band level
# at 0 Hz.
_TABLE_RATE = 128.0
_TABLE_S = 8.0
_TABLE_PERIODS = 40.0
_TAIL = 1e-5


@dataclass(frozen=True, slots=True)
class Wavelet:
    """The source wavelet: its band (Hz) is flat between fmin and fmax, its Gaussian edges a
    fifth of each band edge wide, and it is causal. The pulse of its top edge is delayed to its
    zero before its peak and cut there, then goes through its bottom edge as a minimum-phase
    high-pass: it starts at its arrival, reaches 5 % of its peak within half a millisecond, and
    swings back after its first lobe, as a sharp blow through a geophone does. The whole band's
    pulse cut so would keep half its in-band level at 0 Hz, and the band's minimum-phase wavelet
    would take 4 ms to reach 5 % (at 80 Hz). The cut tilts the band: between fmin and fmax it
    lies within 0.8 and 1.1 of its middle level, falling towards fmax, and its top edge is wider.
    The band lies within GRID, where the modes are known, and its top edge should too (top_hz):
    the surface waves lose what of it lies past GRID's top, and start earlier (see the module)."""

    fmin: float
    fmax: float

    def __post_init__(self) -> None:
        if not float(GRID[0]) <= self.fmin < self.fmax <= float(GRID[-1]):
            raise ValueError(
                f"A wavelet's band must be fmin < fmax within the modes' grid ({GRID[0]:g} to "
                f"{GRID[-1]:g} Hz), got {self.fmin} to {self.fmax} Hz"
            )

    @property
    def top_hz(self) -> float:
        """The frequency (Hz) past which the wavelet holds nothing: its top edge four sigmas past
        fmax (exp(-8))."""
        return (1 + _REACH * _EDGE) * self.fmax


@dataclass(frozen=True, slots=True)
class ShotContent:
    """What a shot holds.

    - excitation: the modes excited, each (mode, strength, fmin, fmax): the strength over a band
      (Hz) with the wavelet's Gaussian edges, the mode's entries added up. The wavelet's band
      shapes them all, so a mode excited over every frequency is the wavelet's own band.
    - direct_p, head_waves, reflections, air_wave: the strength of each such arrival, relative to
      the peak of the M0 part over the gather (0: none).
    - q: the surface waves' quality factor, the same at every frequency (Kjartansson's model: see
      attenuated_velocities)."""

    excitation: tuple[tuple[int, float, float, float], ...]
    direct_p: float
    head_waves: float
    reflections: float
    air_wave: float
    q: float = 30.0

    def __post_init__(self) -> None:
        for mode, strength, fmin, fmax in self.excitation:
            if mode < 0:
                raise ValueError(f"An excited mode must be 0 or more, got {mode}")
            if not strength >= 0:
                raise ValueError(f"An excitation's strength must be >= 0, got {strength}")
            if not 0 < fmin < fmax:
                raise ValueError(
                    f"An excitation's band must be 0 < fmin < fmax, got {fmin} to {fmax} Hz"
                )
        for name in ("direct_p", "head_waves", "reflections", "air_wave"):
            if not getattr(self, name) >= 0:
                raise ValueError(f"The {name} strength must be >= 0, got {getattr(self, name)}")
        if not self.q > 0:
            raise ValueError(f"q must be > 0, got {self.q}")


@dataclass(frozen=True, slots=True, eq=False)  # its arrays have no == a dataclass could use
class ShotTruth:
    """A shot's truth, receivers first and times (s) within its record, all read-only.

    - surface_window: (receivers, 2), the start and end between which a trace holds 99 % of its
      surface-wave energy (0.5 % before, 0.5 % after), measured; NaN on a trace that holds none.
    - arrivals: the onset at each receiver, (receivers,), of each arrival the record holds (its
      strength in the shot's content above 0): "direct_p", for each interface k from the top
      (1: under the top layer) "head_p_<k>" and "head_s_<k>" (NaN before their critical
      distance, and everywhere where a layer above is as fast as the refractor) and
      "reflection_<k>", and "air".
    - surface: the surface waves (receivers, samples), the modes only.
    - body: every body wave and the air wave (receivers, samples).

    The shot's traces are surface + body."""

    surface_window: np.ndarray
    arrivals: dict[str, np.ndarray]
    surface: np.ndarray
    body: np.ndarray

    def __post_init__(self) -> None:
        for array in (self.surface_window, self.surface, self.body, *self.arrivals.values()):
            array.setflags(write=False)


def synthesize_shot(
    line: LineGround,
    source_x: float,
    receiver_x: np.ndarray,
    sampling_hz: float,
    duration_s: float,
    wavelet: Wavelet,
    content: ShotContent,
    shot_time_s: float = 0.0,
    *,
    reach_m: float | None = None,
    step_m: float = 1.0,
) -> tuple[np.ndarray, ShotTruth]:
    """The traces (receivers, samples; float64) of a shot at `source_x` (m along `line`) into
    receivers at `receiver_x` (m), sampled at `sampling_hz` for `duration_s`, and their truth.
    The shot is at `shot_time_s` within the record (a trigger error when > 0): every arrival in
    the truth is a time within the record. `reach_m` (m) is the distance the record is padded
    for where it is more than the farthest receiver's (None: that one): the same for the shots of
    a line, it gives them the same frequencies. `step_m` (m) is the step at which a path's
    grounds are taken (see the module). The physics is the module's."""
    receiver_x = np.asarray(receiver_x, dtype=np.float64)
    spacing = _check(
        receiver_x,
        source_x,
        sampling_hz,
        duration_s,
        wavelet,
        content,
        shot_time_s,
        reach_m,
        step_m,
    )
    n = round(duration_s * sampling_hz)
    offset = np.abs(receiver_x - source_x)
    distance = np.maximum(offset, spacing / 2)
    table = _table(wavelet)

    # The record synthesised: long enough for the slowest waves to cross the spread, and the
    # wavelet's tail after them. (The water table leaves Vs as it is: the dry `left` and `right`
    # have the line's.)
    slowest_vs = min(*line.left.vs, *line.right.vs)
    spread = float(distance.max()) if reach_m is None else max(float(distance.max()), reach_m)
    padded_s = duration_s + spread / (_SLOWEST * slowest_vs) + table[1].size / table[0]
    n_padded = math.ceil(padded_s * sampling_hz)  # numpy's FFT is fast at any length
    fs = np.fft.rfftfreq(n_padded, 1 / sampling_hz)
    low = max(float(GRID[0]), (1 - _REACH * _EDGE) * wavelet.fmin)
    computed = np.flatnonzero((fs >= low) & (fs <= GRID[-1]) & (fs < sampling_hz / 2))
    f = fs[computed]
    spectrum = np.fft.rfft(_read(table, np.arange(n_padded) / sampling_hz))[computed]
    spectrum = spectrum * np.exp(-2j * np.pi * f * shot_time_s)

    def mode_part(mode: int, excitation: np.ndarray) -> np.ndarray:
        excited = spectrum * excitation
        return _mode(
            line, source_x, receiver_x, distance, f, computed, excited, mode, content.q, step_m
        )

    surface = np.zeros((receiver_x.size, n))
    m0_peak = 0.0
    for mode in sorted({mode for mode, *_ in content.excitation}):
        excitation = sum(
            (
                strength * _band(f, lo, hi)
                for m, strength, lo, hi in content.excitation
                if m == mode
            ),
            start=np.zeros(f.size),
        )
        if not excitation.any():
            continue
        part = np.fft.irfft(mode_part(mode, excitation), n_padded, axis=1)
        surface += part[:, :n]
        if mode == 0:
            m0_peak = float(np.abs(part).max())  # over all of it, however long the record
    surface[:, : math.ceil(shot_time_s * sampling_hz)] = 0.0  # nothing before the shot

    arrivals = {  # the arrivals the record holds: those of a strength above 0
        name: shot_time_s + onset
        for name, onset in _arrivals(line.at(source_x), offset).items()
        if _strength(name, content) > 0
    }
    body = np.zeros((receiver_x.size, n))
    if arrivals:
        if m0_peak == 0:  # no M0 excited: the M0 that the wavelet alone would give
            m0_peak = float(
                np.abs(np.fft.irfft(mode_part(0, np.ones(f.size)), n_padded, axis=1)).max()
            )
        body = _body(arrivals, distance, m0_peak, wavelet, content, n, sampling_hz)
    truth = ShotTruth(_surface_window(surface, sampling_hz), arrivals, surface, body)
    return surface + body, truth


def attenuated_velocities(elastic: np.ndarray, fs: np.ndarray, q: float) -> np.ndarray:
    """The phase velocities (m/s) at which a mode travels in a shot of quality factor `q`, from
    its elastic ones `elastic` at the frequencies `fs` (Hz, positive): Kjartansson's constant Q,
    elastic times (fs / Q_REFERENCE_HZ)^gamma with gamma = arctan(1/q) / π. The shots' modes
    travel at them, so the truth of their M0 is these; NaN stays NaN."""
    if not q > 0:
        raise ValueError(f"q must be > 0, got {q}")
    frequencies = np.asarray(fs, dtype=np.float64)
    if not (frequencies > 0).all():
        raise ValueError(f"The frequencies must be positive, got {fs}")
    return np.asarray(elastic, dtype=np.float64) * (frequencies / Q_REFERENCE_HZ) ** _gamma(q)


def wavenumbers(slowness: np.ndarray, fs: np.ndarray, q: float) -> np.ndarray:
    """A mode's wavenumbers (rad/m, complex) of quality factor `q` along paths of elastic
    slowness `slowness` (s/m) at the frequencies `fs` (Hz, positive), broadcast together:
    Kjartansson's k = ω·S·(f / Q_REFERENCE_HZ)^-gamma·(1 - i·tan(π·gamma / 2)), gamma =
    arctan(1/q) / π. Its real part is ω over attenuated_velocities; its imaginary part damps the
    wave as exp(-ω·S·r/(2q)) does. NaN where the slowness is."""
    loss = 1 - 1j * math.tan(math.pi * _gamma(q) / 2)  # the wavenumber's damping per radian
    return 2 * np.pi * fs / attenuated_velocities(1 / slowness, fs, q) * loss


def green(k: np.ndarray, r: np.ndarray | float, *, far_field: bool = False) -> np.ndarray:
    """A mode's causal 2-D Green's function at the distances `r` (m, > 0) for its wavenumbers `k`
    (rad/m, complex: `wavenumbers`), broadcast together: -i·H0⁽²⁾(kr) times √(iπk/2), the causal
    half-derivative that makes its far field exp(-ikr)/√r (spread as 1/√r, damped, nothing
    before its time). With `far_field`, that far field, which it tends to a wavelength or more
    away."""
    if far_field:
        return np.exp(-1j * k * r) / np.sqrt(r)
    return np.exp(-0.25j * np.pi) * np.sqrt(np.pi * k / 2) * hankel2(0, k * r)


def mode_weights(slowness: np.ndarray, fs: np.ndarray) -> np.ndarray:
    """A mode's weights along paths of slowness `slowness` (s/m, NaN where the mode is missing),
    its last axis the frequencies `fs` (Hz, increasing): 1 where it exists, fading in from each
    frequency below which it is missing and out to each above which it is over a fifth of that
    frequency (a higher mode leaks into the half-space at its cut-off), 0 where it is missing."""
    exists = np.isfinite(slowness)
    frequencies = np.asarray(fs, dtype=np.float64)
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


def _gamma(q: float) -> float:
    """Kjartansson's gamma of the quality factor q: the phase velocity goes as the frequency to
    the power gamma."""
    return math.atan(1 / q) / math.pi


def _check(
    receiver_x: np.ndarray,
    source_x: float,
    sampling_hz: float,
    duration_s: float,
    wavelet: Wavelet,
    content: ShotContent,
    shot_time_s: float,
    reach_m: float | None,
    step_m: float,
) -> float:
    """Raise ValueError on a shot that `synthesize_shot` cannot make; return the receivers'
    spacing (m), the median gap between neighbours."""
    if receiver_x.ndim != 1 or receiver_x.size < 2 or not np.isfinite(receiver_x).all():
        raise ValueError(f"A shot needs at least 2 receivers, got positions {receiver_x}")
    spacing = float(np.median(np.diff(np.sort(receiver_x))))
    if not spacing > 0:
        raise ValueError(f"The receivers must stand apart, got positions {receiver_x}")
    if not math.isfinite(source_x):
        raise ValueError(f"source_x must be finite, got {source_x}")
    if not sampling_hz > 0:
        raise ValueError(f"sampling_hz must be > 0, got {sampling_hz}")
    if not duration_s * sampling_hz >= 1:
        raise ValueError(f"duration_s must hold a sample at least, got {duration_s}")
    if not 0 <= shot_time_s < duration_s:
        raise ValueError(f"shot_time_s must be within the record, got {shot_time_s}")
    if reach_m is not None and not (math.isfinite(reach_m) and reach_m >= 0):
        raise ValueError(f"reach_m must be finite and >= 0, got {reach_m}")
    if not (math.isfinite(step_m) and step_m > 0):
        raise ValueError(f"step_m must be finite and > 0, got {step_m}")
    top = wavelet.top_hz
    if sampling_hz / 2 < top:
        raise ValueError(
            f"The record's Nyquist frequency ({sampling_hz / 2:g} Hz) must be above the "
            f"wavelet's band and its top edge ({top:g} Hz)"
        )
    if content.air_wave > 0 and wavelet.fmax <= AIR_HIGH_PASS:
        raise ValueError(
            f"An air wave needs a wavelet reaching above {AIR_HIGH_PASS:g} Hz, got fmax "
            f"{wavelet.fmax} Hz"
        )
    return spacing


def _rise(fs: np.ndarray, fmin: float) -> np.ndarray:
    """A band's bottom edge at the frequencies fs (Hz): 1 from fmin up, a Gaussian a fifth of
    fmin wide below."""
    return np.where(fs < fmin, np.exp(-0.5 * ((fmin - fs) / (_EDGE * fmin)) ** 2), 1.0)


def _fall(fs: np.ndarray, fmax: float) -> np.ndarray:
    """A band's top edge at the frequencies fs (Hz): 1 up to fmax, a Gaussian a fifth of fmax
    wide above."""
    return np.where(fs > fmax, np.exp(-0.5 * ((fs - fmax) / (_EDGE * fmax)) ** 2), 1.0)


def _band(fs: np.ndarray, fmin: float, fmax: float) -> np.ndarray:
    """1 between fmin and fmax (Hz), Gaussian edges a fifth of each edge wide outside them."""
    return _rise(fs, fmin) * _fall(fs, fmax)


@lru_cache(maxsize=16)
def _table(wavelet: Wavelet) -> tuple[float, np.ndarray]:
    """`wavelet` sampled finely enough to be read at any time by linear interpolation: the rate
    (Hz) and the samples, the first at its onset, its peak 1, its tail cut below _TAIL."""
    rate = _TABLE_RATE * wavelet.fmax
    n = 2 ** math.ceil(math.log2(rate * max(_TABLE_S, _TABLE_PERIODS / wavelet.fmin)))
    fs = np.fft.rfftfreq(n, 1 / rate)
    top = _fall(fs, wavelet.fmax)
    pulse = np.fft.irfft(top, n)  # zero phase: its peak at 0, its left half wrapped to the end
    i = int(np.argmax(pulse < 0))  # its first zero after the peak lies before sample i
    zero = (i - 1 + pulse[i - 1] / (pulse[i - 1] - pulse[i])) / rate
    pulse = np.fft.irfft(top * np.exp(-2j * np.pi * fs * zero), n)  # its zero before the peak at 0
    pulse[n // 2 :] = 0.0  # cut: what came before 0 is wrapped to the end
    # The bottom edge as a minimum-phase high-pass, from its folded cepstrum.
    cepstrum = np.fft.irfft(np.log(_rise(fs, wavelet.fmin)), n)
    cepstrum[1 : n // 2] *= 2.0
    cepstrum[n // 2 + 1 :] = 0.0
    samples = np.fft.irfft(np.fft.rfft(pulse) * np.exp(np.fft.rfft(cepstrum)), n)[: n // 2]
    samples /= np.abs(samples).max()
    last = int(np.flatnonzero(np.abs(samples) >= _TAIL)[-1])
    return rate, samples[: last + 1]


def _read(table: tuple[float, np.ndarray], t: np.ndarray) -> np.ndarray:
    """The wavelet of `table` at the times t (s, any shape) after its onset: 0 before it and
    after its tail."""
    rate, samples = table
    return np.interp(t * rate, np.arange(samples.size), samples, left=0.0, right=0.0)


def _mode(
    line: LineGround,
    source_x: float,
    receiver_x: np.ndarray,
    distance: np.ndarray,
    f: np.ndarray,
    computed: np.ndarray,
    spectrum: np.ndarray,
    mode: int,
    q: float,
    step_m: float,
) -> np.ndarray:
    """The spectra of one mode at the record's frequencies (receivers, frequencies; 0 where not
    `computed`): at each receiver, `spectrum` (at the frequencies f, the `computed` ones) times
    the mode's causal 2-D Green's function at `distance` (m), its wavenumber Kjartansson's of
    quality factor q along its path's slowness (on the lattice of `step_m`), and its fades where
    it begins and ends. ValueError where M0 is missing along a path at a frequency of the record:
    it is guaranteed on GRID only, and a gap would leave a hole in the record and its truth."""
    along = slowness_along(line, change_span(line, receiver_x), mode, f, step_m)
    slowness = along.mean(np.full(receiver_x.size, source_x), receiver_x)
    exists = np.isfinite(slowness)
    if mode == 0 and not exists.all():
        missing = f[~exists.all(axis=0)]
        raise ValueError(
            f"The fundamental mode is missing along the shot's paths at {missing[0]:g} Hz (and "
            f"{missing.size - 1} other frequencies of the record): it is drawn to exist on "
            "modes.GRID only"
        )
    rows, columns = np.nonzero(exists)
    wave = green(wavenumbers(slowness[exists], f[columns], q), distance[rows])
    full = np.zeros((receiver_x.size, int(computed[-1]) + 1), dtype=np.complex128)
    full[rows, computed[columns]] = spectrum[columns] * mode_weights(slowness, f)[exists] * wave
    return full


def _fades(exists: np.ndarray, fs: np.ndarray) -> np.ndarray:
    """1 where a mode exists at the frequencies fs (Hz, increasing) and 0 where not, fading in
    from each frequency below which it is missing and out to each above which it is, over a
    fifth of that frequency (the half-Gaussian of the wavelet's edges)."""
    weight = np.zeros(fs.size)
    bounds = np.flatnonzero(np.diff(np.concatenate(([0], exists.astype(np.int64), [0]))))
    for start, stop in zip(bounds[::2].tolist(), bounds[1::2].tolist(), strict=True):
        run = np.ones(stop - start)
        if start > 0:
            below = fs[start - 1]
            run *= 1 - np.exp(-0.5 * ((fs[start:stop] - below) / (_EDGE * below)) ** 2)
        if stop < fs.size:
            above = fs[stop]
            run *= 1 - np.exp(-0.5 * ((above - fs[start:stop]) / (_EDGE * above)) ** 2)
        weight[start:stop] = run
    return weight


def _arrivals(ground: Ground, offset: np.ndarray) -> dict[str, np.ndarray]:
    """The onsets (s after the shot) at the offsets (m) of the body waves of `ground` and of the
    air wave, named as ShotTruth's arrivals."""
    thickness = np.array(ground.thickness[:-1])  # the layers above the half-space
    vp, vs = np.array(ground.vp), np.array(ground.vs)
    arrivals = {"direct_p": offset / vp[0]}
    for k in range(1, ground.n_layers):  # the interface under layer k - 1
        above = thickness[:k]
        arrivals[f"head_p_{k}"] = _head_wave(above, vp[:k], float(vp[k]), offset)
        arrivals[f"head_s_{k}"] = _head_wave(above, vs[:k], float(vs[k]), offset)
        t0 = 2 * float((above / vp[:k]).sum())  # two-way vertical time, v_rms of the layers
        v_rms = math.sqrt(2 * float((above * vp[:k]).sum()) / t0)
        arrivals[f"reflection_{k}"] = np.sqrt(t0**2 + (offset / v_rms) ** 2)
    arrivals["air"] = offset / AIR_VELOCITY
    return arrivals


def _head_wave(
    thickness: np.ndarray, velocity: np.ndarray, refractor: float, offset: np.ndarray
) -> np.ndarray:
    """The onsets (s) at the offsets (m) of the head wave along a refractor of velocity
    `refractor` (m/s) under layers of `thickness` (m) and `velocity`: x / refractor plus the
    intercept time, from the critical distance on (NaN before it); NaN everywhere when a layer
    above is as fast as the refractor, which then makes none."""
    if not (velocity < refractor).all():
        return np.full(offset.shape, np.nan)
    sine = velocity / refractor  # of each layer's critical angle
    cosine = np.sqrt(1 - sine**2)
    intercept = 2 * float((thickness * cosine / velocity).sum())
    critical = 2 * float((thickness * sine / cosine).sum())
    return np.where(offset >= critical, offset / refractor + intercept, np.nan)


def _body(
    arrivals: dict[str, np.ndarray],
    distance: np.ndarray,
    m0_peak: float,
    wavelet: Wavelet,
    content: ShotContent,
    n: int,
    sampling_hz: float,
) -> np.ndarray:
    """The body waves and the air wave (receivers, n samples): the wavelet at each arrival's
    onsets (s), times its strength, the M0 part's peak and r_near / r. The air wave's wavelet is
    the band above AIR_HIGH_PASS."""
    body = np.zeros((distance.size, n))
    t = np.arange(n) / sampling_hz
    fall_off = m0_peak * float(distance.min()) / distance
    for name, onset in arrivals.items():
        strength = _strength(name, content)
        present = np.isfinite(onset)
        if strength == 0 or not present.any():
            continue
        band = Wavelet(max(wavelet.fmin, AIR_HIGH_PASS), wavelet.fmax) if name == "air" else wavelet
        shape = _read(_table(band), t[None, :] - onset[present, None])
        body[present] += (strength * fall_off[present])[:, None] * shape
    return body


def _strength(name: str, content: ShotContent) -> float:
    """The strength in `content` of the arrival `name` (as ShotTruth's arrivals are named)."""
    if name == "direct_p":
        return content.direct_p
    if name == "air":
        return content.air_wave
    return content.head_waves if name.startswith("head_") else content.reflections


def _surface_window(surface: np.ndarray, sampling_hz: float) -> np.ndarray:
    """Each trace's surface-wave window (receivers, 2; s): the first samples by which it holds
    _OUTSIDE and 1 - _OUTSIDE of its energy; NaN on a trace that holds none."""
    energy = np.cumsum(surface**2, axis=1)
    total = energy[:, -1:]
    start = np.argmax(energy >= _OUTSIDE * total, axis=1)
    end = np.argmax(energy >= (1 - _OUTSIDE) * total, axis=1)
    window = np.column_stack((start, end)) / sampling_hz
    window[total[:, 0] == 0] = np.nan
    return window
