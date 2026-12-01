"""The synthetic passive records: noise sources whose waves travel through a line's ground along
its modes M0 and M1, with the shots' constant Q (their wavenumbers, Green's function and fades,
shared from shots). A distant noise field (synthesize_passive) is a passive line's ambient noise;
a passing vehicle (synthesize_vehicle) is traffic, on any line. Every random draw comes from the
numpy Generator given, so a seed gives the same record to the last bit, and every argument is
checked before the first draw.

The physics' choices:
- A path's slowness is the mean of 1/c along it, as path_slowness gives it: on a straight path
  from a source off the line to a receiver, x varies linearly with the path's length (the ground
  varies along x only), so its mean is the mean of 1/c over x between the two. It is read for
  every path from one integral of 1/c along x, on the line's lattice (the points `step_m` apart,
  from multiples of it: a metre by default; 1/c linear between them); a path lacks a mode where
  any point it crosses does. A line whose shots and truth take their grounds at a step passes it
  here too, so that the field, the vehicle, the shots and the truth read the same grounds. The
  modes are computed at GRID's frequencies only, which every record shares (and the modes' cache
  with them), and are interpolated between them: where two modes nearly meet (an osculation, on
  grounds of strong contrasts), they change within GRID's half hertz faster than that, and the
  phases there are approximate.
- M1 is M1_STRENGTH times as strong as M0 at every source. Q then favours it far away (faster,
  it loses less per metre): a few hundred metres off, it can be as strong as M0 at high
  frequencies.
- The noise field: each of its sources lies at an azimuth drawn uniformly within
  azimuth_spread_deg around azimuth_deg (the direction it lies in from the line's middle, in
  degrees counterclockwise from the line's direction: 0 beyond the line's end, 180 beyond its
  start, 90 and 270 abeam on either side), at a distance drawn uniformly within distance_m. Each
  emits stationary noise in the band, Gaussian at every frequency, its amplitude spectrum its own
  tilt (f / the band's centre)^alpha (alpha drawn in [-1, 1]) at the same mean power over the
  band as every other source's. Its waves reach a receiver in the far-field form exp(-ikr)/√r,
  r floored at half a receiver spacing: the sources are meant far (a wavelength or more), where
  the Hankel form tends to it; a nearer one is made all the same. The noise is periodic over the
  record, so its delays are circular and need no padding: the record is a stretch of a
  stationary field. Its spectrum is summed source by source (memory holds one source's spectrum
  beside the sum), the modes' slowness interpolated from GRID's frequencies to the record's; the
  record is scaled to an RMS of 1 over all its samples.
- The vehicle moves at speed_mps (negative: the other way) on a straight track heading
  heading_deg (0: along the line towards its end, 90: across it; counterclockwise, as the
  azimuths), its closest point to the line's middle offset_m to the left of its heading (for
  heading 0, offset_m off the line; for heading 90, on the line, offset_m before its middle),
  reached pass_s into the record. It emits noise in its band, flat, all the time: each instant
  of it emitted where the vehicle then is, through each mode's causal Green's function (the
  Hankel form: the vehicle passes within a wavelength of receivers); a track of point sources.
  The Green's function's amplitude is taken at distances floored at half a spacing, its delays
  and phase at the true ones (as the shots' body waves): the vehicle may drive over a receiver.
- That sum is taken slice by slice of the noise's spectrum (half a hertz wide, around GRID's
  frequencies): a slice's envelope reaches a receiver after its group delay along the path, at
  the frequency the Doppler shift makes it, f' with 2πf' = 2πf - Re k(f')·dr/dt (the mode's
  wavenumber at the frequency heard), times the mode's Green's function there and 1 / sqrt|det|
  of the sum's phase's Hessian (its stationary phase: the motion's compression of time, bent by
  the group delay's change with the Doppler shift). Summed directly instead, emission by
  emission, the record differs by 1 to 2 % of its RMS (3 % at half the speed limit below; 5 %
  at a receiver it drives over); modes read at the frequency emitted would differ by 4 to 10 %.
  The motion's delay and Doppler so come with the ground's dispersion and Q. A path's average
  can change faster than the motion lets a travel time change (at most the slowness under the
  vehicle times its speed: the eikonal equation), on a line whose ground changes along it: where
  later noise would arrive before earlier, only the noise no later noise overtakes is heard,
  compressed no more than the motion alone can.
- The vehicle must be slower than half the slowest velocity (phase or group) of its waves: of
  both modes, over the line's grounds and the frequencies its band is heard at. Its noise is
  emitted from before the record, early enough for the first of it to reach every receiver by
  the record's start along the slowest waves (so its start holds what was emitted earlier), a
  lead which grows as 1/(U - v), and the Doppler shift (to f / (1 - v/c)) with it. Its record is
  scaled so that the vehicle, held still at its closest point to the line's middle, gives its
  nearest receiver an RMS of 1: as it passes, about what that receiver hears (more as it comes,
  less as it goes)."""

import math
from dataclasses import dataclass

import numpy as np

from sigpipe.synthetic.grounds import Ground, LineGround
from sigpipe.synthetic.modes import GRID, phase_velocities
from sigpipe.synthetic.shots import green, mode_weights, wavenumbers

# M1's amplitude relative to M0's, at every source and every frequency both have.
M1_STRENGTH = 0.25
# A noise source's amplitude spectrum is (f / the band's centre)^alpha, alpha drawn in this range.
_TILT = (-1.0, 1.0)
# A vehicle must be slower than this share of the slowest velocity of its waves.
_SPEED_SHARE = 0.5
# GRID's step (Hz): the vehicle's noise is sliced around GRID's frequencies, this wide.
_STEP = float(GRID[1] - GRID[0])
# The vehicle's emission is followed at times at most _MOST_S apart (its slices' envelopes, a
# quarter of a hertz wide, are then read within 0.3 %), the vehicle moving at most _MOVE of its
# distance to the nearest receiver between two, and the phase of its waves bending at most
# _BEND radians from a line between two; that distance is found every _FINE_S.
_MOST_S = 0.05
_MOVE = 0.2
_BEND = 0.01
_FINE_S = 0.001
# Newton's steps for the frequency a receiver hears (each a slice's Doppler shift).
_NEWTON = 6
# A path shorter than this (m) has the slowness where it lies.
_POINT_M = 1e-6


@dataclass(frozen=True, slots=True)
class NoiseField:
    """Distant noise sources around a line: `sources` of them, each `distance_m` (the nearest
    and the farthest, m) from the line's middle, from directions spread over
    `azimuth_spread_deg` (360: from every direction; 30: from one side) around `azimuth_deg`
    (the main direction, in degrees counterclockwise from the line's direction: 0 beyond its
    end, 180 beyond its start), each emitting noise of its own spectrum in `band` (Hz, within
    GRID's range, where the modes are known). A straight line of receivers measures a wave
    arriving at θ from its axis at c / cos θ, so the correlations show M0 itself only where the
    field covers the axis (a spread of 180° or more, or a main direction within half the spread
    of 0° or 180°): noise from beside the line shows its apparent velocity."""

    sources: int
    distance_m: tuple[float, float]
    azimuth_spread_deg: float
    azimuth_deg: float
    band: tuple[float, float]

    def __post_init__(self) -> None:
        if not self.sources >= 1:
            raise ValueError(f"A noise field's sources must be 1 or more, got {self.sources}")
        nearest, farthest = self.distance_m
        if not 0 <= nearest <= farthest < math.inf:
            raise ValueError(
                "The sources' distances must be 0 <= nearest <= farthest, finite, got "
                f"{self.distance_m}"
            )
        if not 0 <= self.azimuth_spread_deg <= 360:
            raise ValueError(
                f"azimuth_spread_deg must be from 0 to 360, got {self.azimuth_spread_deg}"
            )
        if not math.isfinite(self.azimuth_deg):
            raise ValueError(f"azimuth_deg must be finite, got {self.azimuth_deg}")
        _check_band(self.band)


def synthesize_passive(
    line: LineGround,
    receiver_x: np.ndarray,
    sampling_hz: float,
    duration_s: float,
    field: NoiseField,
    rng: np.random.Generator,
    *,
    q: float,
    step_m: float = 1.0,
) -> np.ndarray:
    """The traces (receivers, samples; float64) of the noise field `field` around `line` at the
    receivers at `receiver_x` (m along the line), sampled at `sampling_hz` for `duration_s`, its
    waves through the line's M0 and M1 with the quality factor `q`, the grounds taken at the
    lattice of `step_m` (m); scaled to an RMS of 1. The physics is the module's."""
    receiver_x = np.asarray(receiver_x, dtype=np.float64)
    spacing = _check_record(receiver_x, sampling_hz, duration_s, q, step_m)
    low, high = field.band
    _check_nyquist(high, sampling_hz, "the field's band")
    n = round(duration_s * sampling_hz)
    f = np.fft.rfftfreq(n, 1 / sampling_hz)
    bins = np.flatnonzero((f >= low) & (f <= high))
    if bins.size == 0:
        raise ValueError(
            f"The band {low:g} to {high:g} Hz holds no frequency of a record of {duration_s} s"
        )
    fb = f[bins]
    grid = _grid_over(float(fb[0]), float(fb[-1]))
    _check_m0(_grounds(line, receiver_x, step_m), grid)

    azimuth = np.radians(
        field.azimuth_deg + field.azimuth_spread_deg * (rng.random(field.sources) - 0.5)
    )
    distance = rng.uniform(*field.distance_m, field.sources)
    tilt = rng.uniform(*_TILT, field.sources)
    middle = float(receiver_x.max() + receiver_x.min()) / 2
    x, y = middle + distance * np.cos(azimuth), distance * np.sin(azimuth)

    alongs = [_along(line, _changing(line, receiver_x), mode, grid, step_m) for mode in (0, 1)]
    below = np.clip(np.searchsorted(grid, fb, side="right") - 1, 0, grid.size - 2)
    fraction = (fb - grid[below]) / (grid[below + 1] - grid[below])
    centre = math.sqrt(low * high)
    spectra = np.zeros((receiver_x.size, f.size), dtype=np.complex128)
    for source in range(field.sources):
        shape = (fb / centre) ** tilt[source]
        shape /= math.sqrt(float(np.mean(shape**2)))
        emitted = shape * (rng.standard_normal(fb.size) + 1j * rng.standard_normal(fb.size))
        r = np.maximum(np.hypot(receiver_x - x[source], y[source]), spacing / 2)[:, None]
        start = np.full(receiver_x.size, x[source])
        waves = np.zeros((receiver_x.size, fb.size), dtype=np.complex128)
        for strength, along in zip((1.0, M1_STRENGTH), alongs, strict=True):
            on_grid = along.mean(start, receiver_x)
            slowness = on_grid[:, below] * (1 - fraction) + on_grid[:, below + 1] * fraction
            waves += strength * _waves(slowness, fb, q, r, far_field=True)
        spectra[:, bins] += emitted * waves
    xt = np.fft.irfft(spectra, n, axis=1)
    rms = math.sqrt(float(np.mean(xt**2)))
    if not rms > 0:
        raise ValueError(
            "No wave of the field reached the receivers: its sources are too far for its band "
            f"at q = {q}"
        )
    return xt / rms


def synthesize_vehicle(
    line: LineGround,
    receiver_x: np.ndarray,
    sampling_hz: float,
    duration_s: float,
    speed_mps: float,
    rng: np.random.Generator,
    *,
    q: float,
    heading_deg: float = 0.0,
    offset_m: float = 5.0,
    pass_s: float | None = None,
    band: tuple[float, float] = (5.0, 40.0),
    step_m: float = 1.0,
) -> np.ndarray:
    """The traces (receivers, samples; float64) of a vehicle passing `line`'s receivers at
    `receiver_x` (m along the line), sampled at `sampling_hz` for `duration_s`: moving at
    `speed_mps` heading `heading_deg` (0: along the line towards its end; 90: across it), its
    track's closest point to the line's middle `offset_m` from it, reached `pass_s` into the
    record (by default, mid-record), emitting noise in `band` (Hz) whose waves travel the line's
    M0 and M1 with the quality factor `q`, the grounds taken at the lattice of `step_m` (m).
    Scaled so that the vehicle held still at that closest point gives its nearest receiver an RMS
    of 1. The physics is the module's."""
    receiver_x = np.asarray(receiver_x, dtype=np.float64)
    spacing = _check_record(receiver_x, sampling_hz, duration_s, q, step_m)
    if not math.isfinite(speed_mps):
        raise ValueError(f"speed_mps must be finite, got {speed_mps}")
    if not math.isfinite(heading_deg):
        raise ValueError(f"heading_deg must be finite, got {heading_deg}")
    if not (math.isfinite(offset_m) and offset_m >= 0):
        raise ValueError(f"offset_m must be finite and >= 0, got {offset_m}")
    passing = duration_s / 2 if pass_s is None else pass_s
    if not math.isfinite(passing):
        raise ValueError(f"pass_s must be finite, got {pass_s}")
    _check_band(band)
    _check_nyquist(band[1], sampling_hz, "the vehicle's band")
    track = _track(
        line,
        receiver_x,
        spacing,
        sampling_hz,
        duration_s,
        speed_mps,
        q,
        heading_deg,
        offset_m,
        passing,
        band,
        step_m,
    )
    emitted = rng.standard_normal(track.bins.size) + 1j * rng.standard_normal(track.bins.size)
    return _vehicle_waves(track, emitted) / _still_rms(track, emitted)


def _check_band(band: tuple[float, float]) -> None:
    low, high = band
    if not float(GRID[0]) <= low < high <= float(GRID[-1]):
        raise ValueError(
            f"A band must be low < high within the modes' grid ({GRID[0]:g} to {GRID[-1]:g} Hz), "
            f"got {low} to {high} Hz"
        )


def _check_record(
    receiver_x: np.ndarray, sampling_hz: float, duration_s: float, q: float, step_m: float
) -> float:
    """Raise ValueError on a record that cannot be made; return the receivers' spacing (m), the
    median gap between neighbours."""
    if receiver_x.ndim != 1 or receiver_x.size < 2 or not np.isfinite(receiver_x).all():
        raise ValueError(f"A record needs at least 2 receivers, got positions {receiver_x}")
    spacing = float(np.median(np.diff(np.sort(receiver_x))))
    if not spacing > 0:
        raise ValueError(f"The receivers must stand apart, got positions {receiver_x}")
    if not (math.isfinite(sampling_hz) and sampling_hz > 0):
        raise ValueError(f"sampling_hz must be > 0, got {sampling_hz}")
    if not (math.isfinite(duration_s) and duration_s * sampling_hz >= 1):
        raise ValueError(f"duration_s must hold a sample at least, got {duration_s}")
    if not q > 0:
        raise ValueError(f"q must be > 0, got {q}")
    if not (math.isfinite(step_m) and step_m > 0):
        raise ValueError(f"step_m must be finite and > 0, got {step_m}")
    return spacing


def _check_nyquist(top_hz: float, sampling_hz: float, what: str) -> None:
    if not top_hz < sampling_hz / 2:
        raise ValueError(
            f"The record's Nyquist frequency ({sampling_hz / 2:g} Hz) must be above {what} "
            f"({top_hz:g} Hz)"
        )


def _grid_over(low: float, high: float) -> np.ndarray:
    """GRID's frequencies (Hz) from the last at or below `low` to the first at or above `high`,
    two at least."""
    first = math.floor((low - GRID[0]) / _STEP)
    last = max(math.ceil((high - GRID[0]) / _STEP), first + 1)
    if last > GRID.size - 1:
        first, last = first - 1, GRID.size - 1
    return GRID[first : last + 1]


def _nearest_on_grid(fs: np.ndarray) -> np.ndarray:
    """The index in GRID of the GRID frequency nearest each of the frequencies fs (Hz), halves
    to the even index."""
    return np.rint((fs - GRID[0]) / _STEP).astype(np.int64)


def _changing(line: LineGround, receiver_x: np.ndarray) -> tuple[float, float]:
    """The span (m) of `line` its receivers and its ground's change cover: beyond it, the
    ground is its end's (`left` before the change, `right` after it)."""
    lo = min(float(receiver_x.min()), line.x0, line.x1)
    return lo, max(float(receiver_x.max()), line.x0, line.x1)


def _lattice(span: tuple[float, float], step_m: float) -> np.ndarray:
    """The points (m) `step_m` apart, multiples of it, over `span` (m) and one past it each way:
    the points path_slowness takes the grounds of a path between receivers at, at that step."""
    return np.arange(math.floor(span[0] / step_m) - 1, math.ceil(span[1] / step_m) + 2) * step_m


def _grounds(line: LineGround, receiver_x: np.ndarray, step_m: float = 1.0) -> list[Ground]:
    """Every ground a path along `line` can cross: the ground at every point of the lattice of
    `step_m` over the span its receivers and its change cover, one past it each way (its two
    ends', and a channel's lens, which is at least a metre wide, so wider than a step of a metre
    or less). They come from `at`, which holds the water table: the line's `left` and `right` are
    the dry grounds its change is between."""
    return [line.at(x) for x in _lattice(_changing(line, receiver_x), step_m).tolist()]


def _check_m0(grounds: list[Ground], fs: np.ndarray) -> None:
    """Raise ValueError unless M0 exists in all of `grounds` at some of the frequencies fs (Hz):
    then every path has it there, and the record holds waves."""
    shared = np.ones(fs.size, dtype=bool)
    for ground in grounds:
        shared &= np.isfinite(phase_velocities(ground, 0, fs))
    if not shared.any():
        raise ValueError(
            f"M0 must exist under the whole line at some frequency from {fs[0]:g} to {fs[-1]:g} Hz"
        )


@dataclass(frozen=True, slots=True, eq=False)  # its arrays have no == a dataclass could use
class _Along:
    """A mode's slowness along a line at some frequencies, on the line's lattice x0, x0 + step,
    ...: 1/c (0 where the mode is missing), its integral from x0 with 1/c linear between the
    points, and the count of points lacking the mode before each, so that any path's mean
    slowness takes a few reads (points, frequencies; the count has one row more). Beyond the
    points the ground is the end points': 1/c constant there, its integral linear."""

    x0: float
    step: float
    slowness: np.ndarray
    integral: np.ndarray
    lacking: np.ndarray

    def mean(self, xa: np.ndarray, xb: np.ndarray) -> np.ndarray:
        """The mean slowness (s/m; paths, frequencies) of the paths from xa to xb (m, either way
        round): NaN where a point a path crosses lacks the mode."""
        lo, hi = np.minimum(xa, xb), np.maximum(xa, xb)
        integral_lo, slowness_lo = self._read(lo)
        integral_hi, _ = self._read(hi)
        span = (hi - lo)[:, None]
        long = span > _POINT_M
        mean = np.where(long, (integral_hi - integral_lo) / np.where(long, span, 1.0), slowness_lo)
        last = self.slowness.shape[0] - 1
        first = np.clip(np.floor((lo - self.x0) / self.step).astype(np.int64), 0, last)
        past = np.clip(np.ceil((hi - self.x0) / self.step).astype(np.int64), 0, last) + 1
        return np.where(self.lacking[past] - self.lacking[first] > 0, np.nan, mean)

    def _read(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The integral of 1/c from x0 to the positions x (m), and 1/c there."""
        last = self.slowness.shape[0] - 1
        inside = np.clip(x, self.x0, self.x0 + last * self.step)
        j = np.clip(np.floor((inside - self.x0) / self.step).astype(np.int64), 0, last - 1)
        into = ((inside - self.x0) / self.step - j)[:, None]  # the share of a step
        here, there = self.slowness[j], self.slowness[j + 1]
        slowness = here + (there - here) * into
        integral = (
            self.integral[j] + here * into * self.step + (there - here) * into**2 * self.step / 2
        )
        return integral + slowness * (x - inside)[:, None], slowness


def _along(
    line: LineGround, span: tuple[float, float], mode: int, fs: np.ndarray, step_m: float = 1.0
) -> _Along:
    """Mode `mode`'s slowness along `line` at the frequencies fs (Hz), on its lattice of `step_m`
    over `span` (m), beyond which its ground does not change, and one point past it each way:
    however far a path reaches, memory holds the span's points only."""
    points = _lattice(span, step_m)
    slowness = np.array([1.0 / phase_velocities(line.at(x), mode, fs) for x in points.tolist()])
    missing = np.isnan(slowness)
    slowness[missing] = 0.0
    steps = (slowness[1:] + slowness[:-1]) / 2 * step_m
    integral = np.concatenate((np.zeros((1, fs.size)), np.cumsum(steps, axis=0)))
    lacking = np.concatenate((np.zeros((1, fs.size), dtype=np.int64), np.cumsum(missing, axis=0)))
    return _Along(float(points[0]), step_m, slowness, integral, lacking)


def _waves(
    slowness: np.ndarray, fs: np.ndarray, q: float, r: np.ndarray, *, far_field: bool = False
) -> np.ndarray:
    """A mode's waves (complex, the shape of `slowness`, whose last axis is the frequencies fs,
    Hz) at the distances r (m, broadcast against it): its weights times its Green's function of
    quality factor q along the paths' slowness; 0 where it is missing."""
    exists = np.isfinite(slowness)
    frequencies = np.broadcast_to(fs, slowness.shape)[exists]
    distance = np.broadcast_to(r, slowness.shape)[exists]
    k = wavenumbers(slowness[exists], frequencies, q)
    wave = np.zeros(slowness.shape, dtype=np.complex128)
    wave[exists] = mode_weights(slowness, fs)[exists] * green(k, distance, far_field=far_field)
    return wave


@dataclass(frozen=True, slots=True, eq=False)  # its arrays have no == a dataclass could use
class _Track:
    """A vehicle's track over a line, and the frequencies and times its waves are taken at: the
    line and its receivers (their spacing), the record (its rate and samples), the vehicle's
    speed (m/s, signed), its heading's direction, the track's closest point to the line's middle
    and when it is there (s), q, the step (m) of the lattice the grounds are taken at; the GRID
    frequencies its noise is sliced around and the ones the modes are read at (the slices and
    their Doppler shifts), the largest wavenumber of its waves (rad/m), the most the motion can
    compress their time (1 / (1 - |speed|·S), S their largest group slowness), and its emission:
    from t0 (s, before the record), n_emitted samples, its spectrum at the rfft bins `bins` (the
    band's), of frequencies `bin_hz` (Hz), each heard in the slice `bin_slice` (the slices' index
    of its nearest GRID frequency)."""

    line: LineGround
    receiver_x: np.ndarray
    spacing: float
    sampling_hz: float
    n_samples: int
    speed: float
    direction: tuple[float, float]
    closest: tuple[float, float]
    pass_s: float
    q: float
    step_m: float
    slices: np.ndarray
    grid: np.ndarray
    kappa_max: float
    compression: float
    t0: float
    n_emitted: int
    bins: np.ndarray
    bin_hz: np.ndarray
    bin_slice: np.ndarray

    def position(self, tau: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The vehicle's position (x along the line, y off it; m) at the times tau (s)."""
        travelled = self.speed * (tau - self.pass_s)
        return (
            self.closest[0] + travelled * self.direction[0],
            self.closest[1] + travelled * self.direction[1],
        )


def _track(
    line: LineGround,
    receiver_x: np.ndarray,
    spacing: float,
    sampling_hz: float,
    duration_s: float,
    speed: float,
    q: float,
    heading_deg: float,
    offset_m: float,
    pass_s: float,
    band: tuple[float, float],
    step_m: float = 1.0,
) -> _Track:
    """The track of a vehicle as synthesize_vehicle's arguments (checked) give it. ValueError for
    a vehicle too fast for its waves, or whose Doppler shift takes its band out of the modes'
    grid or past the record's Nyquist frequency."""
    heading = math.radians(heading_deg)
    direction = (math.cos(heading), math.sin(heading))
    middle = float(receiver_x.max() + receiver_x.min()) / 2
    half = float(receiver_x.max() - receiver_x.min()) / 2
    closest = (middle - offset_m * direction[1], offset_m * direction[0])
    first, last = (int(i) for i in _nearest_on_grid(np.array(band)))
    slices = GRID[first : last + 1]
    grounds = _grounds(line, receiver_x, step_m)
    _check_m0(grounds, slices)
    # The modes are read over the frequencies the slices are heard at: f / (1 ± |speed|·S), S
    # the largest phase slowness there; the vehicle is slower than its slowest waves' share.
    lo, hi = first - 1, last + 1
    while True:
        grid = GRID[max(lo, 0) : min(hi, GRID.size - 1) + 1]
        phase, group = _slowest(grounds, grid, q)
        if not abs(speed) * max(phase, group) < _SPEED_SHARE:
            raise ValueError(
                f"The vehicle must be slower than {_SPEED_SHARE:g} of the slowest velocity of its "
                f"waves ({1 / max(phase, group):.1f} m/s), got speed_mps {speed}"
            )
        doppler = abs(speed) * phase
        wider = (
            math.floor((slices[0] / (1 + doppler) - GRID[0]) / _STEP) - 1,
            math.ceil((slices[-1] / (1 - doppler) - GRID[0]) / _STEP) + 1,
        )
        if wider[0] >= lo and wider[1] <= hi:
            break
        lo, hi = min(lo, wider[0]), max(hi, wider[1])
    if slices[0] / (1 + doppler) < GRID[0] or slices[-1] / (1 - doppler) > GRID[-1]:
        raise ValueError(
            f"The vehicle's Doppler shift takes its band ({band[0]:g} to {band[1]:g} Hz) out of "
            f"the modes' grid ({GRID[0]:g} to {GRID[-1]:g} Hz) at speed_mps {speed}"
        )
    _check_nyquist(
        band[1] / (1 - doppler), sampling_hz, "the vehicle's band shifted by its Doppler"
    )
    # Emitted from before the record: by the record's start its first noise has reached every
    # receiver through the slowest waves (the later noise arrives later, the vehicle being
    # slower than them). Then it starts at most offset_m + half + |speed| (lead + |pass_s|) from
    # a receiver, which they cross in the lead: lead >= reach·S / (1 - |speed|·S).
    reach = offset_m + half + abs(speed) * abs(pass_s)
    lead = reach * group / (1 - abs(speed) * group)
    n_lead = math.ceil(lead * sampling_hz)
    n_samples = round(duration_s * sampling_hz)
    n_emitted = n_samples + n_lead
    f = np.fft.rfftfreq(n_emitted, 1 / sampling_hz)
    bins = np.flatnonzero((f >= band[0]) & (f <= band[1]))
    if bins.size == 0:
        raise ValueError(f"The vehicle's band {band[0]:g} to {band[1]:g} Hz holds no frequency")
    return _Track(
        line=line,
        receiver_x=receiver_x,
        spacing=spacing,
        sampling_hz=sampling_hz,
        n_samples=n_samples,
        speed=speed,
        direction=direction,
        closest=closest,
        pass_s=pass_s,
        q=q,
        step_m=step_m,
        slices=slices,
        grid=grid,
        kappa_max=2 * math.pi * float(grid[-1]) * phase,
        compression=1 / (1 - abs(speed) * group),
        t0=-n_lead / sampling_hz,
        n_emitted=n_emitted,
        bins=bins,
        bin_hz=f[bins],
        # The rounding of the band's edges: monotonic, it keeps every bin within the slices.
        bin_slice=_nearest_on_grid(f[bins]) - first,
    )


def _slowest(grounds: list[Ground], fs: np.ndarray, q: float) -> tuple[float, float]:
    """The largest phase and group slowness (s/m, attenuated) of M0 and M1 over `grounds` at the
    frequencies fs (Hz, GRID's)."""
    phase = group = 0.0
    omega = 2 * np.pi * fs
    for ground in grounds:
        for mode in (0, 1):
            slowness = 1 / phase_velocities(ground, mode, fs)
            if not np.isfinite(slowness).any():
                continue
            kappa = np.real(wavenumbers(slowness, fs, q))
            phase = max(phase, float(np.nanmax(kappa / omega)))
            groups = _group_slowness(kappa, omega)
            if np.isfinite(groups).any():
                group = max(group, float(np.nanmax(groups)))
    return phase, group


def _group_slowness(kappa: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """d kappa / d omega along the last axis (s/m): central differences where both neighbours
    are known, one-sided where one is; NaN where kappa is, or both its neighbours are."""
    slope = np.diff(kappa, axis=-1) / np.diff(omega)
    ahead = np.full(kappa.shape, np.nan)
    behind = np.full(kappa.shape, np.nan)
    ahead[..., :-1] = slope
    behind[..., 1:] = slope
    known = np.isfinite(ahead), np.isfinite(behind)
    one = np.where(known[0], ahead, behind)
    return np.where(known[0] & known[1], (ahead + behind) / 2, one)


def _read(values: np.ndarray, at: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """values (paths, frequencies) on the uniform axis `axis`, read at `at` (paths, any): linearly,
    NaN outside the axis and where a neighbour is NaN."""
    position = (at - axis[0]) / (axis[1] - axis[0])
    inside = (position >= 0) & (position <= axis.size - 1)
    j = np.clip(np.floor(np.where(inside, position, 0.0)).astype(np.int64), 0, axis.size - 2)
    into = np.where(inside, position - j, 0.0)
    rows = np.arange(values.shape[0])[:, None]
    read = values[rows, j] * (1 - into) + values[rows, j + 1] * into
    return np.where(inside, read, np.nan)


def _emission_times(track: _Track) -> np.ndarray:
    """The times (s) the vehicle's emission is followed at, from its start to the record's end:
    at most _MOST_S apart, nearer where the vehicle nears a receiver."""
    end = track.n_samples / track.sampling_hz
    fine = np.linspace(track.t0, end, math.ceil((end - track.t0) / _FINE_S) + 1)
    step = np.full(fine.size, _MOST_S)
    if track.speed != 0:
        x, y = track.position(fine)
        receivers = np.sort(track.receiver_x)
        after = np.clip(np.searchsorted(receivers, x), 1, receivers.size - 1)
        along = np.minimum(np.abs(x - receivers[after - 1]), np.abs(x - receivers[after]))
        nearest = np.maximum(np.hypot(along, y), track.spacing / 2)
        speed = abs(track.speed)
        bend = np.sqrt(8 * _BEND * nearest / (track.kappa_max * speed**2))
        step = np.minimum(step, np.minimum(_MOVE * nearest / speed, bend))
    density = 1 / step
    count = np.concatenate(([0.0], np.cumsum((density[1:] + density[:-1]) / 2 * np.diff(fine))))
    return np.interp(np.linspace(0.0, count[-1], math.ceil(count[-1]) + 2), count, fine)


def _envelopes(track: _Track, emitted: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Each slice's complex envelope of the noise whose spectrum at the band's bins is `emitted`,
    at the times tau (times, slices): the slice's part of the noise is its real part times
    exp(2πi·f·tau), f the slice's frequency."""
    envelopes = np.zeros((tau.size, track.slices.size), dtype=np.complex128)
    for b, centre in enumerate(track.slices.tolist()):
        mine = track.bin_slice == b
        if not mine.any():
            continue
        turns = np.exp(2j * np.pi * np.outer(tau - track.t0, track.bin_hz[mine] - centre))
        envelopes[:, b] = turns @ emitted[mine]
    return envelopes * (2 / track.n_emitted) * np.exp(-2j * np.pi * track.slices * track.t0)


def _vehicle_waves(track: _Track, emitted: np.ndarray) -> np.ndarray:
    """The traces (receivers, samples) of the vehicle of `track` emitting the noise whose
    spectrum at its band's bins is `emitted`, unscaled: each mode's slices heard at each
    receiver (the module's physics)."""
    tau = _emission_times(track)
    envelopes = _envelopes(track, emitted, tau)
    x, y = track.position(tau)
    span = _changing(track.line, track.receiver_x)
    alongs = [_along(track.line, span, mode, track.grid, track.step_m) for mode in (0, 1)]
    t = np.arange(track.n_samples) / track.sampling_hz
    floor = track.spacing / 2
    out = np.zeros((track.receiver_x.size, track.n_samples))
    for i, receiver in enumerate(track.receiver_x.tolist()):
        dx = x - receiver
        d = np.hypot(dx, y)
        towards = dx * track.direction[0] + y * track.direction[1]
        rate = np.where(d > 0, track.speed * towards / np.where(d > 0, d, 1.0), 0.0)
        for strength, along in zip((1.0, M1_STRENGTH), alongs, strict=True):
            slowness = along.mean(x, np.full(tau.size, receiver))
            if np.isfinite(slowness).any():
                heard = _heard(track, tau, envelopes, slowness, d, np.maximum(d, floor), rate, t)
                out[i] += strength * heard
    return out


def _heard(
    track: _Track,
    tau: np.ndarray,
    envelopes: np.ndarray,
    slowness: np.ndarray,
    d: np.ndarray,
    r: np.ndarray,
    rate: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    """One mode of the vehicle at one receiver, at the record's times t (s): emitted at the
    times tau (s) at the distances d (m) changing at the rate `rate` (m/s), along paths of the
    elastic slowness `slowness` (times, the track's grid), each slice's envelope `envelopes`
    (times, slices) heard after its group delay at the frequency its Doppler shift makes it,
    with the mode's Green's function there (its amplitude at the distances r, d floored) and the
    compression of time."""
    omega = 2 * np.pi * track.grid
    weights = mode_weights(slowness, track.grid)
    kappa = np.real(wavenumbers(slowness, track.grid, track.q))
    group = _group_slowness(kappa, omega)
    emitted = 2 * np.pi * track.slices
    received = np.broadcast_to(emitted, (tau.size, emitted.size)).copy()
    for _ in range(_NEWTON):  # 2πf' = 2πf - Re k(f')·dr/dt
        doppler = received - emitted + _read(kappa, received, omega) * rate[:, None]
        received = received - doppler / (1 + _read(group, received, omega) * rate[:, None])
    there = (
        _read(slowness, received, omega),
        _read(group, received, omega),
        _read(weights, received, omega),
    )
    ok = np.isfinite(there[0]) & np.isfinite(there[1]) & np.isfinite(received) & (there[2] > 0)
    k = np.zeros(ok.shape, dtype=np.complex128)
    k[ok] = wavenumbers(there[0][ok], received[ok] / (2 * np.pi), track.q)
    wave = np.zeros(ok.shape, dtype=np.complex128)
    wave[ok] = there[2][ok] * green(k[ok], np.broadcast_to(r[:, None], ok.shape)[ok])
    trace = np.zeros(t.size)
    for b in range(emitted.size):
        valid = ok[:, b]
        if not valid.any():
            continue
        # Where the mode is missing, the delay and the phase are carried over from where it is:
        # it adds nothing there, and the times stay in order.
        delay = np.interp(tau, tau[valid], (there[1][:, b] * d)[valid])
        bent = (received[:, b] * there[1][:, b] - k[:, b].real) * d
        phase = np.interp(tau, tau[valid], bent[valid]) + emitted[b] * tau
        arrival = tau + delay
        # A path's average can change faster than the motion lets a travel time change (by the
        # eikonal equation, at most the slowness where the vehicle is times its speed), most
        # where the ground changes along the line: later noise would then arrive before earlier.
        # Only the noise no later noise overtakes is heard, compressed no more than the motion
        # alone can.
        kept = np.concatenate(([True], arrival[1:] > np.maximum.accumulate(arrival)[:-1]))
        # The stationary phase's amplitude, 1 / sqrt|det| of its phase's Hessian: the geometric
        # mean of the time's compression along the arrivals (which the group delay's change with
        # the Doppler shift bends) and of the motion's own, 1 / (1 + S·dr/dt).
        warped = np.minimum(np.gradient(tau[kept], arrival[kept]), track.compression)
        moving = 1 / (1 + np.interp(tau, tau[valid], there[1][valid, b]) * rate)
        amplitude = wave[:, b] * np.exp(1j * k[:, b].real * r) * envelopes[:, b]
        amplitude = np.sqrt(warped * moving[kept]) * np.where(valid, amplitude, 0.0)[kept]
        heard = np.interp(t, arrival[kept], amplitude)
        trace += np.real(heard * np.exp(1j * np.interp(t, arrival[kept], phase[kept])))
    return trace


def _still_rms(track: _Track, emitted: np.ndarray) -> float:
    """The RMS of the noise whose spectrum at the band's bins is `emitted` heard at the receiver
    nearest the track's closest point to the line's middle, from the vehicle held still there
    (each slice through the modes at its frequency, as the vehicle's)."""
    x, y = track.closest
    nearest = int(np.argmin(np.hypot(track.receiver_x - x, y)))
    receiver = float(track.receiver_x[nearest])
    r = np.array([[max(math.hypot(receiver - x, y), track.spacing / 2)]])
    at = np.searchsorted(track.grid, track.slices)
    heard = np.zeros(track.slices.size, dtype=np.complex128)
    for strength, mode in ((1.0, 0), (M1_STRENGTH, 1)):
        span = _changing(track.line, track.receiver_x)
        along = _along(track.line, span, mode, track.grid, track.step_m)
        slowness = along.mean(np.array([x]), np.array([receiver]))
        heard += strength * _waves(slowness, track.grid, track.q, r)[0, at]
    power = np.abs(emitted * heard[track.bin_slice]) ** 2
    return math.sqrt(2 * float(np.sum(power))) / track.n_emitted
