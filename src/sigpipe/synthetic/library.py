"""The synthetic library: the fixed set of 260 lines every step of the adaptive workflow is scored
on (`library`), and 12 of them light enough for fast tests (`smoke`). Every value is drawn from one
numpy Generator seeded 2026, spec after spec in a fixed order, and kept as a plain Python value, so
`library() == library()` and a spec can key a set or a cache.

The set: 180 active lines, then 40 passive-active ones (the same shots, processed otherwise), then
40 passive ones. Each mode's lines take the families in turn, seven lines a lateral kind, the kinds
in the cycle _KINDS (varying, fault, channel, unchanged, varying, fault, channel, varying): every
mode holds the 28 (family, kind) cases in its first 28 lines, and 35 lines of the 260 (about one in
eight) are unchanged. A spec's other values are drawn in the order below, in the plan's ranges and,
where the plan gives none, in realistic ones within the modules' limits:

- Geometry: receivers 24, 48, 72 or 96; spacing 0.5, 1, 1.5, 2, 3 or 5 m (the spacings lines.py's
  lattice is exact for); sampling 500, 1000 or 2000 Hz, a passive line's 500 or 1000 (its band ends
  by 60 Hz, and a 2 kHz record holds twice the samples for nothing); duration 1 to 4 s for shots,
  at least the time waves of 100 m/s take to cross the receivers' span where 4 s allows, and 60 to
  300 s, in tens, for a passive line.
- Shots (not on a passive line): interior shots every 1, 2, 3, 4, 6 or 8 receivers
  (`shots_every`, besides the two end shots), between receivers on half the lines (half a
  spacing off them, as P2's) and at them on the others; a wavelet of fmin 2 to 10 Hz and fmax 40
  to 66.6 Hz, so that its top edge ends inside GRID (Wavelet.top_hz: the modes are known up to
  120 Hz, and a wavelet reaching past it loses its top in the surface waves, which then start
  before their arrival, by a sixth of their peak on the nearest traces at 120 Hz: see shots);
  M0 at strength 1 over all of GRID (1 to 120 Hz), so that the wavelet alone shapes its spectrum
  (over the wavelet's band its edges would apply twice); M1 and M2, each absent on one line in
  four and else 0 to 1.2 times M0's over a high band of the wavelet's (M1 from 15 to 50 % of fmax
  up to 60 to 100 %, M2 from 30 to 60 % up to 70 to 100 %; no mode above M2, the most the modes'
  cache holds for the longest line); direct P 0.05 to 0.8; head waves 0 to 0.6, reflections 0 to
  0.2 and the air wave 0 to 0.5, each absent on one line in four; Q log-uniform from 10 to 60
  (rounded to 0.1); a trigger error on one line in three, half of them constant (1 to 20 ms) and
  half varying (the least 1 to 10 ms, the most 5 ms or more above it, up to 20 ms). A passive
  line's content is M0 alone, its Q log-uniform from 30 to 60, and its wavelet a nominal one: it
  holds no shot, and its field's sources excite M0 and M1 (passive.M1_STRENGTH) whatever its
  content says, which gives the field its Q only.
- Noise: SNR 10, 20 or 40 dB; 0 to 3 bursts and 0 to 3 spikes; traffic on one line in four, 0.5
  to 3 levels; 0 to 3 bad traces, each of a random kind at a receiver of its own; white noise on
  two lines in three and, on one in three, noise limited to a band like machinery's or wind's (a
  low edge of 1 to 20 Hz, 5 to 40 Hz wide). The bands are drawn last of all, after the 260 specs,
  so that adding them moved no other value of a set whose draws had been timed.
- A water table on one line in four, 1 to 10 m down.
- A passive line's field: 50 to 400 sources spread over 30° to 360°, around a direction that
  covers the line's axis (a spread under 180° is centred within 0.4 of its spread of 0° or 180°,
  a wider one covers one of them whichever way it points: otherwise its correlations show
  c / cos θ, not M0); the nearest 1 to 2 times the line's length out (at least 100 m), the
  farthest 2 to 4 times as far as that; a band from 1 to 5 Hz up to 20 to 60 Hz.
- The spec's own seed.

Cost: a line takes from a fraction of a second to about three minutes to make, four lines at a
time on 12 cores, each scanning its curves on all of them (modes.THREADS): the heaviest 196 s
(line 50, the one past three minutes), the median line 8.1 s, the 260 lines 18 minutes; at most
2.5 GB. `_estimated_s` models it, to keep lines near three minutes and to pick `smoke`'s: the
lightest that cover every family, lateral kind, mode,
traffic and shot placement, among the lines at least 40 m long (an array of 11.5 m, the shortest,
resolves no ridge below about 20 Hz)."""

import math
from dataclasses import replace

import numpy as np

from sigpipe.synthetic.grounds import Family, Lateral
from sigpipe.synthetic.lines import BAD_KINDS, LineSpec, Mode, path_step
from sigpipe.synthetic.modes import GRID
from sigpipe.synthetic.passive import NoiseField
from sigpipe.synthetic.shots import ShotContent, Wavelet

_SEED = 2026
# The modes of the lines in the order they are drawn, and how many lines of each.
_MODES: tuple[tuple[Mode, int], ...] = (
    ("active", 180),
    ("passive-active", 40),
    ("passive", 40),
)
# Each mode's lines take the families in turn, seven lines a kind, the kinds in this cycle: the
# 28 (family, kind) cases in its first 28 lines, then the varying kinds again, a line in eight
# unchanged.
_KINDS = (
    Lateral.VARYING,
    Lateral.FAULT,
    Lateral.CHANNEL,
    Lateral.NONE,
    Lateral.VARYING,
    Lateral.FAULT,
    Lateral.CHANNEL,
    Lateral.VARYING,
)
_SMOKE = 12
# smoke() takes its lines from those at least this long (m): an array of 11.5 m, the shortest of
# the library, resolves no ridge below about 20 Hz, so it could not show the physics.
_SMOKE_MIN_SPAN_M = 40.0

# Geometry.
_RECEIVERS = (24, 48, 72, 96)
_SPACINGS_M = (0.5, 1.0, 1.5, 2.0, 3.0, 5.0)
_SAMPLING_HZ = (500.0, 1000.0, 2000.0)
_PASSIVE_SAMPLING_HZ = (500.0, 1000.0)
_SHOT_S = (1.0, 4.0)
_PASSIVE_S = (60.0, 300.0)
# The slowest surface waves (m/s) a shot's record is long enough for the span to cross.
_SLOWEST_MPS = 100.0

# Shots: every so many spacings (shots_every), between receivers on _BETWEEN of the lines, the
# quality factor's range on shot lines and on passive lines (log-uniform), the wavelet's band
# (Hz), the share of the lines each of M1, M2, the head waves, the reflections and the air wave is
# absent from, and the strengths of M1 and M2 (the most, relative to M0's) and of the arrivals
# (relative to M0's peak). M1's and M2's bands are drawn as shares of the wavelet's fmax: their
# low edge, then their high.
_SHOTS_EVERY = (1, 2, 3, 4, 6, 8)
_BETWEEN = 0.5
_Q = (10.0, 60.0)
_PASSIVE_Q = (30.0, 60.0)
_FMIN_HZ = (2.0, 10.0)
_FMAX_HZ = (40.0, 66.6)  # its top edge ends by 1.8 times fmax: inside GRID
_ABSENT = 0.25
_HIGHER_MAX = 1.2
_HIGHER_BANDS = (((0.15, 0.5), (0.6, 1.0)), ((0.3, 0.6), (0.7, 1.0)))
_DIRECT_P = (0.05, 0.8)
_HEAD_WAVES = (0.0, 0.6)
_REFLECTIONS = (0.0, 0.2)
_AIR_WAVE = (0.0, 0.5)
# The trigger errors (s): the share of the shot lines having one, the share of those constant, the
# range a constant one and the first of a varying one are drawn in, and the least a varying one
# adds.
_TRIGGER = 1 / 3
_CONSTANT = 0.5
_TRIGGER_S = (0.001, 0.020)
_VARYING_FIRST_S = (0.001, 0.010)
_VARYING_MORE_S = 0.005

# Noise: the SNRs (dB), the most bursts, spikes and bad traces, the share of the lines with
# traffic and its strength (levels), the share with a water table and its depth (m), the share
# with band-limited noise, its low edge (Hz) and its width (Hz).
_SNR_DB = (10.0, 20.0, 40.0)
_MOST = 3
_MOVING = 0.25
_TRAFFIC = (0.5, 3.0)
_WATER = 0.25
_WATER_M = (1.0, 10.0)
_BANDED = 1 / 3
_BAND_LOW_HZ = (1.0, 20.0)
_BAND_WIDTH_HZ = (5.0, 40.0)

# A passive line's field: the sources, the spread (degrees), the share of it (0.4) that its
# direction may lie off the axis, where its nearest source lies (times the line's length, and at
# least _NEAREST_MIN_M) and its farthest (times the nearest), and its band's edges (Hz).
_SOURCES = (50, 400)
_SPREAD_DEG = (30.0, 360.0)
_OFF_AXIS = 0.4
_NEAREST = (1.0, 2.0)
_NEAREST_MIN_M = 100.0
_FARTHEST = (2.0, 4.0)
_LOW_HZ = (1.0, 5.0)
_HIGH_HZ = (20.0, 60.0)
# M0's excitation: strength 1 over every frequency of GRID, so the wavelet alone shapes its spectrum
# (a band as wide as the wavelet's would make its edges apply twice).
_M0: tuple[int, float, float, float] = (0, 1.0, float(GRID[0]), float(GRID[-1]))
# A passive line's content is M0 alone, and its wavelet a nominal one that no shot uses (a
# LineSpec has one): its field's sources excite M0 and M1 whatever its content says.
_PASSIVE_WAVELET = Wavelet(5.0, 80.0)

# What a line costs to make, in seconds (about): a fit, on the logarithm of the times, to the
# times `make_line` took on the library's 260 lines, on one core, four lines at a time, before the
# core scanned every period (see _estimated_s); kept, so that the smoke set and the library's
# guard stay as pinned.
_HANKEL_S = 4.8e-7  # a shot's mode at one receiver and one frequency of its record
_CURVE_S = 3.5e-6  # a mode's curve of one ground at one frequency of a shot's record
_VEHICLE_S = 7.3e-3  # a vehicle, per receiver and second of the record it is made over
_FIELD_S = 1.2e-7  # a field's source at one receiver and one frequency bin of its band
# A shot's record is padded (shots.py) for waves a tenth as slow as the line's slowest Vs, about
# 100 m/s, to cross the farthest shot's distance, and holds the wavelet's tail (about 2 s) too; its
# frequencies fill GRID's span (1 to 120 Hz) as finely as its length says.
_PADDED_MPS = 10.0
_TAIL_S = 2.0
_FREQUENCIES_HZ = 119
# lines.py's: a vehicle is made over at most 20 s, and passes during at most 3 of a line's shots.
_VEHICLE_WINDOW_S = 20.0
_TRAFFIC_RECORDS = 3


def library() -> tuple[LineSpec, ...]:
    """The 260 specs of the library (180 active, 40 passive-active, 40 passive), the same every
    time: the module says how each is drawn."""
    rng = np.random.default_rng(_SEED)
    families = tuple(Family)
    specs: list[LineSpec] = []
    for mode, count in _MODES:
        for i in range(count):
            family = families[i % len(families)]
            lateral = _KINDS[i // len(families) % len(_KINDS)]
            specs.append(_draw(mode, family, lateral, rng))
    return tuple(replace(spec, noise_band_hz=_noise_band(rng)) for spec in specs)


def smoke() -> tuple[LineSpec, ...]:
    """12 specs of `library()`, in its order: the lightest to make (by `_estimated_s`) that
    together cover every family, lateral kind and mode, traffic, and shots at and between
    receivers, among the lines at least _SMOKE_MIN_SPAN_M (40 m) long: an array of 11.5 m, the
    shortest, resolves no ridge below about 20 Hz. From the lightest on, each spec that adds one
    not yet covered is taken, and the lightest of the rest fill up the 12 (the pinned set's own
    take 12 or fewer; more would all be kept)."""
    specs = library()
    long_enough = [s for s in specs if (s.receivers - 1) * s.spacing_m >= _SMOKE_MIN_SPAN_M]
    lightest = sorted(long_enough, key=_estimated_s)
    covered: set[tuple[str, str]] = set()
    chosen: list[LineSpec] = []
    for spec in lightest:
        traits = {
            ("family", spec.family.value),
            ("lateral", spec.lateral.value),
            ("mode", spec.mode),
        }
        if spec.moving_source > 0:
            traits.add(("traffic", "heard"))
        if spec.mode != "passive":
            traits.add(("shots", "between" if spec.shots_between else "at receivers"))
        if not traits <= covered:
            chosen.append(spec)
            covered |= traits
    rest = [spec for spec in lightest if spec not in chosen]
    chosen += rest[: max(0, _SMOKE - len(chosen))]
    return tuple(spec for spec in specs if spec in chosen)


def _pick[T](rng: np.random.Generator, values: tuple[T, ...]) -> T:
    return values[int(rng.integers(len(values)))]


def _uniform(rng: np.random.Generator, bounds: tuple[float, float], digits: int) -> float:
    """A draw in `bounds`, rounded to `digits` decimals (a negative number: to tens, hundreds)."""
    return round(float(rng.uniform(*bounds)), digits)


def _log_uniform(rng: np.random.Generator, bounds: tuple[float, float]) -> float:
    """A draw log-uniform in `bounds`, rounded to 0.1."""
    return round(math.exp(float(rng.uniform(math.log(bounds[0]), math.log(bounds[1])))), 1)


def _sometimes(rng: np.random.Generator, bounds: tuple[float, float]) -> float:
    """A strength drawn in `bounds`, or 0 (absent) on _ABSENT of the lines."""
    return 0.0 if rng.random() < _ABSENT else _uniform(rng, bounds, 2)


def _draw(mode: Mode, family: Family, lateral: Lateral, rng: np.random.Generator) -> LineSpec:
    passive = mode == "passive"
    receivers = _pick(rng, _RECEIVERS)
    spacing = _pick(rng, _SPACINGS_M)
    sampling = _pick(rng, _PASSIVE_SAMPLING_HZ if passive else _SAMPLING_HZ)
    span = (receivers - 1) * spacing
    if passive:
        duration = _uniform(rng, _PASSIVE_S, -1)
        shots_every, between, wavelet, trigger = None, False, _PASSIVE_WAVELET, (0.0, 0.0)
        content = ShotContent((_M0,), 0.0, 0.0, 0.0, 0.0, _log_uniform(rng, _PASSIVE_Q))
    else:
        crossing = math.ceil(span / _SLOWEST_MPS * 10) / 10
        duration = min(_SHOT_S[1], max(_uniform(rng, _SHOT_S, 1), crossing))
        shots_every = _pick(rng, _SHOTS_EVERY)
        between = bool(rng.random() < _BETWEEN)
        wavelet = Wavelet(_uniform(rng, _FMIN_HZ, 1), _uniform(rng, _FMAX_HZ, 1))
        content = _content(rng, wavelet)
        trigger = _trigger(rng)
    snr = _pick(rng, _SNR_DB)
    bursts = int(rng.integers(_MOST + 1))
    spikes = int(rng.integers(_MOST + 1))
    moving = _uniform(rng, _TRAFFIC, 1) if rng.random() < _MOVING else 0.0
    where = rng.choice(receivers, int(rng.integers(_MOST + 1)), replace=False).tolist()
    bad = tuple((_pick(rng, BAD_KINDS), int(receiver)) for receiver in where)
    water = _uniform(rng, _WATER_M, 1) if rng.random() < _WATER else None
    field = _field(rng, span) if passive else None
    return LineSpec(
        mode=mode,
        family=family,
        lateral=lateral,
        water_table_m=water,
        receivers=receivers,
        spacing_m=spacing,
        sampling_hz=sampling,
        duration_s=duration,
        shots_every=shots_every,
        content=content,
        wavelet=wavelet,
        noise_snr_db=snr,
        bursts=bursts,
        spikes=spikes,
        moving_source=moving,
        bad_traces=bad,
        trigger_error_s=trigger,
        field=field,
        seed=int(rng.integers(2**31)),
        shots_between=between,
    )


def _noise_band(rng: np.random.Generator) -> tuple[float, float] | None:
    """None (white noise), or on _BANDED of the lines the band (Hz) of noise like machinery's or
    wind's."""
    if rng.random() >= _BANDED:
        return None
    low = _uniform(rng, _BAND_LOW_HZ, 1)
    return (low, round(low + _uniform(rng, _BAND_WIDTH_HZ, 1), 1))


def _content(rng: np.random.Generator, wavelet: Wavelet) -> ShotContent:
    """M0 over all of GRID, M1 and M2 over high bands of the wavelet's, the body waves and the air
    wave, and Q. M1's and M2's strengths and bands are drawn for every line, absent or not (a
    strength of 0 leaves the mode out); M0's is not drawn."""
    excitation = [_M0]
    for mode, (low, high) in enumerate(_HIGHER_BANDS, start=1):
        strength = _sometimes(rng, (0.0, _HIGHER_MAX))
        band = (
            _uniform(rng, (low[0] * wavelet.fmax, low[1] * wavelet.fmax), 1),
            _uniform(rng, (high[0] * wavelet.fmax, high[1] * wavelet.fmax), 1),
        )
        if strength > 0:
            excitation.append((mode, strength, *band))
    return ShotContent(
        tuple(excitation),
        direct_p=_uniform(rng, _DIRECT_P, 2),
        head_waves=_sometimes(rng, _HEAD_WAVES),
        reflections=_sometimes(rng, _REFLECTIONS),
        air_wave=_sometimes(rng, _AIR_WAVE),
        q=_log_uniform(rng, _Q),
    )


def _trigger(rng: np.random.Generator) -> tuple[float, float]:
    """A shot line's trigger errors (s): none, constant or varying from shot to shot."""
    if rng.random() >= _TRIGGER:
        return (0.0, 0.0)
    if rng.random() < _CONSTANT:
        error = _uniform(rng, _TRIGGER_S, 4)
        return (error, error)
    first = _uniform(rng, _VARYING_FIRST_S, 4)
    return (first, _uniform(rng, (first + _VARYING_MORE_S, _TRIGGER_S[1]), 4))


def _field(rng: np.random.Generator, span: float) -> NoiseField:
    """A passive line's noise field, covering the line's axis (the module says how)."""
    low = _uniform(rng, _LOW_HZ, 1)
    high = _uniform(rng, _HIGH_HZ, 1)
    spread = _uniform(rng, _SPREAD_DEG, 0)
    axis = _pick(rng, (0.0, 180.0))
    if spread < 180.0:
        azimuth = axis + _uniform(rng, (-_OFF_AXIS * spread, _OFF_AXIS * spread), 0)
    else:
        azimuth = _uniform(rng, (0.0, 360.0), 0)
    nearest = max(_NEAREST_MIN_M, float(math.ceil(float(rng.uniform(*_NEAREST)) * span)))
    farthest = float(math.ceil(nearest * float(rng.uniform(*_FARTHEST))))
    sources = int(rng.integers(_SOURCES[0], _SOURCES[1] + 1))
    return NoiseField(sources, (nearest, farthest), spread, azimuth % 360.0, (low, high))


def _shots(spec: LineSpec) -> int:
    """The shots of a shot line: the two end shots and the interior ones (lines.py places them:
    at receivers every shots_every receivers, or between them in every shots_every-th gap)."""
    every = spec.shots_every
    if every is None:
        return 2
    return 2 + len(range(every - 1 if spec.shots_between else every, spec.receivers - 1, every))


def _estimated_s(spec: LineSpec) -> float:
    """About how many seconds `make_line(spec)` takes, four lines at a time. Fitted before the core
    scanned every period, it now runs short: by 1.5 times on the median shot line and 1.2 on the
    median passive one, 77 % of the lines within a factor 2, by up to 2.1 times on the heaviest
    lines (it leaves out the FFTs of their long records, and the curves their traffic pushes out
    of the modes' cache), and by up to 9 times on lines whose ground is drawn again many times
    (thin layers with a fault or a channel).

    A passive line costs its sources at each receiver and frequency bin of its band. A shot line
    costs each shot's modes at each receiver and frequency of its padded record, and the curves
    of the grounds along it at those frequencies (every point of a varying line's lattice is
    another ground, an unchanged line has one), and either costs its vehicles."""
    window = min(spec.duration_s, _VEHICLE_WINDOW_S)
    if spec.field is not None:
        low, high = spec.field.band
        field = _FIELD_S * (high - low) * spec.duration_s * spec.field.sources * spec.receivers
        return field + (_VEHICLE_S * spec.receivers * window if spec.moving_source > 0 else 0.0)
    shots = _shots(spec)
    vehicles = min(shots, _TRAFFIC_RECORDS) if spec.moving_source > 0 else 0
    span = (spec.receivers - 1) * spec.spacing_m
    step = path_step(spec.spacing_m, spec.shots_between)  # lines.py's lattice
    grounds = 1 if spec.lateral is Lateral.NONE else span / step + 3
    reach = span + 7 * spec.spacing_m  # the end shots stand 1 to 10 spacings out: 7 for the farther
    frequencies = _FREQUENCIES_HZ * (spec.duration_s + reach / _PADDED_MPS + _TAIL_S)
    modes = len({mode for mode, *_ in spec.content.excitation})
    curves = _CURVE_S * grounds * modes * frequencies
    shots_s = _HANKEL_S * shots * spec.receivers * modes * frequencies
    return shots_s + curves + _VEHICLE_S * vehicles * spec.receivers * window
