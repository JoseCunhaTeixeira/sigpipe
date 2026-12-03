"""The synthetic lines: a whole line made from a LineSpec (its ground, its shots or its ambient
noise, the noise and the bad traces on its records), its truth, and the profile PAC and PACo read
it from. Every draw comes from one numpy Generator seeded with the spec's seed, in a fixed order
(the ground, the bad traces, the end shots, the shots' times, the shots that hear traffic, then
each record's field, traffic, white noise, bursts and spikes), so a spec gives the same arrays to
the last bit.

Geometry (x in m along a straight line, z = 0):
- The receivers stand at 0, spacing, 2·spacing, ...; the ground is drawn over their span, and
  beyond it is the line's end's.
- An active or passive-active line is a set of shots, records `<n>.mseed` (n from 1 in the order
  of the shots' x, zero-padded to the count's width, `01.mseed` to `97.mseed` for 97 shots, so
  that their names sort as the shots do): one past each end, 1 to 10 spacings out (drawn per end),
  and, with `shots_every`, the interior shots. At receivers (the default), the end shots stand a
  whole number of spacings out and the interior shots at each receiver shots_every,
  2·shots_every, ... inside the line (a receiver at the source has its distance floored at half
  a spacing). Between receivers (`shots_between`), every shot stands half a spacing off them: the
  end shots k - 1/2 spacings out, and the interior shots in each gap before a receiver
  shots_every, 2·shots_every, ... (every gap with shots_every 1).
  Passive-active lines are the same shots, processed otherwise. Each shot's trigger error is
  drawn uniformly in `trigger_error_s`.
- A passive line is one record, `1.mseed`, of `duration_s` of the noise field.
- Shots and receivers stand on a lattice (path_step: the spacing, or half of it where shots
  stand between receivers, cut into the fewest equal steps of a metre or less), and a path's
  slowness is its integral of 1/c over its length, 1/c the ground's at the lattice's points and
  linear between them (modes.path_slowness), in the shots, the noise field, the vehicle and the
  truth's M0 alike: travel times add up along the line, and however gradually the ground
  changes, a line's paths cross the grounds of its lattice only. The ground is drawn with M0 on
  GRID at every point of that lattice (the line's end too). The shots are padded alike (the
  line's `reach_m`), so that their frequencies are the same and the modes' curves are computed
  once for the line; and they are all made before anything is added to them, the traffic's
  curves pushing theirs out of the modes' cache.

What a record holds:
1. Its signal: a shot's traces (surface and body waves), or the noise field's (RMS 1). The level
   all noise is relative to is the signal's: for a shot, the median trace's RMS of its surface
   waves within their window; for a passive record, 1.
2. What is added, independently in each record: traffic, noise at `noise_snr_db` under the level,
   `bursts` bursts (3 levels, 32 samples) and `spikes` spikes (10 levels, one sample), each on 2
   to 5 neighbouring traces. The noise is white, flat to the Nyquist frequency (instrument
   noise), or, with `noise_band_hz`, flat inside that band and none outside it (machinery, wind),
   at the same power: the SNR is the one of the noise added, either way.
3. The bad traces: the same receivers with the same defect in every record, their parameters
   drawn once: ringing (a sine of 10 to 60 Hz, under 0.9 of the Nyquist frequency, of 0.3 to 1
   times the trace's peak), reversed polarity, clipping (at 0.1 to 0.5 of the trace's peak) and
   dead, applied in that order, so that clipping and dead come last.

Traffic (`moving_source`: its strength in levels, 0: none) is a vehicle (passive's) in a passive
line's record, and in at most 3 of a line's shots, drawn at random (a vehicle passes during some
shots, not all, and costs seconds each); Truth.traffic names them. Its speed is drawn in 5 to
25 m/s (halved while the ground's waves refuse it), its heading among along the line either way
and across it either way, its closest point to the line's middle 2 to 20 m off the line for a
track along it and 0 to half the receivers' span from the middle for a track across it, its pass
0.25 to 0.75 of the way through the record. A record longer than _VEHICLE_WINDOW_S has its
vehicle made over a window of that length at a drawn place and added under a Tukey taper: a
vehicle costs time and memory as its record is long.

The truth (Truth) is the ground's: M0 under any span, the true ground under any position and, for
each shot, its windows, arrivals, time and the surface and body waves it was made of; and which
records hear traffic. A passive line has no shots; its truth is the ground's M0, which its field's
correlations show where the field covers the line's axis (see passive.NoiseField)."""

import math
from dataclasses import dataclass, replace
from numbers import Integral
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from obspy import Stream, Trace, UTCDateTime
from scipy.signal.windows import tukey

from sigpipe.masw.profiles import RECEIVER_POSITIONS_FILE, SOURCE_POSITIONS_FILE
from sigpipe.synthetic.grounds import (
    MIN_LINE_M,
    Family,
    Ground,
    Lateral,
    LineGround,
    draw_line_ground,
)
from sigpipe.synthetic.modes import path_slowness
from sigpipe.synthetic.noise import add_bursts, add_white, clipped, dead, reversed_polarity, ringing
from sigpipe.synthetic.passive import NoiseField, synthesize_passive, synthesize_vehicle
from sigpipe.synthetic.shots import (
    ShotContent,
    ShotTruth,
    Wavelet,
    attenuated_velocities,
    shifted_frequencies,
    synthesize_shot,
)

Mode = Literal["active", "passive-active", "passive"]
_MODES: tuple[Mode, ...] = ("active", "passive-active", "passive")
# The kinds of bad trace, in the order they are applied.
BAD_KINDS = ("ringing", "reversed", "clipped", "dead")

# The end shots stand this many whole spacings (the least and the most) past the receivers' ends.
_END_SHOT_SPACINGS = (1, 10)
# A spike's strength, in levels: a burst's is add_bursts' own (3).
_SPIKE_STRENGTH = 10.0
# The parameters a bad trace draws: the share of its peak a clipped trace is cut at, a ringing
# trace's frequency (Hz, within 0.9 of the Nyquist frequency) and its amplitude in its peak.
_CLIP_FRACTION = (0.1, 0.5)
_RING_HZ = (10.0, 60.0)
_RING_STRENGTH = (0.3, 1.0)
_NYQUIST_SHARE = 0.9
# What a vehicle draws: its speed (m/s), its heading (degrees: along the line either way, across
# it either way), the distance of its closest point to the line's middle (m: off the line for a
# track along it), and when it passes, as a share of the record (or its window).
_SPEED_MPS = (5.0, 25.0)
_HEADINGS_DEG = (0.0, 90.0, 180.0, 270.0)
_ALONG_OFFSET_M = (2.0, 20.0)
_PASS_SHARE = (0.25, 0.75)
# A record longer (s) has its vehicle made over a window this long; a refused speed is halved at
# most _HALVINGS times; a vehicle passes during at most _TRAFFIC_RECORDS of a line's shots.
_VEHICLE_WINDOW_S = 20.0
_HALVINGS = 8
_TRAFFIC_RECORDS = 3
# The Tukey taper of a vehicle's window: the share of the window it fades over.
_TAPER = 0.5


@dataclass(frozen=True, slots=True)
class LineSpec:
    """What a line is made from; a value, which can key a set or a cache.

    - mode: "active" (shots), "passive-active" (the same shots, processed as passive) or
      "passive" (the noise field's one record). `field` is given if and only if it is passive.
    - family, lateral, water_table_m: the ground along the line (grounds.draw_line_ground), the
      water table m down under all of it (None: dry).
    - receivers, spacing_m, sampling_hz, duration_s: the receivers (2 or more, over at least
      MIN_LINE_M), their spacing (m), the records' sampling rate and length.
    - shots_every: interior shots every so many receivers (None: the two end shots only).
    - content, wavelet: what each shot holds and its source wavelet; content.q is the quality
      factor of passive records and of the truth's M0 as well.
    - noise_snr_db, bursts, spikes, moving_source: the noise of each record (see the module).
    - noise_band_hz: None for white noise, or (low, high) Hz for noise limited to that band (with
      a default: a spec made without it has white noise).
    - shots_between: False for shots at receivers, True for every shot half a spacing off them,
      the end shots included (with a default).
    - clean: True for a line's clean twin (`clean_twin`): its ground and shots without what the
      line adds to its waves (the last field, with a default).
    - bad_traces: (kind, receiver) of each bad trace; kinds are BAD_KINDS.
    - trigger_error_s: (least, most) of the range a shot's time is drawn in (0, 0: none; the two
      equal: a constant error).
    - field: the passive line's noise sources.
    - seed: the generator's seed.

    A spec that makes no line raises ValueError: a field missing from a passive line or given to
    another; a count (receivers, shots_every, bursts, spikes, seed) that is not a whole number in
    range; a spacing, sampling rate or duration that is not finite and positive, or a line under
    MIN_LINE_M; a bad trace of an unknown kind or at a receiver the line lacks; a trigger range
    that is not 0 <= least <= most < duration_s; a water table above the surface; a noise band
    that is not finite with 0 < low < high under the Nyquist frequency."""

    mode: Mode
    family: Family
    lateral: Lateral
    water_table_m: float | None
    receivers: int
    spacing_m: float
    sampling_hz: float
    duration_s: float
    shots_every: int | None
    content: ShotContent
    wavelet: Wavelet
    noise_snr_db: float
    bursts: int
    spikes: int
    moving_source: float
    bad_traces: tuple[tuple[str, int], ...]
    trigger_error_s: tuple[float, float]
    field: NoiseField | None
    seed: int
    noise_band_hz: tuple[float, float] | None = None
    shots_between: bool = False
    clean: bool = False

    def __post_init__(self) -> None:
        _need(self.mode in _MODES, f"mode must be one of {', '.join(_MODES)}", self.mode)
        _need(
            (self.mode == "passive") == (self.field is not None),
            "A passive line needs a noise field `field`, and the other modes take none: mode "
            f"{self.mode!r}",
            self.field,
        )
        _count("receivers", self.receivers, 2)
        _need(_positive(self.spacing_m), "spacing_m must be finite and > 0", self.spacing_m)
        span = (self.receivers - 1) * self.spacing_m
        _need(
            span >= MIN_LINE_M,
            f"The receivers must span a line at least {MIN_LINE_M:g} m long (long enough to hold "
            "a change)",
            f"{span:g} m",
        )
        _need(_positive(self.sampling_hz), "sampling_hz must be finite and > 0", self.sampling_hz)
        _need(
            _positive(self.duration_s) and self.duration_s * self.sampling_hz >= 1,
            "duration_s must be finite and hold a sample at least",
            self.duration_s,
        )
        if self.shots_every is not None:
            _count("shots_every", self.shots_every, 1)
        _need(
            isinstance(self.shots_between, bool), "shots_between must be a bool", self.shots_between
        )
        _need(math.isfinite(self.noise_snr_db), "noise_snr_db must be finite", self.noise_snr_db)
        if self.noise_band_hz is not None:
            low, high = self.noise_band_hz
            _need(
                math.isfinite(low)
                and math.isfinite(high)
                and 0 < low < high < self.sampling_hz / 2,
                "noise_band_hz must be None or (low, high) Hz, finite, with 0 < low < high under "
                "the Nyquist frequency",
                self.noise_band_hz,
            )
        _count("bursts", self.bursts, 0)
        _count("spikes", self.spikes, 0)
        _need(
            math.isfinite(self.moving_source) and self.moving_source >= 0,
            "moving_source must be finite and >= 0",
            self.moving_source,
        )
        for kind, receiver in self.bad_traces:
            _need(
                kind in BAD_KINDS, f"A bad trace's kind must be one of {', '.join(BAD_KINDS)}", kind
            )
            _need(
                isinstance(receiver, Integral) and 0 <= receiver < self.receivers,
                f"A bad trace's receiver must be from 0 to {self.receivers - 1}",
                receiver,
            )
        least, most = self.trigger_error_s
        _need(
            math.isfinite(least) and math.isfinite(most) and 0 <= least <= most < self.duration_s,
            "trigger_error_s must be (least, most) with 0 <= least <= most within the record",
            self.trigger_error_s,
        )
        if self.water_table_m is not None:
            _need(
                self.water_table_m >= 0,
                "The water table's depth must be >= 0",
                self.water_table_m,
            )
        _count("seed", self.seed, 0)


def _need(ok: bool, what: str, got: object) -> None:
    if not ok:
        raise ValueError(f"{what}, got {got!r}")


def _positive(value: float) -> bool:
    return math.isfinite(value) and value > 0


def _count(name: str, value: object, least: int) -> None:
    _need(
        isinstance(value, Integral) and int(value) >= least,
        f"{name} must be an integer of {least} or more",
        value,
    )


@dataclass(frozen=True, slots=True, eq=False)  # its arrays have no == a dataclass could use
class Truth:
    """What is true of a line. `line_ground` is the ground along it (the water table in every
    ground `at` gives); `q` the quality factor of its waves; `step_m` the step (m) of the lattice
    the grounds along a path are taken at, the records' and the truth's; `shots` and
    `shot_times` each shot record's truth (surface windows, arrivals, the surface and body waves
    it was made of) and its time in the record after the trigger error (s), both empty on a
    passive line; `traffic` the records a vehicle passes during (none without traffic).

    A passive line's truth is the ground's M0, as an active line's is. Its field's correlations
    show it where the field covers the line's axis: a straight line of receivers measures a wave
    arriving at an angle θ from its axis at c / cos θ, so noise from beside it shows its apparent
    velocity, not M0: a passive line's field must cover its axis for this truth to hold. The
    methods of a shot refuse a passive line's record (it has no shots), and a record that is not
    the line's."""

    line_ground: LineGround
    q: float
    step_m: float
    shots: dict[str, ShotTruth]
    shot_times: dict[str, float]
    traffic: frozenset[str]

    def m0_under(self, first_x: float, last_x: float, fs: np.ndarray) -> np.ndarray:
        """The phase velocity (m/s) of M0 under the span from `first_x` to `last_x` (m along the
        line, either way round) at the frequencies `fs` (Hz, positive, increasing): that of the
        span's slowness (modes.path_slowness: its integral of 1/c over its length, as the records'
        paths are read) at the frequencies Q shifts them to (shots.shifted_frequencies),
        attenuated as the records' modes are (shots.attenuated_velocities): (fs /
        shots.Q_REFERENCE_HZ)^gamma times the elastic M0 there. NaN where the fundamental mode is
        missing: M0 is drawn to exist on modes.GRID (1 to 120 Hz) at every point of the line's
        lattice (`step_m` apart from its start, its end too), and is searched for elsewhere.

        It is computed at the frequencies asked. A passive line's records compute the modes on
        GRID's half hertz and interpolate between them: where M0 changes faster than that (two
        modes nearly meeting, on a stiff crust), the records' M0 is not this one between GRID's
        frequencies, over a little of a few lines' bands."""
        shifted = shifted_frequencies(fs, self.q)
        slowness = path_slowness(self.line_ground, first_x, last_x, 0, shifted, self.step_m)
        return attenuated_velocities(1.0 / slowness, fs, self.q)

    def vs_at(self, x: float) -> Ground:
        """The true ground (Vs, Vp, thickness, density) under position `x` (m along the line;
        beyond its ends, the end's)."""
        return self.line_ground.at(x)

    def shot(self, record: str) -> ShotTruth:
        """The truth of the shot that made `record`: its surface and body waves (the record's
        traces are their sum, before the noise), its surface windows and its arrivals."""
        if record in self.shots:
            return self.shots[record]
        if not self.shots:
            raise ValueError(
                "A passive line has no shots, so no truth of a shot's windows, arrivals or time "
                f"(asked for {record!r})"
            )
        raise ValueError(
            f"No record named {record!r}; the shots' records are {', '.join(self.shots)}"
        )

    def surface_window(self, record: str) -> np.ndarray:
        """Each trace's surface-wave window in `record` (receivers, 2: start and end, s within
        the record; NaN on a trace without surface waves)."""
        return self.shot(record).surface_window

    def arrivals(self, record: str) -> dict[str, np.ndarray]:
        """The onsets (s within `record`) at each receiver of each body wave and the air wave,
        named as shots.ShotTruth's."""
        return self.shot(record).arrivals

    def parts(self, record: str) -> tuple[np.ndarray, np.ndarray]:
        """The surface waves, and the body waves and air wave, of the shot that made `record`
        (receivers, samples each; read-only): `record` is their sum with what the line added to
        it (traffic, noise, bursts, spikes, the bad traces)."""
        shot = self.shot(record)
        return shot.surface, shot.body

    def shot_time(self, record: str) -> float:
        """The time (s) of `record`'s shot after the record's start: its trigger error."""
        self.shot(record)
        return self.shot_times[record]


@dataclass(frozen=True, slots=True, eq=False)  # its arrays have no == a dataclass could use
class SyntheticLine:
    """A line made from `spec`: the receivers' x (m), the records by file name (receivers,
    samples; float64), the shots' x (m) by record (empty for a passive line) and the truth.
    Its arrays are read-only."""

    spec: LineSpec
    receiver_x: np.ndarray
    records: dict[str, np.ndarray]
    sources: dict[str, float]
    truth: Truth

    def __post_init__(self) -> None:
        for array in (self.receiver_x, *self.records.values()):
            array.setflags(write=False)


@dataclass(frozen=True, slots=True)
class _Defect:
    """A bad trace: its kind and receiver, and what its kind draws (`fraction` of the peak a
    clipped trace is cut at; `hz` and `strength` of a ringing one)."""

    kind: str
    receiver: int
    fraction: float = 0.0
    hz: float = 0.0
    strength: float = 0.0


def make_line(spec: LineSpec) -> SyntheticLine:
    """The line `spec` describes (the module says how). ValueError where the physics refuses it
    (a wavelet over the Nyquist frequency, a field too far for its band, a vehicle no halving of
    its speed lets pass, a noise band holding no frequency of the records, M0 missing at a
    frequency of a shot's record along its paths)."""
    rng = np.random.default_rng(spec.seed)
    receiver_x = np.arange(spec.receivers) * spec.spacing_m
    step_m = path_step(spec.spacing_m, spec.shots_between)
    ground = draw_line_ground(
        spec.family,
        spec.lateral,
        float(receiver_x[-1]),
        rng,
        water_table_m=spec.water_table_m,
        step_m=step_m,
    )
    defects = _draw_defects(spec, rng)
    records: dict[str, np.ndarray] = {}
    sources: dict[str, float] = {}
    shots: dict[str, ShotTruth] = {}
    shot_times: dict[str, float] = {}
    traffic: set[str] = set()
    if spec.field is not None:  # a passive line: LineSpec has it a field if and only if
        # The field's record is handed over, not kept: the longest are as large as memory allows.
        field = synthesize_passive(
            ground,
            receiver_x,
            spec.sampling_hz,
            spec.duration_s,
            spec.field,
            rng,
            q=spec.content.q,
            step_m=step_m,
        )
        records["1.mseed"] = (
            field
            if spec.clean
            else _disturbed(
                field,
                1.0,
                spec,
                ground,
                receiver_x,
                defects,
                rng,
                with_traffic=spec.moving_source > 0,
                step_m=step_m,
            )
        )
        if spec.moving_source > 0 and not spec.clean:
            traffic.add("1.mseed")
    else:
        positions = _shot_positions(spec, rng)
        times = rng.uniform(*spec.trigger_error_s, len(positions)).tolist()
        if spec.clean:  # drawn all the same, so that the draws after them are the line's
            times = [0.0] * len(positions)
        reach = float(np.abs(receiver_x[:, None] - np.array(positions)[None, :]).max())
        # The shots first, then what is added to them: a vehicle's curves of the modes would push
        # the shots' out of the cache that keeps them for the line's shots to share.
        made = [
            synthesize_shot(
                ground,
                x,
                receiver_x,
                spec.sampling_hz,
                spec.duration_s,
                spec.wavelet,
                spec.content,
                shot_time,
                reach_m=reach,
                step_m=step_m,
            )
            for x, shot_time in zip(positions, times, strict=True)
        ]
        heard = _records_with_traffic(spec, len(positions), rng)
        width = len(str(len(positions)))  # the names sort as the shots do
        for i, (x, shot_time, (traces, truth)) in enumerate(
            zip(positions, times, made, strict=True)
        ):
            name = f"{i + 1:0{width}d}.mseed"
            if spec.clean:
                records[name] = traces
            else:
                level = _surface_level(truth, spec.sampling_hz)
                records[name] = _disturbed(
                    traces,
                    level,
                    spec,
                    ground,
                    receiver_x,
                    defects,
                    rng,
                    with_traffic=i in heard,
                    step_m=step_m,
                )
            sources[name], shots[name], shot_times[name] = x, truth, shot_time
            if i in heard and not spec.clean:
                traffic.add(name)
    truth = Truth(ground, spec.content.q, step_m, shots, shot_times, frozenset(traffic))
    return SyntheticLine(spec, receiver_x, records, sources, truth)


def clean_twin(spec: LineSpec) -> LineSpec:
    """`spec`'s clean twin: the same ground and shots (or noise field), drawn as the line draws
    them, without the white noise, bursts, spikes, traffic, bad traces and trigger errors the line
    adds to its waves. Its damping stays: it is the ground's."""
    return replace(spec, clean=True)


def write_profile(line: SyntheticLine, folder: Path) -> None:
    """Write `line` into `folder` (made if it does not exist) as sigpipe.masw.profiles reads a
    profile: each record as MiniSEED under its name (one trace a receiver, float32, from time 0),
    receiver_positions.yaml, and, for shots, source_positions.yaml (none for a passive line).
    z is 0 everywhere."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, xt in line.records.items():
        _write_record(folder / name, xt, line.spec.sampling_hz)
    receivers = [{"x": float(x), "z": 0.0} for x in line.receiver_x]
    (folder / RECEIVER_POSITIONS_FILE).write_text(yaml.safe_dump(receivers), encoding="utf-8")
    if line.sources:
        sources = {name: {"x": float(x), "z": 0.0} for name, x in line.sources.items()}
        (folder / SOURCE_POSITIONS_FILE).write_text(yaml.safe_dump(sources), encoding="utf-8")


def _write_record(path: Path, xt: np.ndarray, sampling_hz: float) -> None:
    traces = [
        Trace(
            data=row.astype(np.float32),
            header={
                "sampling_rate": sampling_hz,
                "starttime": UTCDateTime(0),
                "station": f"R{i:02d}",
            },
        )
        for i, row in enumerate(xt)
    ]
    Stream(traces).write(str(path), format="MSEED")


def path_step(spacing_m: float, between: bool) -> float:
    """The step (m) of the lattice the grounds along a path are taken at: the spacing (half of it
    where shots stand `between` receivers) cut into the fewest equal steps of a metre or less, so
    that receivers and shots stand on its points, which a path's ends are read at whatever the
    floats' rounding of the spacing (modes.SlownessAlong)."""
    unit = spacing_m / 2 if between else spacing_m
    return unit / math.ceil(unit)


def _shot_positions(spec: LineSpec, rng: np.random.Generator) -> list[float]:
    """The shots' x (m) in order along the line: one past each end, and the interior shots. At
    receivers, the end shots a whole number of spacings out and the interior ones at receivers
    shots_every, 2·shots_every, ...; between them, each shot half a spacing back from there."""
    before = int(rng.integers(_END_SHOT_SPACINGS[0], _END_SHOT_SPACINGS[1] + 1))
    after = int(rng.integers(_END_SHOT_SPACINGS[0], _END_SHOT_SPACINGS[1] + 1))
    every = spec.shots_every
    inside = [] if every is None else range(every, spec.receivers - 1, every)
    last = spec.receivers - 1
    if not spec.shots_between:
        return [x * spec.spacing_m for x in (-before, *inside, last + after)]
    between = [] if every is None else range(every - 1, spec.receivers - 1, every)
    return [
        x * spec.spacing_m for x in (0.5 - before, *(i + 0.5 for i in between), last + after - 0.5)
    ]


def _surface_level(truth: ShotTruth, sampling_hz: float) -> float:
    """The level a shot's noise is relative to: the median trace's RMS of its surface waves
    within their window."""
    traces = np.flatnonzero(np.isfinite(truth.surface_window[:, 0]))
    if traces.size == 0:
        raise ValueError(
            "A shot holds no surface waves (its content excites no mode within its wavelet's "
            "band), so its noise has no level to be set by"
        )
    first = np.rint(truth.surface_window[traces, 0] * sampling_hz).astype(np.int64)
    last = np.rint(truth.surface_window[traces, 1] * sampling_hz).astype(np.int64)
    rms = [
        math.sqrt(float(np.mean(truth.surface[t, a : b + 1] ** 2)))
        for t, a, b in zip(traces.tolist(), first.tolist(), last.tolist(), strict=True)
    ]
    return float(np.median(rms))


def _draw_defects(spec: LineSpec, rng: np.random.Generator) -> list[_Defect]:
    """The bad traces with what each kind draws, in the spec's order, applied in BAD_KINDS'."""
    high = min(_RING_HZ[1], _NYQUIST_SHARE * spec.sampling_hz / 2)
    low = min(_RING_HZ[0], high / 2)
    defects: list[_Defect] = []
    for kind, receiver in spec.bad_traces:
        if kind == "clipped":
            defects.append(_Defect(kind, receiver, fraction=float(rng.uniform(*_CLIP_FRACTION))))
        elif kind == "ringing":
            hz = float(rng.uniform(low, high))
            defects.append(
                _Defect(kind, receiver, hz=hz, strength=float(rng.uniform(*_RING_STRENGTH)))
            )
        else:
            defects.append(_Defect(kind, receiver))
    return sorted(defects, key=lambda defect: BAD_KINDS.index(defect.kind))


def _records_with_traffic(
    spec: LineSpec, n_records: int, rng: np.random.Generator
) -> frozenset[int]:
    """The shots (their numbers from 0) a vehicle passes during: at most _TRAFFIC_RECORDS of them,
    drawn at random; none when the spec has no traffic."""
    if not spec.moving_source > 0:
        return frozenset()
    count = min(n_records, _TRAFFIC_RECORDS)
    return frozenset(rng.choice(n_records, count, replace=False).tolist())


def _disturbed(
    xt: np.ndarray,
    level: float,
    spec: LineSpec,
    ground: LineGround,
    receiver_x: np.ndarray,
    defects: list[_Defect],
    rng: np.random.Generator,
    *,
    with_traffic: bool,
    step_m: float,
) -> np.ndarray:
    """The record of the signal `xt` (which it may change) with what the spec adds (a vehicle's
    traffic if `with_traffic`, its paths on the line's lattice of `step_m`), then its bad traces:
    the module's order."""
    if with_traffic:
        first, traffic = _traffic(spec, ground, receiver_x, rng, step_m)
        xt[:, first : first + traffic.shape[1]] += spec.moving_source * level * traffic
    xt = add_white(
        xt, spec.noise_snr_db, rng, spec.noise_band_hz, level=level, sampling_hz=spec.sampling_hz
    )
    if spec.bursts:
        xt = add_bursts(xt, spec.bursts, rng, level=level)
    if spec.spikes:
        xt = add_bursts(xt, spec.spikes, rng, _SPIKE_STRENGTH, level=level, length=1)
    for defect in defects:  # sorted: ringing, reversed, clipped, dead
        traces = [defect.receiver]
        if defect.kind == "ringing":
            xt = ringing(xt, traces, defect.hz, defect.strength, spec.sampling_hz)
        elif defect.kind == "reversed":
            xt = reversed_polarity(xt, traces)
        elif defect.kind == "clipped":
            xt = clipped(xt, traces, defect.fraction)
        else:
            xt = dead(xt, traces)
    return xt


def _traffic(
    spec: LineSpec,
    ground: LineGround,
    receiver_x: np.ndarray,
    rng: np.random.Generator,
    step_m: float,
) -> tuple[int, np.ndarray]:
    """A record's vehicle at strength 1, its paths on the line's lattice of `step_m`: the first
    sample it is added at, and its traces (receivers, samples; tapered where it is a window of a
    longer record)."""
    n_record = round(spec.duration_s * spec.sampling_hz)
    n_window = min(n_record, round(_VEHICLE_WINDOW_S * spec.sampling_hz))
    window_s = spec.duration_s if n_window == n_record else n_window / spec.sampling_hz
    first = 0 if n_window == n_record else int(rng.integers(0, n_record - n_window + 1))
    speed = float(rng.uniform(*_SPEED_MPS))
    heading = _HEADINGS_DEG[int(rng.integers(len(_HEADINGS_DEG)))]
    across = heading % 180.0 == 90.0
    half_span = float(receiver_x[-1] - receiver_x[0]) / 2
    offset = float(rng.uniform(0.0, half_span) if across else rng.uniform(*_ALONG_OFFSET_M))
    passing = float(rng.uniform(*_PASS_SHARE)) * window_s
    refusal: ValueError | None = None
    for _ in range(_HALVINGS):
        try:
            traces = synthesize_vehicle(
                ground,
                receiver_x,
                spec.sampling_hz,
                window_s,
                speed,
                rng,
                q=spec.content.q,
                heading_deg=heading,
                offset_m=offset,
                pass_s=passing,
                step_m=step_m,
            )
        except ValueError as error:  # too fast for the ground's waves: refused before any draw
            refusal, speed = error, speed / 2
        else:
            if n_window < n_record:
                traces = traces * tukey(n_window, _TAPER)
            return first, traces
    assert refusal is not None  # _HALVINGS refusals
    raise refusal
