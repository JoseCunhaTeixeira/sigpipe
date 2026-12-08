"""The steps of sigpipe.algorithms.forward: a soil column's elastic column, and a column's curve
of one mode."""

import threading
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Self, override

import numpy as np
from pydantic import Field, model_validator
from scipy.signal.windows import tukey

from sigpipe.algorithms.forward.dispersion.seismic import Method, mode_curve
from sigpipe.algorithms.forward.waveform.fullwave.shots import synthesize_shots
from sigpipe.algorithms.forward.waveform.modal.passive import passive_record, vehicle_record
from sigpipe.algorithms.forward.waveform.modal.shots import modal_shot
from sigpipe.algorithms.forward.waveform.noises import (
    add_bursts,
    add_white_noise,
    clipped,
    dead,
    reversed_polarity,
    ringing,
    signal_level,
)
from sigpipe.objects.acquisition.acquisition import Acquisition, LinearAcquisition
from sigpipe.objects.dispersion.dispersion import DispersionCurve, VelocityType, WaveType, mode_name
from sigpipe.objects.forward.modeling import (
    MotionQuantity,
    PassiveField,
    ShotContent,
    ShotTruth,
    Specfem2D,
)
from sigpipe.objects.forward.wavelet import AnyWavelet
from sigpipe.objects.grounds.ground import AnyGround
from sigpipe.objects.grounds.velocity_model import VelocityModel
from sigpipe.objects.model import Float64Array, Model
from sigpipe.objects.records.stream import Arrival, Stream
from sigpipe.pipelines.seeds import Draw, generator
from sigpipe.pipelines.step import EachStep, Step
from sigpipe.running.tasks import ProgressCallback, threaded

# A spike's strength, in levels: a burst's is add_bursts' own (3).
SPIKE_STRENGTH = 10.0

# The kinds of bad trace, in the order they are applied.
type BadKind = Literal["ringing", "reversed", "clipped", "dead"]

BAD_KINDS: tuple[BadKind, ...] = ("ringing", "reversed", "clipped", "dead")

# The parameters a bad trace draws: the share of its peak a clipped trace is cut at, a ringing
# trace's frequency (Hz, within 0.9 of the Nyquist frequency) and its amplitude in its peak.
_CLIP_FRACTIONS = (0.1, 0.5)

_RING_FREQUENCIES_HZ = (10.0, 60.0)

_RING_STRENGTHS = (0.3, 1.0)

_NYQUIST_SHARE = 0.9

# What a vehicle draws: its speed (m/s), its heading (degrees: along the line either way, across
# it either way), the distance of its closest point to the line's middle (m: off the line for a
# track along it), and when it passes, as a share of the record (or its window).
_SPEEDS_M_PER_S = (5.0, 25.0)

_HEADINGS_DEGREES = (0.0, 90.0, 180.0, 270.0)

_ALONG_OFFSETS_M = (2.0, 20.0)

_PASS_SHARES = (0.25, 0.75)

# A record longer (s) has its vehicle made over a window this long, under a Tukey taper fading
# over this share of it; a refused speed is halved at most _HALVING_COUNT times.
_VEHICLE_WINDOW_DURATION_S = 20.0

_TAPER_SHARE = 0.5

_HALVING_COUNT = 8


class Perturbation(Step, ABC):
    """A noise added to each record, record i drawn from generator(seed, *key, i)."""

    seed: int
    key: tuple[int, ...]
    levels: tuple[float, ...] | None = None

    @override
    def run(self, items: Sequence[Stream], folder: Path | None = None) -> list[Stream]:
        if self.levels is not None and len(self.levels) != len(items):
            raise ValueError(f"{len(self.levels)} levels for {len(items)} records")
        perturbed: list[Stream] = []
        for index, stream in enumerate(items):
            traces = np.array(stream.amplitudes, dtype=float)
            level = signal_level(traces, None if self.levels is None else self.levels[index])
            rng = generator(self.seed, *self.key, index)
            amplitudes = self.perturbed(traces, index, level, stream, rng)
            perturbed.append(stream.replace(amplitudes=amplitudes))
        return perturbed

    @abstractmethod
    def perturbed(
        self,
        traces: np.ndarray,
        index: int,
        level: float,
        stream: Stream,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Record `index`'s traces (float64, its own copy) perturbed, at its signal `level`."""


class WhiteNoise(Perturbation):
    """White noise `snr_db` (dB) under each record's level, from `min_frequency_hz` to
    `max_frequency_hz` (Hz; both or neither, neither: all of it)
    (algorithms.forward.waveform.noises.add_white_noise)."""

    step: Literal["WhiteNoise"] = "WhiteNoise"
    snr_db: float
    min_frequency_hz: float | None = None
    max_frequency_hz: float | None = None
    key: tuple[int, ...] = (Draw.NOISE,)

    @model_validator(mode="after")
    def _band(self) -> Self:
        if (self.min_frequency_hz is None) != (self.max_frequency_hz is None):
            raise ValueError(
                "A white noise's band needs both min_frequency_hz and max_frequency_hz, or "
                "neither, "
                f"got {self.min_frequency_hz} and {self.max_frequency_hz}"
            )
        return self

    @override
    def perturbed(
        self,
        traces: np.ndarray,
        index: int,
        level: float,
        stream: Stream,
        rng: np.random.Generator,
    ) -> np.ndarray:
        return add_white_noise(
            traces,
            self.snr_db,
            rng,
            min_frequency_hz=self.min_frequency_hz,
            max_frequency_hz=self.max_frequency_hz,
            level=level,
            sampling_frequency_hz=stream.sampling_frequency_hz,
        )


class Bursts(Perturbation):
    """`burst_count` bursts in each record, `burst_sample_count` samples long and `strength`
    levels strong (algorithms.forward.waveform.noises.add_bursts); spikes are bursts of one sample,
    SPIKE_STRENGTH strong, keyed (Draw.SPIKES,)."""

    step: Literal["Bursts"] = "Bursts"
    burst_count: int
    strength: float = 3.0
    burst_sample_count: int = 32
    key: tuple[int, ...] = (Draw.BURSTS,)

    @override
    def perturbed(
        self,
        traces: np.ndarray,
        index: int,
        level: float,
        stream: Stream,
        rng: np.random.Generator,
    ) -> np.ndarray:
        return add_bursts(
            traces,
            self.burst_count,
            rng,
            self.strength,
            level=level,
            burst_sample_count=self.burst_sample_count,
        )


class Traffic(Perturbation):
    """A vehicle passing during each of the records `heard_records` (their numbers from 0),
    `strength` levels strong: its speed, heading, closest distance and passing time drawn, its waves
    through `ground`'s mode 0 and mode 1 at `quality_factor`, the columns taken every `path_step_m`,
    heard as the records' `quantity` (algorithms.forward.waveform.modal.passive.vehicle_record); a
    record longer than 20 s has it over a window of 20 s at a place drawn, tapered. A speed the
    ground's waves refuse is halved, up to 8 times."""

    step: Literal["Traffic"] = "Traffic"
    ground: AnyGround
    strength: float
    heard_records: tuple[int, ...]
    quality_factor: float
    quantity: MotionQuantity
    path_step_m: float = 1.0
    key: tuple[int, ...] = (Draw.TRAFFIC,)

    @override
    def perturbed(
        self,
        traces: np.ndarray,
        index: int,
        level: float,
        stream: Stream,
        rng: np.random.Generator,
    ) -> np.ndarray:
        if index not in self.heard_records:
            return traces
        first, vehicle = self._vehicle(stream, rng)
        traces[:, first : first + vehicle.shape[1]] += self.strength * level * vehicle
        return traces

    def _vehicle(self, stream: Stream, rng: np.random.Generator) -> tuple[int, np.ndarray]:
        """A record's vehicle at strength 1: the first sample it is added at, and its traces
        (receivers, samples; tapered where it is a window of a longer record)."""
        positions_m = receiver_positions(stream.acquisition)
        sampling_frequency_hz = stream.sampling_frequency_hz
        record_sample_count = stream.sample_count
        window_sample_count = min(
            record_sample_count, round(_VEHICLE_WINDOW_DURATION_S * sampling_frequency_hz)
        )
        window_duration_s = window_sample_count / sampling_frequency_hz
        first = (
            0
            if window_sample_count == record_sample_count
            else int(rng.integers(0, record_sample_count - window_sample_count + 1))
        )
        speed_m_per_s = float(rng.uniform(*_SPEEDS_M_PER_S))
        heading = _HEADINGS_DEGREES[int(rng.integers(len(_HEADINGS_DEGREES)))]
        across = heading % 180.0 == 90.0
        half_span = float(positions_m[-1] - positions_m[0]) / 2
        offset_m = float(rng.uniform(0.0, half_span) if across else rng.uniform(*_ALONG_OFFSETS_M))
        passing = float(rng.uniform(*_PASS_SHARES)) * window_duration_s
        refusal: ValueError | None = None
        for _ in range(_HALVING_COUNT):
            try:
                traces = vehicle_record(
                    self.ground,
                    positions_m,
                    sampling_frequency_hz,
                    window_duration_s,
                    speed_m_per_s,
                    rng,
                    quality_factor=self.quality_factor,
                    quantity=self.quantity,
                    heading_degrees=heading,
                    offset_m=offset_m,
                    pass_time_s=passing,
                    path_step_m=self.path_step_m,
                )
            except ValueError as error:  # too fast for the ground's waves: refused before a draw
                refusal, speed_m_per_s = error, speed_m_per_s / 2
            else:
                if window_sample_count < record_sample_count:
                    traces = traces * tukey(window_sample_count, _TAPER_SHARE)
                return first, traces
        assert refusal is not None  # _HALVING_COUNT refusals
        raise refusal


class Defect(Model):
    """A bad trace: its kind, its receiver's index (from 0), and what its kind draws (a clipped
    trace's share of its peak, a ringing trace's frequency in Hz and strength in its peak)."""

    kind: BadKind
    receiver_index: int
    fraction: float = 0.0
    frequency_hz: float = 0.0
    strength: float = 0.0


class BadTraces(Step):
    """The bad `traces` (each its kind and receiver index, from 0), the same in every record:
    their parameters drawn once from the stream (seed, BAD_TRACES), in the order given, and
    applied in BAD_KINDS' order."""

    step: Literal["BadTraces"] = "BadTraces"
    traces: tuple[tuple[BadKind, int], ...]
    seed: int

    def drawn(self, sampling_frequency_hz: float) -> tuple[Defect, ...]:
        """The bad traces with what each draws, in the order they are applied."""
        rng = generator(self.seed, Draw.BAD_TRACES)
        high = min(_RING_FREQUENCIES_HZ[1], _NYQUIST_SHARE * sampling_frequency_hz / 2)
        low = min(_RING_FREQUENCIES_HZ[0], high / 2)
        defects: list[Defect] = []
        for kind, receiver_index in self.traces:
            if kind == "clipped":
                fraction = float(rng.uniform(*_CLIP_FRACTIONS))
                defects.append(Defect(kind=kind, receiver_index=receiver_index, fraction=fraction))
            elif kind == "ringing":
                frequency_hz = float(rng.uniform(low, high))
                strength = float(rng.uniform(*_RING_STRENGTHS))
                defects.append(
                    Defect(
                        kind=kind,
                        receiver_index=receiver_index,
                        frequency_hz=frequency_hz,
                        strength=strength,
                    )
                )
            else:
                defects.append(Defect(kind=kind, receiver_index=receiver_index))
        return tuple(sorted(defects, key=lambda defect: BAD_KINDS.index(defect.kind)))

    @override
    def run(self, items: Sequence[Stream], folder: Path | None = None) -> list[Stream]:
        perturbed: list[Stream] = []
        for stream in items:
            traces = np.array(stream.amplitudes, dtype=float)
            for defect in self.drawn(stream.sampling_frequency_hz):
                indices = [defect.receiver_index]
                match defect.kind:
                    case "ringing":
                        traces = ringing(
                            traces,
                            indices,
                            defect.frequency_hz,
                            defect.strength,
                            stream.sampling_frequency_hz,
                        )
                    case "reversed":
                        traces = reversed_polarity(traces, indices)
                    case "clipped":
                        traces = clipped(traces, indices, defect.fraction)
                    case "dead":
                        traces = dead(traces, indices)
            perturbed.append(stream.replace(amplitudes=traces))
        return perturbed


class ModalShots(Step):
    """Each acquisition's shot over `ground` (algorithms.forward.waveform.modal.shots.modal_shot),
    at its time in its record (`shot_times_s`, one an acquisition), padded for `reach_m` (m; the
    same for a line's shots, so that they share the modes' curves), its paths' columns taken every
    `path_step_m` (m), the records the ground's `quantity`. Each stream's arrivals are its shot's
    arrival times on each trace (those it holds, the wavelet's time zero), each with the record's
    envelope there."""

    step: Literal["ModalShots"] = "ModalShots"
    ground: AnyGround
    sampling_frequency_hz: float
    duration_s: float
    wavelet: AnyWavelet
    content: ShotContent
    shot_times_s: tuple[float, ...]
    quantity: MotionQuantity
    reach_m: float | None = None
    path_step_m: float = 1.0

    @override
    def run(self, items: Sequence[LinearAcquisition], folder: Path | None = None) -> list[Stream]:
        return [stream for stream, _ in self.shots(items)]

    def shots(
        self,
        data: Sequence[LinearAcquisition],
        workers: int = 1,
        on_progress: ProgressCallback | None = None,
        stop: threading.Event | None = None,
    ) -> list[tuple[Stream, ShotTruth]]:
        """The streams of `run`, each with its shot's truth: the shots made `workers` at once
        (threads, which share the modes' curves), their progress told and a stop heard
        (sigpipe.running.tasks.threaded)."""

        def shot(given: tuple[LinearAcquisition, float]) -> tuple[np.ndarray, ShotTruth]:
            acquisition, shot_time_s = given
            return modal_shot(
                self.ground,
                acquisition.source.x_m,
                receiver_positions(acquisition),
                self.sampling_frequency_hz,
                self.duration_s,
                self.wavelet,
                self.content,
                shot_time_s,
                reach_m=self.reach_m,
                path_step_m=self.path_step_m,
                quantity=self.quantity,
            )

        given = list(zip(data, _times(self.shot_times_s, data), strict=True))
        made = threaded(shot, given, workers, on_progress, stop)
        return _streams(made, self.sampling_frequency_hz, data)


class FullWaveShots(Step):
    """The acquisitions' shots over `ground` as ModalShots makes them (its fields alike), their
    waves SPECFEM2D's by the `settings` (algorithms.forward.waveform.fullwave.shots
    .synthesize_shots), made together: the acquisitions share their receivers, as a line's do."""

    step: Literal["FullWaveShots"] = "FullWaveShots"
    ground: AnyGround
    sampling_frequency_hz: float
    duration_s: float
    wavelet: AnyWavelet
    content: ShotContent
    settings: Specfem2D
    shot_times_s: tuple[float, ...]
    quantity: MotionQuantity
    reach_m: float | None = None
    path_step_m: float = 1.0

    @override
    def run(self, items: Sequence[LinearAcquisition], folder: Path | None = None) -> list[Stream]:
        return [stream for stream, _ in self.shots(items)]

    def shots(
        self,
        data: Sequence[LinearAcquisition],
        workers: int = 1,
        on_progress: ProgressCallback | None = None,
        stop: threading.Event | None = None,
    ) -> list[tuple[Stream, ShotTruth]]:
        """The streams of `run`, each with its shot's truth: SPECFEM2D's runs made `workers` at
        once (a core each), their progress told and a stop heard
        (algorithms.forward.waveform.fullwave.runs.simulate)."""
        shot_times_s = _times(self.shot_times_s, data)
        if not data:
            return []
        if any(acquisition.receivers != data[0].receivers for acquisition in data):
            raise ValueError("SPECFEM2D's shots of a line share their receivers: these do not")
        made = synthesize_shots(
            self.ground,
            [acquisition.source.x_m for acquisition in data],
            receiver_positions(data[0]),
            self.sampling_frequency_hz,
            self.duration_s,
            self.wavelet,
            self.content,
            shot_times_s,
            self.settings,
            quantity=self.quantity,
            reach_m=self.reach_m,
            path_step_m=self.path_step_m,
            workers=workers,
            on_progress=on_progress,
            stop=stop,
        )
        return _streams(made, self.sampling_frequency_hz, data)


class ModalPassiveRecords(Step):
    """Each acquisition's record (its receivers': a passive record has no source) of the noise
    `field` around `ground` (algorithms.forward.waveform.modal.passive.passive_record: its waves
    through mode 0 and mode 1 at `quality_factor`, the columns taken every `path_step_m`, the
    records the ground's `quantity`), record i drawn from the stream (seed, FIELD, i)."""

    step: Literal["ModalPassiveRecords"] = "ModalPassiveRecords"
    ground: AnyGround
    sampling_frequency_hz: float
    duration_s: float
    field: PassiveField
    quality_factor: float
    seed: int
    quantity: MotionQuantity
    path_step_m: float = 1.0

    @override
    def run(self, items: Sequence[Acquisition], folder: Path | None = None) -> list[Stream]:
        return [
            record(
                passive_record(
                    self.ground,
                    receiver_positions(acquisition),
                    self.sampling_frequency_hz,
                    self.duration_s,
                    self.field,
                    generator(self.seed, Draw.FIELD, index),
                    quality_factor=self.quality_factor,
                    quantity=self.quantity,
                    path_step_m=self.path_step_m,
                ),
                self.sampling_frequency_hz,
                acquisition,
            )
            for index, acquisition in enumerate(items)
        ]


def receiver_positions(acquisition: Acquisition) -> np.ndarray:
    """The receivers' positions (m along the line)."""
    return np.array([receiver.x_m for receiver in acquisition.receivers])


def record(traces: np.ndarray, sampling_frequency_hz: float, acquisition: Acquisition) -> Stream:
    """`traces` (receivers, samples) as a Stream from time 0."""
    return Stream(
        amplitudes=traces,
        times_s=np.arange(traces.shape[1]) / sampling_frequency_hz,
        sampling_frequency_hz=sampling_frequency_hz,
        acquisition=acquisition,
    )


def _times(given_s: tuple[float, ...], data: Sequence[Acquisition]) -> tuple[float, ...]:
    """Each acquisition's shot time, one given each."""
    if len(given_s) != len(data):
        raise ValueError(f"{len(given_s)} shot times for {len(data)} acquisitions")
    return given_s


def _streams(
    made: Sequence[tuple[np.ndarray, ShotTruth]],
    sampling_frequency_hz: float,
    data: Sequence[LinearAcquisition],
) -> list[tuple[Stream, ShotTruth]]:
    """Each shot's traces as its acquisition's stream, its truth's arrivals its own, with its
    truth."""
    found: list[tuple[Stream, ShotTruth]] = []
    for (traces, truth), acquisition in zip(made, data, strict=True):
        stream = record(traces, sampling_frequency_hz, acquisition)
        found.append((stream.replace(arrivals=_arrivals(truth, stream)), truth))
    return found


def _arrivals(truth: ShotTruth, stream: Stream) -> tuple[tuple[Arrival, ...], ...]:
    """Each trace's arrival times in `truth` (those it holds, in the truth's order), each with the
    stream's envelope at it."""
    envelope = stream.envelopes
    return tuple(
        tuple(
            Arrival(
                label=name,
                time_s=float(times_s[trace]),
                amplitude=float(np.interp(times_s[trace], stream.times_s, envelope[trace])),
            )
            for name, times_s in truth.arrival_times_s.items()
            if np.isfinite(times_s[trace])
        )
        for trace in range(stream.trace_count)
    )


class ModeCurve(EachStep[VelocityModel, DispersionCurve]):
    """Each column's curve of mode `mode` of `wave_type` waves, phase or group velocities as
    `velocity_type` says, at `frequencies_hz` where the mode exists (mode_curve). ValueError for a
    column where it exists at none of them."""

    step: Literal["ModeCurve"] = "ModeCurve"
    frequencies_hz: Float64Array = Field(description="Hz")
    wave_type: WaveType
    velocity_type: VelocityType
    mode: int = Field(ge=0)
    method: Method = "count"

    @override
    def __call__(self, item: VelocityModel) -> DispersionCurve:
        curve = mode_curve(
            item,
            self.frequencies_hz,
            wave_type=self.wave_type,
            velocity_type=self.velocity_type,
            mode=self.mode,
            method=self.method,
        )
        if curve is None:
            raise ValueError(
                f"{mode_name(self.wave_type, self.mode)} exists at none of the frequencies"
            )
        return curve
