"""The noises: what a line adds to its records, Streams to Streams, in the order a line adds
them (traffic, white noise, bursts, spikes, then the bad traces). Each draws record i from its own
stream, generator(seed, *key, i), works in float64 and gives float32 streams. A record's noise is
relative to its level (`levels`, one a record: a shot's surface waves' median RMS, a passive
record's 1; None: each record's median trace RMS)."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Self, override

import numpy as np
from pydantic import model_validator
from scipy.signal.windows import tukey

from sigpipe.algorithms.forward.waveform.modal.passive import vehicle_record
from sigpipe.algorithms.processing.noises import (
    add_bursts,
    add_white_noise,
    clipped,
    dead,
    reversed_polarity,
    ringing,
    signal_level,
)
from sigpipe.objects.ground import AnyGround
from sigpipe.objects.model import Model
from sigpipe.objects.modeling import MotionQuantity
from sigpipe.objects.stream import Stream
from sigpipe.pipelines.step import Step
from sigpipe.pipelines.steps.modeling import receiver_positions
from sigpipe.pipelines.steps.seeds import Draw, generator

# A spike's strength, in levels: a burst's is add_bursts' own (3).
SPIKE_STRENGTH = 10.0
# The kinds of bad trace, in the order they are applied.
type BadKind = Literal["ringing", "reversed", "clipped", "dead"]
BAD_KINDS: tuple[BadKind, ...] = ("ringing", "reversed", "clipped", "dead")
# The parameters a bad trace draws: the share of its peak a clipped trace is cut at, a ringing
# trace's frequency (Hz, within 0.9 of the Nyquist frequency) and its amplitude in its peak.
_CLIP_FRACTIONS = (0.1, 0.5)
_RING_FREQUENCIES = (10.0, 60.0)
_RING_STRENGTHS = (0.3, 1.0)
_NYQUIST_SHARE = 0.9
# What a vehicle draws: its speed (m/s), its heading (degrees: along the line either way, across
# it either way), the distance of its closest point to the line's middle (m: off the line for a
# track along it), and when it passes, as a share of the record (or its window).
_SPEEDS = (5.0, 25.0)
_HEADINGS_DEGREES = (0.0, 90.0, 180.0, 270.0)
_ALONG_OFFSETS = (2.0, 20.0)
_PASS_SHARES = (0.25, 0.75)
# A record longer (s) has its vehicle made over a window this long, under a Tukey taper fading
# over this share of it; a refused speed is halved at most _HALVING_COUNT times.
_VEHICLE_WINDOW_DURATION = 20.0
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
    """White noise `snr_db` (dB) under each record's level, from `min_frequency` to
    `max_frequency` (Hz; both or neither, neither: all of it)
    (algorithms.processing.noises.add_white_noise)."""

    step: Literal["WhiteNoise"] = "WhiteNoise"
    snr_db: float
    min_frequency: float | None = None
    max_frequency: float | None = None
    key: tuple[int, ...] = (Draw.NOISE,)

    @model_validator(mode="after")
    def _band(self) -> Self:
        if (self.min_frequency is None) != (self.max_frequency is None):
            raise ValueError(
                "A white noise's band needs both min_frequency and max_frequency, or neither, "
                f"got {self.min_frequency} and {self.max_frequency}"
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
            min_frequency=self.min_frequency,
            max_frequency=self.max_frequency,
            level=level,
            sampling_frequency=stream.sampling_frequency,
        )


class Bursts(Perturbation):
    """`burst_count` bursts in each record, `burst_sample_count` samples long and `strength`
    levels strong (algorithms.processing.noises.add_bursts); spikes are bursts of one sample,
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
    through `ground`'s mode 0 and mode 1 at `quality_factor`, the columns taken every `path_step`,
    heard as the records' `quantity` (algorithms.forward.waveform.modal.passive.vehicle_record); a
    record longer than 20 s has it over a window of 20 s at a place drawn, tapered. A speed the
    ground's waves refuse is halved, up to 8 times."""

    step: Literal["Traffic"] = "Traffic"
    ground: AnyGround
    strength: float
    heard_records: tuple[int, ...]
    quality_factor: float
    quantity: MotionQuantity
    path_step: float = 1.0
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
        positions = receiver_positions(stream.acquisition)
        sampling_frequency = stream.sampling_frequency
        record_sample_count = stream.sample_count
        window_sample_count = min(
            record_sample_count, round(_VEHICLE_WINDOW_DURATION * sampling_frequency)
        )
        window_duration = window_sample_count / sampling_frequency
        first = (
            0
            if window_sample_count == record_sample_count
            else int(rng.integers(0, record_sample_count - window_sample_count + 1))
        )
        speed = float(rng.uniform(*_SPEEDS))
        heading = _HEADINGS_DEGREES[int(rng.integers(len(_HEADINGS_DEGREES)))]
        across = heading % 180.0 == 90.0
        half_span = float(positions[-1] - positions[0]) / 2
        offset = float(rng.uniform(0.0, half_span) if across else rng.uniform(*_ALONG_OFFSETS))
        passing = float(rng.uniform(*_PASS_SHARES)) * window_duration
        refusal: ValueError | None = None
        for _ in range(_HALVING_COUNT):
            try:
                traces = vehicle_record(
                    self.ground,
                    positions,
                    sampling_frequency,
                    window_duration,
                    speed,
                    rng,
                    quality_factor=self.quality_factor,
                    quantity=self.quantity,
                    heading_degrees=heading,
                    offset=offset,
                    pass_time=passing,
                    path_step=self.path_step,
                )
            except ValueError as error:  # too fast for the ground's waves: refused before a draw
                refusal, speed = error, speed / 2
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
    frequency: float = 0.0
    strength: float = 0.0


class BadTraces(Step):
    """The bad `traces` (each its kind and receiver index, from 0), the same in every record:
    their parameters drawn once from the stream (seed, BAD_TRACES), in the order given, and
    applied in BAD_KINDS' order."""

    step: Literal["BadTraces"] = "BadTraces"
    traces: tuple[tuple[BadKind, int], ...]
    seed: int

    def drawn(self, sampling_frequency: float) -> tuple[Defect, ...]:
        """The bad traces with what each draws, in the order they are applied."""
        rng = generator(self.seed, Draw.BAD_TRACES)
        high = min(_RING_FREQUENCIES[1], _NYQUIST_SHARE * sampling_frequency / 2)
        low = min(_RING_FREQUENCIES[0], high / 2)
        defects: list[Defect] = []
        for kind, receiver_index in self.traces:
            if kind == "clipped":
                fraction = float(rng.uniform(*_CLIP_FRACTIONS))
                defects.append(Defect(kind=kind, receiver_index=receiver_index, fraction=fraction))
            elif kind == "ringing":
                frequency = float(rng.uniform(low, high))
                strength = float(rng.uniform(*_RING_STRENGTHS))
                defects.append(
                    Defect(
                        kind=kind,
                        receiver_index=receiver_index,
                        frequency=frequency,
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
            for defect in self.drawn(stream.sampling_frequency):
                indices = [defect.receiver_index]
                match defect.kind:
                    case "ringing":
                        traces = ringing(
                            traces,
                            indices,
                            defect.frequency,
                            defect.strength,
                            stream.sampling_frequency,
                        )
                    case "reversed":
                        traces = reversed_polarity(traces, indices)
                    case "clipped":
                        traces = clipped(traces, indices, defect.fraction)
                    case "dead":
                        traces = dead(traces, indices)
            perturbed.append(stream.replace(amplitudes=traces))
        return perturbed
