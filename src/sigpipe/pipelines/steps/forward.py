"""The steps of sigpipe.algorithms.forward: SPECFEM2D's shots (FullWaveShots: sigpipe's one waveform
forward model, active shots only), what a line adds to its records (white noise, bursts, bad
traces), and a column's curve of one mode."""

import threading
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Self, override

import numpy as np
from pydantic import Field, model_validator

from sigpipe.algorithms.forward.dispersion.seismic import Method, mode_curve
from sigpipe.algorithms.forward.waveform.fullwave.runs import check_quality_factor
from sigpipe.algorithms.forward.waveform.fullwave.shots import synthesize_shots
from sigpipe.algorithms.forward.waveform.fullwave.wavefields import shot_wavefield
from sigpipe.algorithms.forward.waveform.noises import (
    add_bursts,
    add_white_noise,
    clipped,
    dead,
    reversed_polarity,
    ringing,
    signal_level,
)
from sigpipe.algorithms.grounds.surface import depth_below_surface
from sigpipe.objects.acquisition.acquisition import Acquisition, LinearAcquisition
from sigpipe.objects.coordinate import same_points
from sigpipe.objects.dispersion.dispersion import DispersionCurve, VelocityType, WaveType, mode_name
from sigpipe.objects.forward.mesh import MeshedRun
from sigpipe.objects.forward.modeling import Specfem2D
from sigpipe.objects.forward.wavefield import Wavefield
from sigpipe.objects.forward.wavelet import AnyWavelet
from sigpipe.objects.grounds.drawing import ModeledGround
from sigpipe.objects.grounds.velocity_model import VelocityModel
from sigpipe.objects.model import Float64Array, Model, Positive
from sigpipe.objects.records.stream import MotionQuantity, Stream
from sigpipe.pipelines.seeds import Draw, generator
from sigpipe.pipelines.step import EachStep, Step
from sigpipe.running.tasks import ProgressCallback

# A spike's strength, in levels: a burst's is add_bursts' own (3).
SPIKE_STRENGTH = 10.0

# The kinds of bad trace, in the order they are applied.
type BadKind = Literal["ringing", "reversed", "clipped", "dead"]

BAD_KINDS: tuple[BadKind, ...] = ("ringing", "reversed", "clipped", "dead")

# The parameters a bad trace draws: the fraction of its peak a clipped trace is cut at, a ringing
# trace's frequency (Hz, within 0.9 of the Nyquist frequency) and its amplitude in its peak.
_CLIP_FRACTIONS = (0.1, 0.5)

_RING_FREQUENCIES_HZ = (10.0, 60.0)

_RING_STRENGTHS = (0.3, 1.0)

_NYQUIST_FRACTION = 0.9


class Perturbation(Step, ABC):
    """A noise added to each record, record i drawn from generator(seed, *key, i), relative to the
    record's level: `levels[i]` (an RMS amplitude), or where `levels` is None the median trace's
    RMS (algorithms.forward.waveform.noises.signal_level)."""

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


class Defect(Model):
    """A bad trace: its kind, its receiver's index (from 0), and what its kind draws (a clipped
    trace's fraction of its peak, a ringing trace's frequency in Hz and strength in its peak);
    what it does not draw, None."""

    kind: BadKind
    receiver_index: int
    fraction: float | None = None
    frequency_hz: float | None = None
    strength: float | None = None

    @model_validator(mode="after")
    def _drawn(self) -> Self:
        if self.kind == "clipped" and self.fraction is None:
            raise ValueError("a clipped trace draws its fraction")
        if self.kind == "ringing" and (self.frequency_hz is None or self.strength is None):
            raise ValueError("a ringing trace draws its frequency_hz and strength")
        return self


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
        high = min(_RING_FREQUENCIES_HZ[1], _NYQUIST_FRACTION * sampling_frequency_hz / 2)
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
                        frequency_hz, strength = defect.frequency_hz, defect.strength
                        assert frequency_hz is not None and strength is not None  # Defect's check
                        traces = ringing(
                            traces, indices, frequency_hz, strength, stream.sampling_frequency_hz
                        )
                    case "reversed":
                        traces = reversed_polarity(traces, indices)
                    case "clipped":
                        assert defect.fraction is not None  # Defect's check
                        traces = clipped(traces, indices, defect.fraction)
                    case "dead":
                        traces = dead(traces, indices)
            perturbed.append(stream.replace(amplitudes=traces))
        return perturbed


class FullWaveShots(Step):
    """Each acquisition's shot over `ground`, its waves SPECFEM2D's by the `settings` and damped by
    `quality_factor` (the shear one of every layer; None: elastic, and `settings` with no bulk
    quality factor; algorithms.forward.waveform.fullwave.shots.synthesize_shots), at its time in
    its record (`shot_times_s`, one an acquisition), the records the ground's `quantity`, from
    `wavelet`'s force, `duration_s` (s) long at `sampling_frequency_hz` (Hz). The acquisitions
    share their receivers, as a line's do; its source and each receiver stand at their places'
    depths below the ground's surface (algorithms.grounds.surface.depth_below_surface: ValueError
    for a place above it)."""

    step: Literal["FullWaveShots"] = "FullWaveShots"
    ground: ModeledGround
    sampling_frequency_hz: float
    duration_s: float
    wavelet: AnyWavelet
    quality_factor: Positive | None
    settings: Specfem2D
    shot_times_s: tuple[float, ...]
    quantity: MotionQuantity

    @model_validator(mode="after")
    def _attenuated_or_elastic(self) -> Self:
        check_quality_factor(self.quality_factor, self.settings)
        return self

    @override
    def run(self, items: Sequence[LinearAcquisition], folder: Path | None = None) -> list[Stream]:
        return self.shots(items)[0]

    def shots(
        self,
        data: Sequence[LinearAcquisition],
        workers: int = 1,
        on_progress: ProgressCallback | None = None,
        stop: threading.Event | None = None,
    ) -> tuple[list[Stream], list[MeshedRun]]:
        """The streams of `run`, SPECFEM2D's runs made `workers` at once (a core each), their
        progress told and a stop heard (algorithms.forward.waveform.fullwave.runs.simulate), and
        the runs' meshes, each placed along the line with the shots it makes."""
        shot_times_s = _times(self.shot_times_s, data)
        if not data:
            return [], []
        made, meshed = synthesize_shots(
            self.ground,
            *self._places(data),
            self.sampling_frequency_hz,
            self.duration_s,
            self.wavelet,
            self.quality_factor,
            shot_times_s,
            self.settings,
            quantity=self.quantity,
            workers=workers,
            on_progress=on_progress,
            stop=stop,
        )
        return [
            record(traces, self.sampling_frequency_hz, acquisition, self.quantity)
            for traces, acquisition in zip(made, data, strict=True)
        ], meshed

    def wavefield(
        self,
        data: Sequence[LinearAcquisition],
        shot_index: int,
        frame_count: int,
        stop: threading.Event | None = None,
    ) -> tuple[Wavefield, Stream]:
        """The waves of the shot of `data`'s acquisition `shot_index` (from 0) over the section,
        `frame_count` frames of the records' quantity at their times in its record, and its stream,
        as `shots` makes it: the run that makes its record, dumping its wavefield
        (algorithms.forward.waveform.fullwave.wavefields). `stop`, once set, ends it
        (sigpipe.running.tasks.Stopped)."""
        waves, traces = shot_wavefield(
            self.ground,
            *self._places(data),
            self.sampling_frequency_hz,
            self.duration_s,
            self.wavelet,
            self.quality_factor,
            _times(self.shot_times_s, data),
            self.settings,
            shot_index,
            quantity=self.quantity,
            frame_count=frame_count,
            stop=stop,
        )
        return waves, record(traces, self.sampling_frequency_hz, data[shot_index], self.quantity)

    def _places(
        self, data: Sequence[LinearAcquisition]
    ) -> tuple[list[float], list[float], np.ndarray, np.ndarray]:
        """The shots' positions and depths, and their receivers' (the class says how)."""
        receivers = data[0].receivers if data else ()
        if any(not same_points(acquisition.receivers, receivers) for acquisition in data):
            raise ValueError("SPECFEM2D's shots of a line share their receivers: these do not")
        return (
            [acquisition.source.x_m for acquisition in data],
            [depth_below_surface(self.ground, acquisition.source) for acquisition in data],
            np.array([receiver.x_m for receiver in receivers]),
            np.array([depth_below_surface(self.ground, receiver) for receiver in receivers]),
        )


def record(
    traces: np.ndarray,
    sampling_frequency_hz: float,
    acquisition: Acquisition,
    quantity: MotionQuantity,
) -> Stream:
    """`traces` (receivers, samples) of the motion `quantity` as a Stream from time 0."""
    return Stream(
        amplitudes=traces,
        times_s=np.arange(traces.shape[1]) / sampling_frequency_hz,
        sampling_frequency_hz=sampling_frequency_hz,
        acquisition=acquisition,
        quantity=quantity,
    )


def _times(given_s: tuple[float, ...], data: Sequence[Acquisition]) -> tuple[float, ...]:
    """Each acquisition's shot time, one given each."""
    if len(given_s) != len(data):
        raise ValueError(f"{len(given_s)} shot times for {len(data)} acquisitions")
    return given_s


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
