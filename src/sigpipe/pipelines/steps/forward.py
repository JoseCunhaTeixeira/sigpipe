"""The steps of sigpipe.algorithms.forward: SPECFEM2D's shots (FullWaveShots: sigpipe's one waveform
forward model, active shots only), what a profile adds to its records (white noise, bursts, bad
traces), and a column's curve of one mode."""

from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Self, override

from pydantic import Field, model_validator

from sigpipe.algorithms.forward.dispersion.seismic import Method, mode_curve
from sigpipe.algorithms.forward.waveform.fullwave.runs import check_quality_factor
from sigpipe.algorithms.forward.waveform.fullwave.shots import full_wave_shots
from sigpipe.algorithms.forward.waveform.noises import bad_traces, bursts, white_noise
from sigpipe.algorithms.forward.waveform.seeds import Draw
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.dispersion.dispersion import (
    DispersionCurves,
    VelocityType,
    WaveType,
    mode_name,
)
from sigpipe.objects.forward.modeling import Specfem2D
from sigpipe.objects.forward.noises import BadKind
from sigpipe.objects.forward.wavelet import AnyWavelet
from sigpipe.objects.grounds.drawing import ModeledGround
from sigpipe.objects.grounds.velocity_model import VelocityModel
from sigpipe.objects.model import Float64Array, Positive
from sigpipe.objects.records.stream import MotionQuantity, Stream
from sigpipe.pipelines.step import EachStep, Step
from sigpipe.running.tasks import PROGRESS, STOP, WORKERS


class WhiteNoise(Step):
    """White noise `snr_db` (dB) under each record's level, from `min_frequency_hz` to
    `max_frequency_hz` (Hz; both or neither, neither: all of it), record i drawn from
    generator(seed, *key, i) at `levels[i]` (None: its median trace's RMS)
    (algorithms.forward.waveform.noises.white_noise)."""

    TAKES = Stream

    step: Literal["WhiteNoise"] = "WhiteNoise"
    snr_db: float
    seed: int
    key: tuple[int, ...] = (Draw.NOISE,)
    levels: tuple[float, ...] | None = None
    min_frequency_hz: float | None = None
    max_frequency_hz: float | None = None

    @model_validator(mode="after")
    def _band(self) -> Self:
        if (self.min_frequency_hz is None) != (self.max_frequency_hz is None):
            raise ValueError(
                "A white noise band needs both min_frequency_hz and max_frequency_hz, or neither. "
                f"Got {self.min_frequency_hz} and {self.max_frequency_hz}."
            )
        return self

    @override
    def run(self, items: Sequence[Stream], folder: Path | None = None) -> list[Stream]:
        return white_noise(
            items,
            self.snr_db,
            self.seed,
            key=self.key,
            levels=self.levels,
            min_frequency_hz=self.min_frequency_hz,
            max_frequency_hz=self.max_frequency_hz,
        )


class Bursts(Step):
    """`burst_count` bursts in each record, `burst_sample_count` samples long and `strength`
    levels strong; spikes are bursts of one sample, SPIKE_STRENGTH strong, keyed (Draw.SPIKES,)
    (algorithms.forward.waveform.noises.bursts)."""

    TAKES = Stream

    step: Literal["Bursts"] = "Bursts"
    burst_count: int
    seed: int
    strength: float = 3.0
    burst_sample_count: int = 32
    key: tuple[int, ...] = (Draw.BURSTS,)
    levels: tuple[float, ...] | None = None

    @override
    def run(self, items: Sequence[Stream], folder: Path | None = None) -> list[Stream]:
        return bursts(
            items,
            self.burst_count,
            self.seed,
            strength=self.strength,
            burst_sample_count=self.burst_sample_count,
            key=self.key,
            levels=self.levels,
        )


class BadTraces(Step):
    """The bad `traces` (each its kind and receiver index, from 0), the same in every record:
    their parameters drawn once from the stream (seed, BAD_TRACES), in the order given, and
    applied in BAD_KINDS' order (algorithms.forward.waveform.noises.bad_traces)."""

    TAKES = Stream

    step: Literal["BadTraces"] = "BadTraces"
    traces: tuple[tuple[BadKind, int], ...]
    seed: int

    @override
    def run(self, items: Sequence[Stream], folder: Path | None = None) -> list[Stream]:
        return bad_traces(items, self.traces, self.seed)


class FullWaveShots(Step):
    """Each acquisition's shot over `ground`, its waves SPECFEM2D's by the `settings` and damped by
    `quality_factor` (the shear one of every layer; None: elastic, and `settings` with no bulk
    quality factor), at its time in its record (`shot_times_s`, one an acquisition), the records
    the ground's `quantity`, from `wavelet`'s force, `duration_s` (s) long at
    `sampling_frequency_hz` (Hz) (algorithms.forward.waveform.fullwave.shots.full_wave_shots). The
    acquisitions share their receivers, as a profile's do; its source and each receiver stand at
    their places' depths below the ground's surface (ValueError for a place above it); a receiver
    at the source's point is left out of its record. Its runs take the workers, tell the progress
    and hear the stop its caller set (sigpipe.running.tasks.running). The runs' waves, which
    full_wave_shots hands over where asked, are not a step's: it returns its records."""

    TAKES = LinearAcquisition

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
        streams, _ = full_wave_shots(
            items,
            self.ground,
            self.sampling_frequency_hz,
            self.duration_s,
            self.wavelet,
            self.quality_factor,
            self.settings,
            self.shot_times_s,
            self.quantity,
            workers=WORKERS.get(),
            on_progress=PROGRESS.get(),
            stop=STOP.get(),
        )
        return streams


class ModeCurve(EachStep[VelocityModel, DispersionCurves]):
    """Each column's curve of mode `mode` of `wave_type` waves, phase or group velocities as
    `velocity_type` says, at `frequencies_hz` where the mode exists (mode_curve), as the curves
    a picker gives and an inversion takes, at the column's position. ValueError for a column
    where it exists at none of them."""

    step: Literal["ModeCurve"] = "ModeCurve"
    frequencies_hz: Float64Array = Field(description="Hz")
    wave_type: WaveType
    velocity_type: VelocityType
    mode: int = Field(ge=0)
    method: Method = "count"

    @override
    def __call__(self, item: VelocityModel) -> DispersionCurves:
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
                f"{mode_name(self.wave_type, self.mode)} does not exist at any of the frequencies."
            )
        return DispersionCurves(curves=(curve,))
