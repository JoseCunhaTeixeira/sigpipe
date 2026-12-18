"""A stream: a record's traces, its amplitudes by trace and sample at its times, with its
acquisition, the motion it holds (MotionQuantity) and each trace's arrivals, written as HDF5
(`Model.save`); a record's stream from its traces (record_stream: a file's, a forward model's)."""

import math
from enum import StrEnum
from typing import Annotated, ClassVar, Literal, Self

import numpy as np
from pydantic import model_validator
from scipy.fft import next_fast_len
from scipy.signal import hilbert

from sigpipe.objects.acquisition.acquisition import AnyAcquisition
from sigpipe.objects.model import Float32Array, Float64Array, Model, array_schema

# What a record holds: the ground's displacement, or its first or second derivative in time.
type MotionQuantity = Literal["displacement", "velocity", "acceleration"]

TIME_MARGIN_IN_SAMPLES = 0.01
"""How much two times of a record may differ and be the same, in sample periods: 1 % of a sample
moves a wave at the Nyquist frequency by under 2° (1.8°), as a hundredth of a spacing does in
space (OFFSET_MARGIN_IN_SPACINGS), so times summed or read back equal to float noise are one,
and a time a sample later is another however late in a record."""


def time_margin_s(sampling_frequency_hz: float) -> float:
    """How far apart two times of a record sampled at `sampling_frequency_hz` may be and be the
    same (s): TIME_MARGIN_IN_SAMPLES of its sample period."""
    return TIME_MARGIN_IN_SAMPLES / sampling_frequency_hz


def span_sample_count(duration_s: float, sampling_frequency_hz: float) -> int:
    """The samples of a span `duration_s` long at `sampling_frequency_hz` (a record, a segment),
    from its first to its last: its duration's nearest whole number of samples, plus one."""
    return round(duration_s * sampling_frequency_hz) + 1


def whole_sample_count(sample_count: float) -> int:
    """The whole samples in `sample_count` (a duration times a sampling frequency, a fraction of a
    record's samples): its floor, a count within TIME_MARGIN_IN_SAMPLES of a whole one being it
    (0.29 s at 100 Hz: 29 samples, not the 28 its float product, 28.999999999999996, floors to)."""
    return math.floor(sample_count + TIME_MARGIN_IN_SAMPLES)


class Arrival(Model):
    """A wave's arrival on a trace: its label, its time in s, its amplitude and, where measured,
    its residual phase in rad."""

    label: str
    time_s: float
    amplitude: float
    residual_phase_rad: float | None = None


class Stream(Model):
    """A record's traces: `amplitudes` by trace and sample, at `times_s` (s, a sample period apart
    on average), sampled at `sampling_frequency_hz` (Hz), its `acquisition` a receiver a trace
    (None: its source and receivers not known), the ground's motion it holds, `quantity` (a
    displacement in m, a velocity in m/s or an acceleration in m/s²; None: not known, as for a
    field record), `arrivals`, where known, a tuple a trace, and `trigger_time_s`, its shot's
    time after its first sample (s; None: not known, as for a passive record or a file that does
    not say it)."""

    HDF5: ClassVar[bool] = True

    # NaN where its file holds NaN (the signal's measures count them)
    amplitudes: Annotated[Float32Array, array_schema(2, nullable=True)]
    times_s: Float64Array
    sampling_frequency_hz: float
    acquisition: AnyAcquisition | None
    quantity: MotionQuantity | None = None
    arrivals: tuple[tuple[Arrival, ...], ...] | None = None
    trigger_time_s: float | None = None

    @model_validator(mode="after")
    def _one_a_trace_and_a_sample(self) -> Self:
        if self.amplitudes.ndim != 2:
            raise ValueError(
                f"A stream's amplitudes must be 2D (trace by sample). Got {self.amplitudes.ndim}D."
            )
        if self.times_s.ndim != 1:
            raise ValueError(
                f"A stream's times must be 1D, one per sample. Got {self.times_s.ndim}D."
            )
        if self.times_s.size != self.sample_count:
            raise ValueError(
                f"A stream needs one time per sample. Got {self.sample_count} samples and "
                f"{self.times_s.size} times."
            )
        if not self.sampling_frequency_hz > 0:
            raise ValueError(
                "A stream's sampling_frequency_hz must be above 0. Got "
                f"{self.sampling_frequency_hz}."
            )
        # Their mean step: times kept as float32 an hour into a record step 1.95 to 2.20 ms at
        # 500 Hz, their span still its samples' to a millionth.
        period_s = 1 / self.sampling_frequency_hz
        if self.sample_count > 1:
            step_s = float(self.times_s[-1] - self.times_s[0]) / (self.sample_count - 1)
            if abs(step_s - period_s) > time_margin_s(self.sampling_frequency_hz):
                raise ValueError(
                    "A stream's times must be 1 / sampling_frequency_hz apart on average "
                    f"({period_s:g} s at {self.sampling_frequency_hz:g} Hz, within "
                    f"{TIME_MARGIN_IN_SAMPLES:g} of it). Got {step_s:g} s."
                )
        if self.acquisition is not None and len(self.acquisition.receivers) != self.trace_count:
            raise ValueError(
                f"A stream needs one receiver per trace. Got {self.trace_count} traces and "
                f"{len(self.acquisition.receivers)} receivers."
            )
        if self.arrivals is not None and len(self.arrivals) != self.trace_count:
            raise ValueError(
                f"A stream needs one tuple of arrivals per trace. Got {self.trace_count} traces "
                f"and {len(self.arrivals)} tuples."
            )
        return self

    @property
    def sample_count(self) -> int:
        return int(self.amplitudes.shape[1])

    @property
    def trace_count(self) -> int:
        return int(self.amplitudes.shape[0])

    @property
    def analytic_signals(self) -> np.ndarray:
        """Each trace's analytic signal (complex64), by Hilbert's transform."""
        length = next_fast_len(self.sample_count)
        signals = hilbert(self.amplitudes, N=length, axis=1)
        return np.asarray(signals, dtype=np.complex64)[:, : self.sample_count]

    @property
    def envelopes(self) -> np.ndarray:
        """Each trace's envelope, its analytic signal's modulus (float32)."""
        return np.asarray(np.abs(self.analytic_signals), dtype=np.float32)

    @property
    def instantaneous_phases_rad(self) -> np.ndarray:
        """Each trace's instantaneous phase in rad, its analytic signal's angle (float32)."""
        return np.asarray(np.angle(self.analytic_signals), dtype=np.float32)


def record_stream(
    amplitudes: np.ndarray,
    sampling_frequency_hz: float,
    acquisition: AnyAcquisition | None,
    *,
    quantity: MotionQuantity | None = None,
    trigger_time_s: float | None = None,
) -> Stream:
    """A record's stream: its `amplitudes` (by trace and sample) from 0 s at
    `sampling_frequency_hz` (Hz), one receiver of `acquisition` a trace (None: not known), the
    motion `quantity` and its shot's `trigger_time_s` after its first sample (each None where not
    known)."""
    return Stream(
        amplitudes=amplitudes,
        times_s=np.arange(amplitudes.shape[1]) / sampling_frequency_hz,
        sampling_frequency_hz=sampling_frequency_hz,
        acquisition=acquisition,
        quantity=quantity,
        trigger_time_s=trigger_time_s,
    )


class FlipAxis(StrEnum):
    """What a flip reverses: a record's traces (space) or each trace's samples (time)."""

    SPACE = "space"
    TIME = "time"
