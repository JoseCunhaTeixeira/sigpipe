"""A stream: a record's traces, its amplitudes by trace and sample at its times, with its
acquisition and each trace's arrivals, written as HDF5 (`Model.save`)."""

from typing import ClassVar, Self

import numpy as np
from pydantic import model_validator
from scipy.fft import next_fast_len
from scipy.signal import hilbert

from sigpipe.objects.acquisition.acquisition import AnyAcquisition
from sigpipe.objects.model import Float32Array, Float64Array, Model


class Arrival(Model):
    """A wave's arrival on a trace: its label, its time in s, its amplitude and, where measured,
    its residual phase in rad."""

    label: str
    time_s: float
    amplitude: float
    residual_phase: float | None = None


class Stream(Model):
    """A record's traces: `amplitudes` by trace and sample, at `times_s` (s), sampled at
    `sampling_frequency_hz` (Hz), its `acquisition` a receiver a trace (any count where its
    positions are unknown), `arrivals`, where known, a tuple a trace, and `trigger_time_s`, its
    shot's time after its first sample (s; None: not known, as for a passive record or a file
    that does not say it)."""

    HDF5: ClassVar[bool] = True

    amplitudes: Float32Array
    times_s: Float64Array
    sampling_frequency_hz: float
    acquisition: AnyAcquisition
    arrivals: tuple[tuple[Arrival, ...], ...] | None = None
    trigger_time_s: float | None = None

    @model_validator(mode="after")
    def _one_a_trace_and_a_sample(self) -> Self:
        if self.amplitudes.ndim != 2:
            raise ValueError(
                f"A stream's amplitudes are by trace and sample, 2D: got {self.amplitudes.ndim}D"
            )
        if self.times_s.ndim != 1:
            raise ValueError(f"A stream's times are one a sample, 1D: got {self.times_s.ndim}D")
        if self.times_s.size != self.sample_count:
            raise ValueError(
                f"A stream's times are one a sample: {self.sample_count} samples, "
                f"{self.times_s.size} times"
            )
        receiver_count = len(self.acquisition.receivers)
        if receiver_count != self.trace_count and not self.acquisition.is_unknown:
            raise ValueError(
                f"A stream's receivers are one a trace: {self.trace_count} traces, "
                f"{receiver_count} receivers"
            )
        if self.arrivals is not None and len(self.arrivals) != self.trace_count:
            raise ValueError(
                f"A stream's arrivals are one tuple a trace: {self.trace_count} traces, "
                f"{len(self.arrivals)} tuples"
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
    def instantaneous_phases(self) -> np.ndarray:
        """Each trace's instantaneous phase in rad, its analytic signal's angle (float32)."""
        return np.asarray(np.angle(self.analytic_signals), dtype=np.float32)
