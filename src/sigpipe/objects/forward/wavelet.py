"""A source's wavelet: a band's (a sharp blow through a geophone), a Ricker, an Ormsby and a Klauder
(a vibroseis sweep's correlation), each read from its time zero, where a record's truth puts its
arrivals.

- A band's wavelet is causal, its time zero its onset (see BandWavelet): nothing of an arrival
  comes before its time.
- A zero-phase wavelet's time zero is its peak, as a modelling code's and an interpreter's are:
  its arrivals lie on their peaks, what leads them before. It is its pulse (an Ormsby's and a
  Klauder's `pulse_duration_s` long under a Hann window, its share of the pulse's area taken out:
  their pulses ring for seconds, an Ormsby's over 1e-5 of its peak 5 s out and a Klauder's over
  its whole sweep, and a force of net area moves the ground for good, SPECFEM2D's half-integral of
  it growing), cut where it falls under TAIL_LEVEL of its peak before and after: it leads its time
  zero by its lead time from its onset. A SPECFEM2D run starts at its onset.
- Its band (min_frequency_hz, max_frequency_hz) is where it is strong: a band's own edges, a
  zero-phase one's spectrum's half-amplitude points; it holds nothing below its lowest frequency and
  above its highest (a band's Gaussian edges' e^-8 points, a zero-phase one's spectrum's).
- An air wave's is the wavelet high-passed (`sampled`'s high_pass_frequency_hz): a band's band from
  there, a zero-phase one through a band's bottom edge there at zero phase."""

import math
from functools import lru_cache
from typing import Annotated, Literal, Protocol, Self

import numpy as np
from pydantic import Field, NonNegativeFloat, PositiveFloat, model_validator

from sigpipe.objects.model import Array, Model

# A band's Gaussian edges are a fifth of their edge's frequency wide (their sigma), and four of
# them out (exp(-8)) it holds nothing more.
EDGE_WIDTH = 0.2
EDGE_REACH = 4.0
# A wavelet's samples are cut where they fall under TAIL_LEVEL of its peak.
TAIL_LEVEL = 1e-5
# A band's table, read by linear interpolation: samples per second per hertz of its max frequency,
# and a length (s) of at least _TABLE_DURATION_S and _TABLE_PERIOD_COUNT periods of its min
# frequency, over which its high-pass's tail fades (it leaves 3e-4 of its in-band level at 0 Hz
# where cut).
_TABLE_SAMPLES_PER_PERIOD = 128.0
_TABLE_DURATION_S = 8.0
_TABLE_PERIOD_COUNT = 40.0
# A zero-phase wavelet's table's sampling frequency (Hz), its spectrum's resolution (Hz) when its
# edges are read off it, and the room (s) on either side of its pulse that its air wave's
# high-pass rings into.
_ZERO_PHASE_SAMPLING_FREQUENCY_HZ = 20_000.0
_FREQUENCY_RESOLUTION_HZ = 0.04
_HIGH_PASS_ROOM_S = 1.0


class SampledWavelet(Model):
    """A wavelet sampled finely enough to be read at any time by linear interpolation: its
    sampling frequency (Hz), its amplitudes (the first at its onset, its peak 1, cut under
    TAIL_LEVEL after) and its lead time (s) from its onset to its time zero."""

    sampling_frequency_hz: float
    amplitudes: Array
    lead_time_s: float

    @property
    def duration_s(self) -> float:
        """How long it lasts (s), from its onset."""
        return self.amplitudes.size / self.sampling_frequency_hz

    def at(self, times_s: np.ndarray) -> np.ndarray:
        """It at `times_s` (s, any shape) from its time zero: 0 before its onset and after its
        end."""
        sample = (times_s + self.lead_time_s) * self.sampling_frequency_hz
        return np.interp(
            sample, np.arange(self.amplitudes.size), self.amplitudes, left=0.0, right=0.0
        )


class Wavelet(Protocol):
    """A source's wavelet, read from its time zero: its band (Hz), where it is strong, and its
    lowest and highest frequencies, past which it holds nothing; how long it leads its time zero
    from its onset, and lasts; its samples, high-passed above `high_pass_frequency_hz` (Hz; 0: as it
    is) for its air wave."""

    @property
    def min_frequency_hz(self) -> float: ...

    @property
    def max_frequency_hz(self) -> float: ...

    @property
    def lowest_frequency_hz(self) -> float: ...

    @property
    def highest_frequency_hz(self) -> float: ...

    @property
    def lead_time_s(self) -> float: ...

    @property
    def duration_s(self) -> float: ...

    def sampled(self, high_pass_frequency_hz: float) -> SampledWavelet: ...


class BandWavelet(Model):
    """A band's wavelet: its band (Hz) is flat between min_frequency_hz and max_frequency_hz, its
    Gaussian edges a fifth of each band edge wide, and it is causal, its time zero its onset. The
    pulse of its top edge is delayed to its zero before its peak and cut there, then goes through
    its bottom edge as a minimum-phase high-pass: it starts at its arrival, reaches 5 % of its
    peak within half a millisecond, and swings back after its first lobe, as a sharp blow through
    a geophone does. The whole band's pulse cut so would keep half its in-band level at 0 Hz, and
    the band's minimum-phase wavelet would take 4 ms to reach 5 % (at 80 Hz). The cut tilts the
    band: between its min and max frequencies it lies within 0.8 and 1.1 of its middle level,
    falling towards the max, and its top edge is wider."""

    kind: Literal["band"] = "band"
    min_frequency_hz: PositiveFloat = 4.0
    max_frequency_hz: PositiveFloat = 80.0

    @model_validator(mode="after")
    def _band(self) -> Self:
        if not self.min_frequency_hz < self.max_frequency_hz:
            raise ValueError(
                "A wavelet's band must be min_frequency_hz < max_frequency_hz, got "
                f"{self.min_frequency_hz} to {self.max_frequency_hz} Hz"
            )
        return self

    @property
    def lowest_frequency_hz(self) -> float:
        """The frequency (Hz) of its bottom edge four sigmas under its min frequency (exp(-8) of
        its Gaussian)."""
        return (1 - EDGE_REACH * EDGE_WIDTH) * self.min_frequency_hz

    @property
    def highest_frequency_hz(self) -> float:
        """The frequency (Hz) of its top edge four sigmas past its max frequency (exp(-8) of its
        Gaussian): the cut that makes it causal widens that edge, and it still holds 6.8 % of its
        in-band level there."""
        return (1 + EDGE_REACH * EDGE_WIDTH) * self.max_frequency_hz

    @property
    def lead_time_s(self) -> float:
        return 0.0

    @property
    def duration_s(self) -> float:
        return _sampled(self, 0.0).duration_s  # pyright: ignore[reportArgumentType]  # frozen: hashable

    def sampled(self, high_pass_frequency_hz: float) -> SampledWavelet:
        """Its samples, its bottom edge from `high_pass_frequency_hz` where that is higher than its
        min frequency."""
        min_frequency_hz = max(self.min_frequency_hz, high_pass_frequency_hz)
        sampling_frequency_hz = _TABLE_SAMPLES_PER_PERIOD * self.max_frequency_hz
        sample_count = 2 ** math.ceil(
            math.log2(
                sampling_frequency_hz
                * max(_TABLE_DURATION_S, _TABLE_PERIOD_COUNT / min_frequency_hz)
            )
        )
        frequencies_hz = np.fft.rfftfreq(sample_count, 1 / sampling_frequency_hz)
        top = _fall(frequencies_hz, self.max_frequency_hz)
        pulse = np.fft.irfft(top, sample_count)  # zero phase: its peak at 0, its left half wrapped
        i = int(np.argmax(pulse < 0))  # its first zero after the peak lies before sample i
        zero = (i - 1 + pulse[i - 1] / (pulse[i - 1] - pulse[i])) / sampling_frequency_hz
        pulse = np.fft.irfft(top * np.exp(-2j * np.pi * frequencies_hz * zero), sample_count)
        pulse[sample_count // 2 :] = 0.0  # cut: what came before 0 is wrapped to the end
        # The bottom edge as a minimum-phase high-pass, from its folded cepstrum.
        cepstrum = np.fft.irfft(np.log(_rise(frequencies_hz, min_frequency_hz)), sample_count)
        cepstrum[1 : sample_count // 2] *= 2.0
        cepstrum[sample_count // 2 + 1 :] = 0.0
        amplitudes = np.fft.irfft(np.fft.rfft(pulse) * np.exp(np.fft.rfft(cepstrum)), sample_count)[
            : sample_count // 2
        ]
        amplitudes /= np.abs(amplitudes).max()
        last = int(np.flatnonzero(np.abs(amplitudes) >= TAIL_LEVEL)[-1])
        return SampledWavelet(
            sampling_frequency_hz=sampling_frequency_hz,
            amplitudes=amplitudes[: last + 1],
            lead_time_s=0.0,
        )


class _ZeroPhase(Model):
    """A zero-phase wavelet: its pulse at its time zero, its peak 1, cut where it falls under
    TAIL_LEVEL before and after; its band its spectrum's half-amplitude points, its lowest and
    highest frequencies its e^-8 points."""

    def pulse(self, sampling_frequency_hz: float) -> np.ndarray:
        """Its pulse at `sampling_frequency_hz` (Hz): an odd number of samples, its time zero in the
        middle."""
        raise NotImplementedError

    @property
    def min_frequency_hz(self) -> float:
        return _edges(self)[0]  # pyright: ignore[reportArgumentType]  # frozen: hashable

    @property
    def max_frequency_hz(self) -> float:
        return _edges(self)[1]  # pyright: ignore[reportArgumentType]  # frozen: hashable

    @property
    def lowest_frequency_hz(self) -> float:
        return _edges(self)[2]  # pyright: ignore[reportArgumentType]  # frozen: hashable

    @property
    def highest_frequency_hz(self) -> float:
        return _edges(self)[3]  # pyright: ignore[reportArgumentType]  # frozen: hashable

    @property
    def lead_time_s(self) -> float:
        return _sampled(self, 0.0).lead_time_s  # pyright: ignore[reportArgumentType]  # frozen: hashable

    @property
    def duration_s(self) -> float:
        return _sampled(self, 0.0).duration_s  # pyright: ignore[reportArgumentType]  # frozen: hashable

    def sampled(self, high_pass_frequency_hz: float) -> SampledWavelet:
        """Its samples, high-passed above `high_pass_frequency_hz` by a band's bottom edge there, at
        zero phase."""
        sampling_frequency_hz = _ZERO_PHASE_SAMPLING_FREQUENCY_HZ
        pulse = self.pulse(sampling_frequency_hz)
        if high_pass_frequency_hz > 0:
            pulse = _high_passed(pulse, high_pass_frequency_hz, sampling_frequency_hz)
        pulse = pulse / np.abs(pulse).max()
        held = np.flatnonzero(np.abs(pulse) >= TAIL_LEVEL)
        first, last = int(held[0]), int(held[-1])
        lead_time_s = (pulse.size // 2 - first) / sampling_frequency_hz
        return SampledWavelet(
            sampling_frequency_hz=sampling_frequency_hz,
            amplitudes=pulse[first : last + 1],
            lead_time_s=lead_time_s,
        )


class Ricker(_ZeroPhase):
    """A Ricker wavelet, a Gaussian's second derivative, (1 - 2(π·f0·t)²)·e^-(π·f0·t)², f0 its
    peak frequency: its spectrum (f/f0)²·e^(1 - (f/f0)²) peaks at f0 (Hz), half of it at 0.48
    and 1.64 f0 (its band) and e^-8 at 0.011 and 3.38 f0; it leads its peak by 1.23 periods."""

    kind: Literal["ricker"] = "ricker"
    peak_frequency_hz: PositiveFloat = 30.0

    def pulse(self, sampling_frequency_hz: float) -> np.ndarray:
        half = math.ceil(
            2.0 / self.peak_frequency_hz * sampling_frequency_hz
        )  # 5e-16 of its peak there
        u = (
            np.pi * self.peak_frequency_hz * np.arange(-half, half + 1) / sampling_frequency_hz
        ) ** 2
        return (1 - 2 * u) * np.exp(-u)


class Ormsby(_ZeroPhase):
    """An Ormsby wavelet: its spectrum a trapezoid at zero phase, nothing under its
    rise_start_frequency_hz, rising to its level at its rise_end_frequency_hz, flat to its
    fall_start_frequency_hz and falling to nothing at its fall_end_frequency_hz (Hz),
    `pulse_duration_s` long under its window (which rounds its corners over about
    2/pulse_duration_s: half its level at the ramps' middles)."""

    kind: Literal["ormsby"] = "ormsby"
    rise_start_frequency_hz: PositiveFloat = 4.0
    rise_end_frequency_hz: PositiveFloat = 8.0
    fall_start_frequency_hz: PositiveFloat = 60.0
    fall_end_frequency_hz: PositiveFloat = 80.0
    pulse_duration_s: PositiveFloat = 0.4

    @model_validator(mode="after")
    def _corners(self) -> Self:
        if not (
            self.rise_start_frequency_hz
            < self.rise_end_frequency_hz
            <= self.fall_start_frequency_hz
            < self.fall_end_frequency_hz
        ):
            raise ValueError(
                "An Ormsby's corners must be rise_start_frequency_hz < rise_end_frequency_hz <= "
                f"fall_start_frequency_hz < fall_end_frequency_hz (Hz), got "
                f"{self.rise_start_frequency_hz}, "
                f"{self.rise_end_frequency_hz}, {self.fall_start_frequency_hz}, "
                f"{self.fall_end_frequency_hz}"
            )
        return self

    def pulse(self, sampling_frequency_hz: float) -> np.ndarray:
        half = round(self.pulse_duration_s / 2 * sampling_frequency_hz)
        times_s = np.arange(-half, half + 1) / sampling_frequency_hz

        def ramp(frequency_hz: float) -> np.ndarray:
            """The pulse of a spectrum falling in a line from `frequency_hz` at 0 Hz to 0 at
            `frequency_hz` (Hz)."""
            return frequency_hz**2 * np.sinc(frequency_hz * times_s) ** 2

        rise = (ramp(self.rise_end_frequency_hz) - ramp(self.rise_start_frequency_hz)) / (
            self.rise_end_frequency_hz - self.rise_start_frequency_hz
        )
        fall = (ramp(self.fall_end_frequency_hz) - ramp(self.fall_start_frequency_hz)) / (
            self.fall_end_frequency_hz - self.fall_start_frequency_hz
        )
        return _windowed(fall - rise)


class Klauder(_ZeroPhase):
    """A Klauder wavelet: a linear sweep's correlation with itself, at zero phase, the sweep from
    its start frequency to its end frequency (Hz) over its sweep duration, its ends tapered over
    its taper duration (a half-period of a cosine each), `pulse_duration_s` long under its
    window."""

    kind: Literal["klauder"] = "klauder"
    start_frequency_hz: PositiveFloat = 4.0
    end_frequency_hz: PositiveFloat = 80.0
    sweep_duration_s: PositiveFloat = 8.0
    taper_duration_s: NonNegativeFloat = 0.25
    pulse_duration_s: PositiveFloat = 0.4

    @model_validator(mode="after")
    def _sweep(self) -> Self:
        if not self.start_frequency_hz < self.end_frequency_hz:
            raise ValueError(
                "A Klauder's sweep must rise, start_frequency_hz < end_frequency_hz (Hz), got "
                f"{self.start_frequency_hz} and {self.end_frequency_hz}"
            )
        if not self.taper_duration_s <= self.sweep_duration_s / 2:
            raise ValueError(
                "A Klauder's taper must fit its sweep twice (taper_duration_s <= sweep_duration_s "
                "/ "
                f"2), got {self.taper_duration_s} s of {self.sweep_duration_s} s"
            )
        return self

    def pulse(self, sampling_frequency_hz: float) -> np.ndarray:
        times_s = (
            np.arange(round(self.sweep_duration_s * sampling_frequency_hz)) / sampling_frequency_hz
        )
        sweep_rate = (
            self.end_frequency_hz - self.start_frequency_hz
        ) / self.sweep_duration_s  # Hz/s
        sweep = np.sin(
            2 * np.pi * (self.start_frequency_hz * times_s + 0.5 * sweep_rate * times_s**2)
        )
        if taper := round(self.taper_duration_s * sampling_frequency_hz):
            ramp = np.sin(0.5 * np.pi * np.arange(taper) / taper) ** 2
            sweep[:taper] *= ramp
            sweep[-taper:] *= ramp[::-1]
        half = round(self.pulse_duration_s / 2 * sampling_frequency_hz)
        sample_count = 2 ** math.ceil(math.log2(2 * max(sweep.size, half + 1)))  # no wrap round
        correlation = np.fft.irfft(np.abs(np.fft.rfft(sweep, sample_count)) ** 2, sample_count)
        return _windowed(
            np.concatenate((correlation[sample_count - half :], correlation[: half + 1]))
        )


# Any of the kinds of wavelet, as a model's field holds one (a line file's source, a modeller's).
type AnyWavelet = Annotated[BandWavelet | Ricker | Ormsby | Klauder, Field(discriminator="kind")]


def wavelet_at(
    wavelet: Wavelet, times_s: np.ndarray, high_pass_frequency_hz: float = 0.0
) -> np.ndarray:
    """`wavelet` at `times_s` (s, any shape) from its time zero, high-passed above
    `high_pass_frequency_hz` (Hz; 0: as it is): 0 before its onset and after its end."""
    return _sampled(wavelet, high_pass_frequency_hz).at(np.asarray(times_s))


def gaussian_band(
    frequencies_hz: np.ndarray, min_frequency_hz: float, max_frequency_hz: float
) -> np.ndarray:
    """1 between `min_frequency_hz` and `max_frequency_hz` (Hz), Gaussian edges a fifth of each edge
    wide outside them: a band wavelet's, a mode's excitation."""
    return _rise(frequencies_hz, min_frequency_hz) * _fall(frequencies_hz, max_frequency_hz)


@lru_cache(maxsize=32)
def _sampled(wavelet: Wavelet, high_pass_frequency_hz: float) -> SampledWavelet:
    """`wavelet.sampled(high_pass_frequency_hz)`, made once."""
    return wavelet.sampled(high_pass_frequency_hz)


@lru_cache(maxsize=32)
def _edges(wavelet: Wavelet) -> tuple[float, float, float, float]:
    """`wavelet`'s min, max, lowest and highest frequencies: where its spectrum's amplitude first
    rises to half its peak and last falls under it, and the same at e^-8 of it, read
    _FREQUENCY_RESOLUTION_HZ apart."""
    sampled = _sampled(wavelet, 0.0)
    sample_count = 2 ** math.ceil(
        math.log2(sampled.sampling_frequency_hz / _FREQUENCY_RESOLUTION_HZ)
    )
    frequencies_hz = np.fft.rfftfreq(sample_count, 1 / sampled.sampling_frequency_hz)
    amplitude = np.abs(np.fft.rfft(sampled.amplitudes, sample_count))
    amplitude /= amplitude.max()
    return (
        *_crossings(frequencies_hz, amplitude, 0.5),
        *_crossings(frequencies_hz, amplitude, math.exp(-8.0)),
    )


def _crossings(
    frequencies_hz: np.ndarray, amplitude: np.ndarray, level: float
) -> tuple[float, float]:
    """Where `amplitude` (at `frequencies_hz`, increasing) first rises to `level` and where it last
    falls under it (Hz), linearly between its frequencies."""
    held = np.flatnonzero(amplitude >= level)
    first, last = int(held[0]), int(held[-1])
    rise_hz = float(frequencies_hz[0])
    if first > 0:
        rise_hz = float(
            np.interp(
                level, amplitude[first - 1 : first + 1], frequencies_hz[first - 1 : first + 1]
            )
        )
    fall_hz = float(frequencies_hz[-1])
    if last < frequencies_hz.size - 1:
        fall_hz = float(
            np.interp(
                level, amplitude[last : last + 2][::-1], frequencies_hz[last : last + 2][::-1]
            )
        )
    return rise_hz, fall_hz


def _windowed(pulse: np.ndarray) -> np.ndarray:
    """`pulse` (its time zero in the middle) under a Hann window over its whole length, the
    window's share of its area taken out: none left."""
    hann = np.cos(0.5 * np.pi * np.linspace(-1.0, 1.0, pulse.size)) ** 2
    windowed = pulse * hann
    return windowed - windowed.sum() / hann.sum() * hann


def _high_passed(
    pulse: np.ndarray, high_pass_frequency_hz: float, sampling_frequency_hz: float
) -> np.ndarray:
    """`pulse` (its time zero in the middle) through a band's bottom edge at
    `high_pass_frequency_hz` (Hz), at zero phase: padded by _HIGH_PASS_ROOM_S on either side, where
    the filter rings."""
    padded = np.pad(pulse, round(_HIGH_PASS_ROOM_S * sampling_frequency_hz))
    sample_count = padded.size
    frequencies_hz = np.fft.rfftfreq(sample_count, 1 / sampling_frequency_hz)
    at_zero = np.fft.ifftshift(padded)  # its time zero at sample 0
    spectrum = np.fft.rfft(at_zero) * _rise(frequencies_hz, high_pass_frequency_hz)
    return np.fft.fftshift(np.fft.irfft(spectrum, sample_count))


def _rise(frequencies_hz: np.ndarray, min_frequency_hz: float) -> np.ndarray:
    """A band's bottom edge at `frequencies_hz` (Hz): 1 from `min_frequency_hz` up, a Gaussian a
    fifth of it wide below."""
    return np.where(
        frequencies_hz < min_frequency_hz,
        np.exp(-0.5 * ((min_frequency_hz - frequencies_hz) / (EDGE_WIDTH * min_frequency_hz)) ** 2),
        1.0,
    )


def _fall(frequencies_hz: np.ndarray, max_frequency_hz: float) -> np.ndarray:
    """A band's top edge at `frequencies_hz` (Hz): 1 up to `max_frequency_hz`, a Gaussian a fifth of
    it wide above."""
    return np.where(
        frequencies_hz > max_frequency_hz,
        np.exp(-0.5 * ((frequencies_hz - max_frequency_hz) / (EDGE_WIDTH * max_frequency_hz)) ** 2),
        1.0,
    )
