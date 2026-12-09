"""A source's wavelet: a band's (a sharp blow through a geophone), a Ricker, an Ormsby, a Klauder (a
vibroseis sweep's correlation), a sinusoid and a user's file, each read from its time zero, where
its arrivals lie.

- A band's wavelet is causal, its time zero its onset (see BandWavelet): nothing of an arrival
  comes before its time.
- A zero-phase wavelet's time zero is its peak, as a modelling code's and an interpreter's are:
  its arrivals lie on their peaks, what leads them before. It is its pulse (an Ormsby's and a
  Klauder's `pulse_duration_s` long under a Hann window, a sinusoid's its cycles long under one,
  its fraction of the pulse's area taken out: their pulses ring for seconds, an Ormsby's over 1e-5
  of its peak 5 s out and a Klauder's over its whole sweep, and a force of net area moves the
  ground for good, SPECFEM2D's half-integral of it growing), cut where it falls under TAIL_LEVEL of
  its peak before and after: it leads its time zero by its lead time from its onset. A SPECFEM2D
  run starts at its onset.
- A user's file is its samples as given (FileWavelet), its time zero its t = 0.
- Its band (min_frequency_hz, max_frequency_hz) is where it is strong: a band's own edges, a
  zero-phase one's and a file's spectrum's half-amplitude points; it holds nothing below its lowest
  frequency and above its highest (a band's Gaussian edges' e^-8 points, a zero-phase one's and a
  file's spectrum's)."""

import hashlib
import math
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal, Protocol, Self

import numpy as np
from pydantic import Field, PrivateAttr, model_validator

from sigpipe.objects.model import Array, Model, NonNegative, Positive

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
# A zero-phase wavelet's table's sampling frequency (Hz), and its spectrum's resolution (Hz) when
# its edges are read off it.
_ZERO_PHASE_SAMPLING_FREQUENCY_HZ = 20_000.0
_FREQUENCY_RESOLUTION_HZ = 0.04
# A file's times are evenly sampled where each lies within this fraction of its interval of its
# place, its first time plus its index's intervals.
EVEN_SAMPLING_TOLERANCE = 0.01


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


class WaveletPlot(Model):
    """A wavelet as a display plots it: its `samples` at `times_s` (s from its time zero), from
    its onset to where it last holds a hundredth of its peak, and its amplitude spectrum
    (`amplitudes`, its peak 1) at `frequencies_hz` up to past its top; its band
    (`min_frequency_hz` to `max_frequency_hz`), its lowest and highest frequencies (Hz), and its
    `lead_time_s` (s) from its onset to its time zero."""

    times_s: Array
    samples: Array
    frequencies_hz: Array
    amplitudes: Array
    min_frequency_hz: float
    max_frequency_hz: float
    lowest_frequency_hz: float
    highest_frequency_hz: float
    lead_time_s: float


class Wavelet(Protocol):
    """A source's wavelet, read from its time zero: its band (Hz), where it is strong, and its
    lowest and highest frequencies, past which it holds nothing; how long it leads its time zero
    from its onset, and lasts; and its samples."""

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

    def sampled(self) -> SampledWavelet: ...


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
    min_frequency_hz: Positive = 4.0
    max_frequency_hz: Positive = 80.0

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
        return _sampled(self).duration_s  # pyright: ignore[reportArgumentType]  # frozen: hashable

    def sampled(self) -> SampledWavelet:
        """Its samples."""
        sampling_frequency_hz = _TABLE_SAMPLES_PER_PERIOD * self.max_frequency_hz
        sample_count = 2 ** math.ceil(
            math.log2(
                sampling_frequency_hz
                * max(_TABLE_DURATION_S, _TABLE_PERIOD_COUNT / self.min_frequency_hz)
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
        cepstrum = np.fft.irfft(np.log(_rise(frequencies_hz, self.min_frequency_hz)), sample_count)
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
        return _sampled(self).lead_time_s  # pyright: ignore[reportArgumentType]  # frozen: hashable

    @property
    def duration_s(self) -> float:
        return _sampled(self).duration_s  # pyright: ignore[reportArgumentType]  # frozen: hashable

    def sampled(self) -> SampledWavelet:
        """Its samples."""
        sampling_frequency_hz = _ZERO_PHASE_SAMPLING_FREQUENCY_HZ
        pulse = self.pulse(sampling_frequency_hz)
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
    peak_frequency_hz: Positive = 30.0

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
    rise_start_frequency_hz: Positive = 4.0
    rise_end_frequency_hz: Positive = 8.0
    fall_start_frequency_hz: Positive = 60.0
    fall_end_frequency_hz: Positive = 80.0
    pulse_duration_s: Positive = 0.4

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
    start_frequency_hz: Positive = 4.0
    end_frequency_hz: Positive = 80.0
    sweep_duration_s: Positive = 8.0
    taper_duration_s: NonNegative = 0.25
    pulse_duration_s: Positive = 0.4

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


class Sinusoid(_ZeroPhase):
    """A sinusoid: a cosine of `cycle_count` periods at `frequency_hz` (Hz) under a Hann window as
    long, its middle its time zero. Its spectrum is its window's about its frequency, narrower with
    more cycles: half of it frequency_hz/cycle_count either side (two cycles and more)."""

    kind: Literal["sinusoid"] = "sinusoid"
    frequency_hz: Positive = 30.0
    cycle_count: Positive = 3.0

    def pulse(self, sampling_frequency_hz: float) -> np.ndarray:
        half = round(self.cycle_count / self.frequency_hz / 2 * sampling_frequency_hz)
        times_s = np.arange(-half, half + 1) / sampling_frequency_hz
        return _windowed(np.cos(2 * np.pi * self.frequency_hz * times_s))


class _FileContent(Model):
    """What a wavelet's file holds: the digest of its bytes, its samples and its spectrum's edges
    (min, max, lowest and highest frequencies, Hz)."""

    digest: str
    sampled: SampledWavelet
    edges: tuple[float, float, float, float]


class FileWavelet(Model):
    """A wavelet a person gives in a file (`path`, relative to whatever names the file, a line's
    description, or absolute): a text of two columns, a sample a line, its time (s), increasing and
    evenly sampled (EVEN_SAMPLING_TOLERANCE), and its amplitude, apart by spaces or a comma, what
    follows a # a comment. Its time zero is t = 0: the samples before it lead it, and a file
    starting after it is padded with zeros up to its start. Its samples are read once, scaled to a
    peak of 1 (their unit not known) and cut where they last fall under TAIL_LEVEL of it; it equals
    another, and hashes, by its path and its file's content, so that whatever is keyed on it follows
    the file. Its band, lowest and highest frequencies are its spectrum's, as a zero-phase
    wavelet's. ValueError, in a sentence, where the file is missing, does not hold two columns of
    numbers, its times do not increase evenly, it holds no signal, or its spectrum holds no band
    above 0 Hz and below its Nyquist frequency (too few samples hold none)."""

    kind: Literal["file"] = "file"
    path: Path
    _content: _FileContent | None = PrivateAttr(default=None)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FileWavelet):
            return NotImplemented
        return self.path == other.path and self._read().digest == other._read().digest

    def __hash__(self) -> int:
        return hash((self.path, self._read().digest))

    @property
    def min_frequency_hz(self) -> float:
        return self._read().edges[0]

    @property
    def max_frequency_hz(self) -> float:
        return self._read().edges[1]

    @property
    def lowest_frequency_hz(self) -> float:
        return self._read().edges[2]

    @property
    def highest_frequency_hz(self) -> float:
        return self._read().edges[3]

    @property
    def lead_time_s(self) -> float:
        return self._read().sampled.lead_time_s

    @property
    def duration_s(self) -> float:
        return self._read().sampled.duration_s

    def sampled(self) -> SampledWavelet:
        """Its samples."""
        return self._read().sampled

    def _read(self) -> _FileContent:
        """What its file holds, read the first time it is asked."""
        if self._content is None:
            self._content = _file_content(self.path)
        return self._content


# Any of the kinds of wavelet, as a model's field holds one (a line file's source, a modeller's).
type AnyWavelet = Annotated[
    BandWavelet | Ricker | Ormsby | Klauder | Sinusoid | FileWavelet, Field(discriminator="kind")
]


def wavelet_at(wavelet: Wavelet, times_s: np.ndarray) -> np.ndarray:
    """`wavelet` at `times_s` (s, any shape) from its time zero: 0 before its onset and after its
    end."""
    return _sampled(wavelet).at(np.asarray(times_s))


def gaussian_band(
    frequencies_hz: np.ndarray, min_frequency_hz: float, max_frequency_hz: float
) -> np.ndarray:
    """1 between `min_frequency_hz` and `max_frequency_hz` (Hz), Gaussian edges a fifth of each edge
    wide outside them: a band wavelet's, a mode's excitation."""
    return _rise(frequencies_hz, min_frequency_hz) * _fall(frequencies_hz, max_frequency_hz)


@lru_cache(maxsize=32)
def _sampled(wavelet: Wavelet) -> SampledWavelet:
    """`wavelet.sampled()`, made once."""
    return wavelet.sampled()


@lru_cache(maxsize=32)
def _edges(wavelet: Wavelet) -> tuple[float, float, float, float]:
    """`wavelet`'s spectrum's edges (_spectrum_edges), made once."""
    return _spectrum_edges(_sampled(wavelet))


def _spectrum_edges(sampled: SampledWavelet) -> tuple[float, float, float, float]:
    """The min, max, lowest and highest frequencies of the wavelet `sampled`: where its spectrum's
    amplitude first rises to half its peak and last falls under it, and the same at e^-8 of it,
    read _FREQUENCY_RESOLUTION_HZ apart (finer where its samples last longer)."""
    sample_count = 2 ** math.ceil(
        math.log2(
            max(sampled.sampling_frequency_hz / _FREQUENCY_RESOLUTION_HZ, sampled.amplitudes.size)
        )
    )
    frequencies_hz = np.fft.rfftfreq(sample_count, 1 / sampled.sampling_frequency_hz)
    amplitude = np.abs(np.fft.rfft(sampled.amplitudes, sample_count))
    amplitude /= amplitude.max()
    return (
        *_crossings(frequencies_hz, amplitude, 0.5),
        *_crossings(frequencies_hz, amplitude, math.exp(-8.0)),
    )


def _file_content(path: Path) -> _FileContent:
    """What the wavelet's file `path` holds (FileWavelet says how), each refusal a sentence."""
    if not path.is_file():
        raise ValueError(f"The wavelet's file {path} does not exist")
    data = path.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError(
            f"The wavelet's file {path} is not text: it must hold two columns, time (s) and "
            "amplitude"
        ) from None
    rows: list[tuple[float, float]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        fields = line.split("#", 1)[0].replace(",", " ").split()
        if not fields:
            continue
        if len(fields) != 2:
            raise ValueError(
                f"The wavelet's file {path} must hold two columns, time (s) and amplitude, got "
                f"{len(fields)} on its line {number}"
            )
        try:
            rows.append((float(fields[0]), float(fields[1])))
        except ValueError:
            raise ValueError(
                f"The wavelet's file {path} must hold numbers, got {line.strip()!r} on its line "
                f"{number} (a comment follows a #)"
            ) from None
    samples = np.array(rows, dtype=float).reshape(-1, 2)
    times_s, amplitudes = samples[:, 0], samples[:, 1]
    if not np.isfinite(samples).all():
        raise ValueError(f"The wavelet's file {path} must hold finite numbers, got NaN or infinity")
    if times_s.size < 2:
        raise ValueError(
            f"The wavelet's file {path} has too few samples to hold a band: it holds {times_s.size}"
        )
    if (steps_s := np.diff(times_s)).min() <= 0:
        index = int(np.argmax(steps_s <= 0))
        raise ValueError(
            f"The wavelet's file {path} must have its times increase, got {times_s[index]:g} s "
            f"then {times_s[index + 1]:g} s"
        )
    interval_s = float(times_s[-1] - times_s[0]) / (times_s.size - 1)
    places_s = times_s[0] + np.arange(times_s.size) * interval_s
    if (uneven := np.abs(times_s - places_s) > EVEN_SAMPLING_TOLERANCE * interval_s).any():
        index = int(np.argmax(uneven))
        raise ValueError(
            f"The wavelet's file {path} must be evenly sampled, every {interval_s:g} s, got "
            f"{times_s[index]:g} s for {places_s[index]:g} s"
        )
    padding_count, lead_time_s = 0, -float(times_s[0])
    if lead_time_s <= 0:  # from t = 0 or after: zeros up to its start
        padding_count = math.ceil(-lead_time_s / interval_s - EVEN_SAMPLING_TOLERANCE)
        lead_time_s += padding_count * interval_s
        if abs(lead_time_s) <= EVEN_SAMPLING_TOLERANCE * interval_s:
            lead_time_s = 0.0
    peak = float(np.abs(amplitudes).max())
    if peak == 0:
        raise ValueError(f"The wavelet's file {path} holds no signal: its amplitudes are all 0")
    padded = np.concatenate((np.zeros(padding_count), amplitudes / peak))
    last = int(np.flatnonzero(np.abs(padded) >= TAIL_LEVEL)[-1])
    sampled = SampledWavelet(
        sampling_frequency_hz=1 / interval_s, amplitudes=padded[: last + 1], lead_time_s=lead_time_s
    )
    edges = _spectrum_edges(sampled)
    nyquist_hz = sampled.sampling_frequency_hz / 2
    if not edges[1] < nyquist_hz:
        raise ValueError(
            f"The wavelet's file {path} has too few samples to hold a band: its spectrum must fall "
            f"under half its peak below its Nyquist frequency ({nyquist_hz:g} Hz)"
        )
    if not edges[0] > 0:
        raise ValueError(
            f"The wavelet's file {path} holds no band above 0 Hz: its spectrum must rise to half "
            "its peak above 0 Hz, as a force of no net area's does"
        )
    return _FileContent(digest=hashlib.sha256(data).hexdigest(), sampled=sampled, edges=edges)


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
    window's fraction of its area taken out: none left."""
    hann = np.cos(0.5 * np.pi * np.linspace(-1.0, 1.0, pulse.size)) ** 2
    windowed = pulse * hann
    return windowed - windowed.sum() / hann.sum() * hann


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
