"""The noise and the bad traces of a profile's records: white and band-limited noise at a
signal-to-noise ratio, bursts, and dead, clipped, reversed and ringing traces. The functions
`add_*`, `dead`, `clipped`, `reversed_polarity` and `ringing` work on plain arrays of traces
(receivers, samples) and know nothing else of the records' generator: they damage any generator's
records (SPECFEM2D's, sigpipe's one waveform forward model, active shots only). Each returns a new
float64 array and never changes its input; every random draw comes from the numpy Generator it is
given, so a seed gives the same array to the last bit. The functions of its steps (white_noise,
bursts, bad_traces) apply them to records: each record i drawn from the stream of a seed keyed by
the part and i (seeds.generator), the bad traces drawn once (drawn_bad_traces) and the same in
every record.

The level: the noise and the bursts are relative to the signal's level, an RMS amplitude. By
default it is the median trace's RMS over the whole trace, which a few dead or hot traces do not
move; a caller that knows where its signal lies passes its own as `level`. A record without signal
has no level, and needs one.

The choices:
- White noise is N(0, 1) per sample, independent between traces. In a band, each trace keeps the
  frequencies of the band by its FFT: flat inside, none outside, so the band must hold a
  frequency of the record. The noise is then scaled to the power level² / 10^(snr_db / 10) over
  the whole array: the SNR is the one of the noise actually added, not of the draw before its
  band.
- A burst is white noise under a window of `burst_sample_count` samples (a Hann window shifted by
  half a sample so that it has no zero end: a burst of one sample is a spike), on 2 to 5
  neighbouring traces at once, each trace drawn apart, at a place drawn so that it fits the
  record. Its strength is its RMS at the window's peak, in levels.
- A dead trace is zero. A clipped one is cut at `fraction` times its peak absolute value. A
  reversed one has its sign changed. A ringing one has a sine of `frequency_hz` added along the
  whole of it, of amplitude `strength` times its peak, from phase 0."""

import math
from collections.abc import Callable, Sequence

import numpy as np

from sigpipe.algorithms.forward.waveform.seeds import Draw, generator
from sigpipe.objects.forward.noises import BAD_KINDS, BadKind, Defect
from sigpipe.objects.records.stream import Stream

# How many neighbouring traces a burst lands on: the least and the most, drawn between them.
_BURST_TRACE_COUNTS = (2, 5)
# A spike's strength, in levels: a burst's is add_bursts' own (3).
SPIKE_STRENGTH = 10.0
# The parameters a bad trace draws: the fraction of its peak a clipped trace is cut at, a ringing
# trace's frequency (Hz, within 0.9 of the Nyquist frequency) and its amplitude in its peak.
_CLIP_FRACTIONS = (0.1, 0.5)
_RING_FREQUENCIES_HZ = (10.0, 60.0)
_RING_STRENGTHS = (0.3, 1.0)
_NYQUIST_FRACTION = 0.9


def white_noise(
    streams: Sequence[Stream],
    snr_db: float,
    seed: int,
    key: tuple[int, ...] = (Draw.NOISE,),
    levels: tuple[float, ...] | None = None,
    min_frequency_hz: float | None = None,
    max_frequency_hz: float | None = None,
) -> list[Stream]:
    """Each of `streams` (a profile's records) with white noise `snr_db` (dB) under its level
    (add_white_noise), from `min_frequency_hz` to `max_frequency_hz` (Hz; both or neither,
    neither: all of it): record i drawn from generator(seed, *key, i), its level `levels[i]` (an
    RMS amplitude) or, where `levels` is None, its median trace's RMS (signal_level)."""
    return _each_record(
        streams,
        seed,
        key,
        levels,
        lambda traces, level, stream, rng: add_white_noise(
            traces,
            snr_db,
            rng,
            min_frequency_hz=min_frequency_hz,
            max_frequency_hz=max_frequency_hz,
            level=level,
            sampling_frequency_hz=stream.sampling_frequency_hz,
        ),
    )


def bursts(
    streams: Sequence[Stream],
    burst_count: int,
    seed: int,
    strength: float = 3.0,
    burst_sample_count: int = 32,
    key: tuple[int, ...] = (Draw.BURSTS,),
    levels: tuple[float, ...] | None = None,
) -> list[Stream]:
    """Each of `streams` with `burst_count` bursts, `burst_sample_count` samples long and
    `strength` levels strong (add_bursts; spikes: bursts of one sample, SPIKE_STRENGTH strong,
    keyed (Draw.SPIKES,)), record i drawn and levelled as white_noise's."""
    return _each_record(
        streams,
        seed,
        key,
        levels,
        lambda traces, level, _, rng: add_bursts(
            traces, burst_count, rng, strength, level=level, burst_sample_count=burst_sample_count
        ),
    )


def bad_traces(
    streams: Sequence[Stream], traces: tuple[tuple[BadKind, int], ...], seed: int
) -> list[Stream]:
    """Each of `streams` with the bad `traces` (each its kind and receiver index, from 0), the
    same in every record: drawn once (drawn_bad_traces) and applied in BAD_KINDS' order."""
    perturbed: list[Stream] = []
    for stream in streams:
        amplitudes = np.array(stream.amplitudes, dtype=float)
        sampling_frequency_hz = stream.sampling_frequency_hz
        for defect in drawn_bad_traces(traces, seed, sampling_frequency_hz):
            indices = [defect.receiver_index]
            match defect.kind:
                case "ringing":
                    frequency_hz, strength = defect.frequency_hz, defect.strength
                    assert frequency_hz is not None and strength is not None  # Defect's check
                    amplitudes = ringing(
                        amplitudes, indices, frequency_hz, strength, sampling_frequency_hz
                    )
                case "reversed":
                    amplitudes = reversed_polarity(amplitudes, indices)
                case "clipped":
                    assert defect.fraction is not None  # Defect's check
                    amplitudes = clipped(amplitudes, indices, defect.fraction)
                case "dead":
                    amplitudes = dead(amplitudes, indices)
        perturbed.append(stream.replace(amplitudes=amplitudes))
    return perturbed


def drawn_bad_traces(
    traces: tuple[tuple[BadKind, int], ...], seed: int, sampling_frequency_hz: float
) -> tuple[Defect, ...]:
    """The bad `traces` (each its kind and receiver index) with what each draws, drawn from the
    stream (seed, Draw.BAD_TRACES) in the order given, in the order they are applied (BAD_KINDS'):
    a clipped trace's fraction, a ringing trace's frequency (under _NYQUIST_FRACTION of the
    Nyquist frequency of records at `sampling_frequency_hz`) and strength."""
    rng = generator(seed, Draw.BAD_TRACES)
    high = min(_RING_FREQUENCIES_HZ[1], _NYQUIST_FRACTION * sampling_frequency_hz / 2)
    low = min(_RING_FREQUENCIES_HZ[0], high / 2)
    defects: list[Defect] = []
    for kind, receiver_index in traces:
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


def _each_record(
    streams: Sequence[Stream],
    seed: int,
    key: tuple[int, ...],
    levels: tuple[float, ...] | None,
    perturb: Callable[[np.ndarray, float, Stream, np.random.Generator], np.ndarray],
) -> list[Stream]:
    """Each of `streams` perturbed by `perturb(traces, level, stream, rng)`: its traces (float64,
    its own copy), its level (`levels[i]` or its median trace's RMS) and record i's stream
    generator(seed, *key, i)."""
    if levels is not None and len(levels) != len(streams):
        raise ValueError(f"{len(levels)} levels for {len(streams)} records")
    perturbed: list[Stream] = []
    for index, stream in enumerate(streams):
        traces = np.array(stream.amplitudes, dtype=float)
        level = signal_level(traces, None if levels is None else levels[index])
        amplitudes = perturb(traces, level, stream, generator(seed, *key, index))
        perturbed.append(stream.replace(amplitudes=amplitudes))
    return perturbed


def add_white_noise(
    traces: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
    *,
    min_frequency_hz: float | None = None,
    max_frequency_hz: float | None = None,
    level: float | None = None,
    sampling_frequency_hz: float | None = None,
) -> np.ndarray:
    """`traces` (receivers, samples) with white noise added, `snr_db` (dB) under the signal's
    `level` (an RMS amplitude; by default the median trace's RMS over the whole trace): the noise
    added has exactly the power level² / 10^(snr_db / 10) over the array. With a band, from
    `min_frequency_hz` to `max_frequency_hz` (Hz; both or neither), the noise is flat in it and zero
    outside it, and that power is the band's; a band is in Hz of a record at
    `sampling_frequency_hz`, which it then needs."""
    noisy = _copy(traces)
    if not math.isfinite(snr_db):
        raise ValueError(f"snr_db must be finite, got {snr_db}")
    if (min_frequency_hz is None) != (max_frequency_hz is None):
        raise ValueError(
            "A band needs both min_frequency_hz and max_frequency_hz, or neither, got "
            f"{min_frequency_hz} and {max_frequency_hz}"
        )
    keep = None
    if min_frequency_hz is not None and max_frequency_hz is not None:
        if sampling_frequency_hz is None:
            raise ValueError(
                "A band is in Hz: pass sampling_frequency_hz, the record's sampling frequency"
            )
        keep = _band_mask(min_frequency_hz, max_frequency_hz, sampling_frequency_hz, noisy.shape[1])
    noise_rms = signal_level(noisy, level) * 10 ** (-snr_db / 20)
    noise = rng.standard_normal(noisy.shape)
    if keep is not None:
        _keep_frequencies(noise, keep)
    noise *= noise_rms / _rms(noise)
    noisy += noise
    return noisy


def add_bursts(
    traces: np.ndarray,
    burst_count: int,
    rng: np.random.Generator,
    strength: float = 3.0,
    *,
    level: float | None = None,
    burst_sample_count: int = 32,
) -> np.ndarray:
    """`traces` (receivers, samples) with `burst_count` bursts added: each, short broadband noise
    on a few neighbouring traces, `burst_sample_count` samples long, at a place drawn in the
    record. Its strength is its RMS at its peak, `strength` times the signal's `level` (an RMS
    amplitude; by default the median trace's RMS over the whole trace)."""
    noisy = _copy(traces)
    trace_count, sample_count = noisy.shape
    if burst_count < 0:
        raise ValueError(f"burst_count must be >= 0, got {burst_count}")
    _check_strength(strength)
    if not 1 <= burst_sample_count <= sample_count:
        raise ValueError(
            f"burst_sample_count must be from 1 to the record's {sample_count} samples, got "
            f"{burst_sample_count}"
        )
    if burst_count == 0:
        return noisy
    scale = strength * signal_level(noisy, level)
    window = np.sin(np.pi * (np.arange(burst_sample_count) + 0.5) / burst_sample_count) ** 2
    for _ in range(burst_count):
        size = min(
            int(rng.integers(_BURST_TRACE_COUNTS[0], _BURST_TRACE_COUNTS[1] + 1)), trace_count
        )
        first = int(rng.integers(0, trace_count - size + 1))
        start = int(rng.integers(0, sample_count - burst_sample_count + 1))
        burst = scale * window * rng.standard_normal((size, burst_sample_count))
        noisy[first : first + size, start : start + burst_sample_count] += burst
    return noisy


def dead(traces: np.ndarray, trace_indices: Sequence[int]) -> np.ndarray:
    """`traces` (receivers, samples) with the traces numbered `trace_indices` set to zero."""
    perturbed = _copy(traces)
    perturbed[_pick(perturbed, trace_indices)] = 0.0
    return perturbed


def clipped(traces: np.ndarray, trace_indices: Sequence[int], fraction: float) -> np.ndarray:
    """`traces` (receivers, samples) with the traces numbered `trace_indices` clipped, each at
    `fraction` (above 0, up to 1) times its own peak absolute value."""
    perturbed = _copy(traces)
    index = _pick(perturbed, trace_indices)
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction must be above 0 and at most 1, got {fraction}")
    cut = fraction * np.abs(perturbed[index]).max(axis=1, keepdims=True)
    perturbed[index] = np.clip(perturbed[index], -cut, cut)
    return perturbed


def reversed_polarity(traces: np.ndarray, trace_indices: Sequence[int]) -> np.ndarray:
    """`traces` (receivers, samples) with the traces numbered `trace_indices` negated."""
    perturbed = _copy(traces)
    index = _pick(perturbed, trace_indices)
    perturbed[index] = -perturbed[index]
    return perturbed


def ringing(
    traces: np.ndarray,
    trace_indices: Sequence[int],
    frequency_hz: float,
    strength: float,
    sampling_frequency_hz: float,
) -> np.ndarray:
    """`traces` (receivers, samples, sampled at `sampling_frequency_hz`, Hz) with a sine of
    `frequency_hz` (Hz) added along the whole of each trace numbered `trace_indices`, of amplitude
    `strength` times the trace's peak absolute value."""
    perturbed = _copy(traces)
    index = _pick(perturbed, trace_indices)
    _check_sampling(sampling_frequency_hz)
    if not 0 < frequency_hz < sampling_frequency_hz / 2:
        raise ValueError(
            "frequency_hz must be above 0 and under the Nyquist frequency "
            f"({sampling_frequency_hz / 2:g} Hz), got {frequency_hz}"
        )
    _check_strength(strength)
    sine = np.sin(2 * np.pi * frequency_hz * np.arange(perturbed.shape[1]) / sampling_frequency_hz)
    perturbed[index] += strength * np.abs(perturbed[index]).max(axis=1, keepdims=True) * sine
    return perturbed


def signal_level(traces: np.ndarray, level: float | None = None) -> float:
    """The signal level the noise is relative to, an RMS amplitude: `level`, or the median
    trace's RMS over the whole trace."""
    if level is None:
        level = float(np.median(np.sqrt(np.einsum("ij,ij->i", traces, traces) / traces.shape[1])))
    if not (math.isfinite(level) and level > 0):
        raise ValueError(
            f"The signal level must be finite and > 0, got {level} (a record without signal "
            "needs its `level`)"
        )
    return float(level)


def _copy(traces: np.ndarray) -> np.ndarray:
    """A new float64 array of the record `traces`, which must be (receivers, samples)."""
    copied = np.array(traces, dtype=float)
    if copied.ndim != 2 or 0 in copied.shape:
        raise ValueError(
            "traces must be (receivers, samples), with at least one of each, got shape "
            f"{copied.shape}"
        )
    return copied


def _pick(traces: np.ndarray, trace_indices: Sequence[int]) -> np.ndarray:
    """The receiver numbers `trace_indices` as an array, each of a trace of the record
    `traces`."""
    index = np.asarray(trace_indices)
    if index.size == 0:
        return np.zeros(0, dtype=np.int64)
    trace_count = traces.shape[0]
    if (
        index.ndim != 1
        or index.dtype.kind not in "iu"
        or int(index.min()) < 0
        or int(index.max()) >= trace_count
    ):
        raise ValueError(
            f"trace_indices must be receiver numbers from 0 to {trace_count - 1}, got "
            f"{trace_indices}"
        )
    return index.astype(np.int64)


def _rms(traces: np.ndarray) -> float:
    """The RMS of a record (receivers, samples), with no copy of it: numpy's own sum of squares,
    the same to the last bit at any thread count, where a BLAS dot's is not."""
    return math.sqrt(float(np.einsum("ij,ij->", traces, traces)) / traces.size)


def _check_sampling(sampling_frequency_hz: float) -> None:
    if not (math.isfinite(sampling_frequency_hz) and sampling_frequency_hz > 0):
        raise ValueError(f"sampling_frequency_hz must be > 0, got {sampling_frequency_hz}")


def _check_strength(strength: float) -> None:
    if not (math.isfinite(strength) and strength >= 0):
        raise ValueError(f"strength must be finite and >= 0, got {strength}")


def _band_mask(
    min_frequency_hz: float,
    max_frequency_hz: float,
    sampling_frequency_hz: float,
    sample_count: int,
) -> np.ndarray:
    """Which of the frequencies of an FFT of `sample_count` samples at `sampling_frequency_hz` lie
    from `min_frequency_hz` to `max_frequency_hz` (Hz); the band must hold one."""
    _check_sampling(sampling_frequency_hz)
    nyquist_hz = sampling_frequency_hz / 2
    if not 0 <= min_frequency_hz < max_frequency_hz <= nyquist_hz:
        raise ValueError(
            "A band must be 0 <= min_frequency_hz < max_frequency_hz <= the Nyquist frequency "
            f"({nyquist_hz:g} Hz), got {min_frequency_hz:g} to {max_frequency_hz:g} Hz"
        )
    frequencies_hz = np.fft.rfftfreq(sample_count, 1 / sampling_frequency_hz)
    keep = (frequencies_hz >= min_frequency_hz) & (frequencies_hz <= max_frequency_hz)
    if not keep.any():
        raise ValueError(
            f"The band {min_frequency_hz:g} to {max_frequency_hz:g} Hz holds no frequency of a "
            "record "
            f"of {sample_count} samples at {sampling_frequency_hz:g} Hz"
        )
    return keep


def _keep_frequencies(noise: np.ndarray, keep: np.ndarray) -> None:
    """Keep the frequencies `keep` (a mask over an FFT's) of each trace of `noise`, in place, one
    trace at a time: a long record's spectrum is not held whole."""
    sample_count = noise.shape[-1]
    for trace in noise.reshape(-1, sample_count):  # views: a write is a write into `noise`
        trace[:] = np.fft.irfft(np.fft.rfft(trace) * keep, sample_count)
