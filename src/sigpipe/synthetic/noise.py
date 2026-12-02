"""The noise and the bad traces of the synthetic records: white and band-limited noise at a
signal-to-noise ratio, bursts, and dead, clipped, reversed and ringing traces. Traffic, another
source moving along or across the line, is not here: its waves travel through the ground, along
its modes, so it is the passive module's. The functions work on plain arrays of traces
(receivers, samples) and know nothing else of the shots. Each returns a new float64 array and
never changes its input; every random draw comes from the numpy Generator it is given, so a seed
gives the same array to the last bit.

The level: the noise and the bursts are relative to the signal's level, an RMS amplitude. By
default it is the median trace's RMS over the whole trace, which a few dead or hot traces do not
move; a caller that knows where its signal lies (the surface waves, within their window) passes
its own as `level`. A record without signal has no level, and needs one.

The choices:
- White noise is N(0, 1) per sample, independent between traces. In a band, each trace keeps the
  frequencies of the band by its FFT: flat inside, none outside, so the band must hold a
  frequency of the record. The noise is then scaled to the power level² / 10^(snr_db / 10) over
  the whole array: the SNR is the one of the noise actually added, not of the draw before its
  band.
- A burst is white noise under a window of `length` samples (a Hann window shifted by half a
  sample so that it has no zero end: a burst of one sample is a spike), on 2 to 5 neighbouring
  traces at once, each trace drawn apart, at a place drawn so that it fits the record. Its
  strength is its RMS at the window's peak, in levels.
- A dead trace is zero. A clipped one is cut at `fraction` times its peak absolute value. A
  reversed one has its sign changed. A ringing one has a sine of `hz` added along the whole of
  it, of amplitude `strength` times its peak, from phase 0."""

import math
from collections.abc import Sequence

import numpy as np

# How many neighbouring traces a burst lands on: the least and the most, drawn between them.
_BURST_TRACES = (2, 5)


def add_white(
    xt: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
    band: tuple[float, float] | None = None,
    *,
    level: float | None = None,
    sampling_hz: float | None = None,
) -> np.ndarray:
    """`xt` (receivers, samples) with white noise added, `snr_db` (dB) under the signal's `level`
    (an RMS amplitude; by default the median trace's RMS over the whole trace): the noise added
    has exactly the power level² / 10^(snr_db / 10) over the array. With `band` = (fmin, fmax)
    Hz, the noise is flat in it and zero outside it, and that power is the band's; a band is in
    Hz of a record at `sampling_hz`, which it then needs."""
    out = _copy(xt)
    if not math.isfinite(snr_db):
        raise ValueError(f"snr_db must be finite, got {snr_db}")
    keep = None
    if band is not None:
        if sampling_hz is None:
            raise ValueError("A band is in Hz: pass sampling_hz, the record's sampling rate")
        keep = _band_mask(band, sampling_hz, out.shape[1])
    noise_rms = _level(out, level) * 10 ** (-snr_db / 20)
    noise = rng.standard_normal(out.shape)
    if keep is not None:
        _keep_frequencies(noise, keep)
    noise *= noise_rms / _rms(noise)
    out += noise
    return out


def add_bursts(
    xt: np.ndarray,
    count: int,
    rng: np.random.Generator,
    strength: float = 3.0,
    *,
    level: float | None = None,
    length: int = 32,
) -> np.ndarray:
    """`xt` (receivers, samples) with `count` bursts added: each, short broadband noise on a few
    neighbouring traces, `length` samples long, at a place drawn in the record. Its strength is
    its RMS at its peak, `strength` times the signal's `level` (an RMS amplitude; by default the
    median trace's RMS over the whole trace)."""
    out = _copy(xt)
    n_traces, n_samples = out.shape
    if count < 0:
        raise ValueError(f"count must be >= 0, got {count}")
    _check_strength(strength)
    if not 1 <= length <= n_samples:
        raise ValueError(f"length must be from 1 to the record's {n_samples} samples, got {length}")
    if count == 0:
        return out
    scale = strength * _level(out, level)
    window = np.sin(np.pi * (np.arange(length) + 0.5) / length) ** 2
    for _ in range(count):
        size = min(int(rng.integers(_BURST_TRACES[0], _BURST_TRACES[1] + 1)), n_traces)
        first = int(rng.integers(0, n_traces - size + 1))
        start = int(rng.integers(0, n_samples - length + 1))
        burst = scale * window * rng.standard_normal((size, length))
        out[first : first + size, start : start + length] += burst
    return out


def dead(xt: np.ndarray, traces: Sequence[int]) -> np.ndarray:
    """`xt` (receivers, samples) with the traces numbered `traces` set to zero."""
    out = _copy(xt)
    out[_pick(out, traces)] = 0.0
    return out


def clipped(xt: np.ndarray, traces: Sequence[int], fraction: float) -> np.ndarray:
    """`xt` (receivers, samples) with the traces numbered `traces` clipped, each at `fraction`
    (above 0, up to 1) times its own peak absolute value."""
    out = _copy(xt)
    index = _pick(out, traces)
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction must be above 0 and at most 1, got {fraction}")
    cut = fraction * np.abs(out[index]).max(axis=1, keepdims=True)
    out[index] = np.clip(out[index], -cut, cut)
    return out


def reversed_polarity(xt: np.ndarray, traces: Sequence[int]) -> np.ndarray:
    """`xt` (receivers, samples) with the traces numbered `traces` negated."""
    out = _copy(xt)
    index = _pick(out, traces)
    out[index] = -out[index]
    return out


def ringing(
    xt: np.ndarray, traces: Sequence[int], hz: float, strength: float, sampling_hz: float
) -> np.ndarray:
    """`xt` (receivers, samples, sampled at `sampling_hz`) with a sine of `hz` added along the
    whole of each trace numbered `traces`, of amplitude `strength` times the trace's peak
    absolute value."""
    out = _copy(xt)
    index = _pick(out, traces)
    _check_sampling(sampling_hz)
    if not 0 < hz < sampling_hz / 2:
        raise ValueError(
            f"hz must be above 0 and under the Nyquist frequency ({sampling_hz / 2:g} Hz), got {hz}"
        )
    _check_strength(strength)
    sine = np.sin(2 * np.pi * hz * np.arange(out.shape[1]) / sampling_hz)
    out[index] += strength * np.abs(out[index]).max(axis=1, keepdims=True) * sine
    return out


def _copy(xt: np.ndarray) -> np.ndarray:
    """A new float64 array of the record `xt`, which must be (receivers, samples)."""
    out = np.array(xt, dtype=np.float64)
    if out.ndim != 2 or 0 in out.shape:
        raise ValueError(
            f"xt must be (receivers, samples), with at least one of each, got shape {out.shape}"
        )
    return out


def _pick(xt: np.ndarray, traces: Sequence[int]) -> np.ndarray:
    """The receiver numbers `traces` as an array, each of a trace of the record `xt`."""
    index = np.asarray(traces)
    if index.size == 0:
        return np.zeros(0, dtype=np.int64)
    n_traces = xt.shape[0]
    if (
        index.ndim != 1
        or index.dtype.kind not in "iu"
        or int(index.min()) < 0
        or int(index.max()) >= n_traces
    ):
        raise ValueError(f"traces must be receiver numbers from 0 to {n_traces - 1}, got {traces}")
    return index.astype(np.int64)


def _level(xt: np.ndarray, level: float | None) -> float:
    """The signal level the noise is relative to, an RMS amplitude: `level`, or the median
    trace's RMS over the whole trace."""
    if level is None:
        level = float(np.median(np.sqrt(np.einsum("ij,ij->i", xt, xt) / xt.shape[1])))
    if not (math.isfinite(level) and level > 0):
        raise ValueError(
            f"The signal level must be finite and > 0, got {level} (a record without signal "
            "needs its `level`)"
        )
    return float(level)


def _rms(xt: np.ndarray) -> float:
    """The RMS of a record (receivers, samples), with no copy of it: numpy's own sum of squares,
    the same to the last bit at any thread count, where a BLAS dot's is not."""
    return math.sqrt(float(np.einsum("ij,ij->", xt, xt)) / xt.size)


def _check_sampling(sampling_hz: float) -> None:
    if not (math.isfinite(sampling_hz) and sampling_hz > 0):
        raise ValueError(f"sampling_hz must be > 0, got {sampling_hz}")


def _check_strength(strength: float) -> None:
    if not (math.isfinite(strength) and strength >= 0):
        raise ValueError(f"strength must be finite and >= 0, got {strength}")


def _band_mask(band: tuple[float, float], sampling_hz: float, n_samples: int) -> np.ndarray:
    """Which of the frequencies of an FFT of `n_samples` samples at `sampling_hz` lie in `band`
    (fmin, fmax: Hz); the band must hold one."""
    _check_sampling(sampling_hz)
    fmin, fmax = band
    nyquist = sampling_hz / 2
    if not 0 <= fmin < fmax <= nyquist:
        raise ValueError(
            f"A band must be 0 <= fmin < fmax <= the Nyquist frequency ({nyquist:g} Hz), got "
            f"{fmin:g} to {fmax:g} Hz"
        )
    f = np.fft.rfftfreq(n_samples, 1 / sampling_hz)
    keep = (f >= fmin) & (f <= fmax)
    if not keep.any():
        raise ValueError(
            f"The band {fmin:g} to {fmax:g} Hz holds no frequency of a record of {n_samples} "
            f"samples at {sampling_hz:g} Hz"
        )
    return keep


def _keep_frequencies(noise: np.ndarray, keep: np.ndarray) -> None:
    """Keep the frequencies `keep` (a mask over an FFT's) of each trace of `noise`, in place, one
    trace at a time: a long record's spectrum is not held whole."""
    n_samples = noise.shape[-1]
    for trace in noise.reshape(-1, n_samples):  # views: a write is a write into `noise`
        trace[:] = np.fft.irfft(np.fft.rfft(trace) * keep, n_samples)
