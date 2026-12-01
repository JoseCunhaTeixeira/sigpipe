"""The noise and the bad traces of the synthetic records: white and band-limited noise at a
signal-to-noise ratio, bursts, a vehicle passing along the line, and dead, clipped, reversed and
ringing traces. The functions work on plain arrays of traces (receivers, samples) and know
nothing else of the shots. Each returns a new float64 array and never changes its input; every
random draw comes from the numpy Generator it is given, so a seed gives the same array to the
last bit.

The level: the noise, the bursts and the vehicle are relative to the signal's level, an RMS
amplitude. By default it is the median trace's RMS over the whole trace, which a few dead or hot
traces do not move; a caller that knows where its signal lies (the surface waves, within their
window) passes its own as `level`. A record without signal has no level, and needs one.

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
- The vehicle is a point source moving along the line at `speed_mps` (positive: towards the
  greater positions), `offset_m` off it, abeam of the line's middle `pass_s` into the record (by
  default, mid-record). It emits unit noise limited to `band` all the time. A receiver gets what
  it emitted r / wave_speed_mps earlier, r the distance then (the delay and the Doppler shift of
  the motion are in it), spread as 1/√r and scaled to 1 at the closest approach (r = offset_m),
  times `strength` times the level. The strength is therefore the noise's RMS at a receiver as
  the vehicle is abeam of it, in levels, and a receiver's energy peaks then (offset_m /
  wave_speed_mps later): earlier at the first receivers than at the last for a positive speed.
  The waves are surface waves of one speed (200 m/s by default), without dispersion or damping,
  and the vehicle is slower than them.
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


def add_moving_source(
    xt: np.ndarray,
    receiver_x: np.ndarray,
    sampling_hz: float,
    speed_mps: float,
    strength: float,
    rng: np.random.Generator,
    *,
    level: float | None = None,
    offset_m: float = 5.0,
    wave_speed_mps: float = 200.0,
    band: tuple[float, float] = (5.0, 40.0),
    pass_s: float | None = None,
) -> np.ndarray:
    """`xt` (receivers, samples), the receivers at `receiver_x` (m along the line) and sampled at
    `sampling_hz`, with the noise of a vehicle added: a point source moving along the line at
    `speed_mps` (negative: the other way; below the waves' speed), `offset_m` off it, abeam of
    its middle `pass_s` into the record (by default, mid-record). It radiates noise in `band`
    (Hz), which surface waves of `wave_speed_mps` carry to the receivers, spread as 1/√distance.
    `strength` times the signal's `level` (an RMS amplitude; by default the median trace's RMS
    over the whole trace) is its RMS at a receiver as it is abeam of it, where its energy peaks:
    earlier at the first receivers than at the last when the speed is positive."""
    out = _copy(xt)
    n_traces, n_samples = out.shape
    x = np.asarray(receiver_x, dtype=np.float64)
    if x.shape != (n_traces,) or not np.isfinite(x).all():
        raise ValueError(
            f"receiver_x must be one finite position per trace ({n_traces}), got {x.shape}"
        )
    _check_sampling(sampling_hz)
    _check_strength(strength)
    if not (math.isfinite(offset_m) and offset_m > 0):
        raise ValueError(f"offset_m must be > 0, got {offset_m}")
    if not (math.isfinite(wave_speed_mps) and wave_speed_mps > 0):
        raise ValueError(f"wave_speed_mps must be > 0, got {wave_speed_mps}")
    if not abs(speed_mps) < wave_speed_mps:
        raise ValueError(
            f"speed_mps must be slower than the waves, wave_speed_mps ({wave_speed_mps:g} m/s), "
            f"got {speed_mps}"
        )
    duration_s = n_samples / sampling_hz
    abeam_s = duration_s / 2 if pass_s is None else pass_s
    if not math.isfinite(abeam_s):
        raise ValueError(f"pass_s must be finite, got {pass_s}")

    # The vehicle emits from `lead` samples before the record, early enough for its first noise
    # to have reached every receiver by the record's first sample (the later noise arrives later:
    # the vehicle is slower than its waves). Then it starts at most offset_m + half_line +
    # |speed| (lead_s + |abeam_s|) from a receiver, which its waves cross in lead_s at the latest:
    # lead_s >= (offset_m + half_line + |speed| |abeam_s|) / (wave_speed_mps - |speed|).
    x_mid = float(x.max() + x.min()) / 2
    half_line = float(x.max() - x.min()) / 2
    reach = offset_m + half_line + abs(speed_mps) * abs(abeam_s)
    lead = math.ceil(reach / (wave_speed_mps - abs(speed_mps)) * sampling_hz)
    keep = _band_mask(band, sampling_hz, lead + n_samples)
    scale = strength * _level(out, level)

    source = rng.standard_normal(lead + n_samples)
    _keep_frequencies(source, keep)
    source /= _rms(source)
    emitted = (np.arange(lead + n_samples) - lead) / sampling_hz  # s, the record's clock
    along = x_mid + speed_mps * (emitted - abeam_s)  # the vehicle's position then
    t = np.arange(n_samples) / sampling_hz
    for i, position in enumerate(x.tolist()):
        distance = np.hypot(offset_m, along - position)
        arrival = emitted + distance / wave_speed_mps  # increasing: the vehicle is slower
        out[i] += scale * np.interp(t, arrival, source * np.sqrt(offset_m / distance))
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


def _rms(x: np.ndarray) -> float:
    """The RMS of an array, with no copy of it."""
    return math.sqrt(float(np.vdot(x, x)) / x.size)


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
