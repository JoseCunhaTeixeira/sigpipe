"""Measures of a record's signal: dead, clipped and NaN
traces; amplitudes off the decay with offset; the SNR and the usable band, from a surface-wave
window against a noise window; how far from the shot the traces carry the wave; lateral
coherence; the first breaks, the trigger they point to and the shot's pulse after them; each
trace's spectrum against its neighbours' (a noise record's too)."""

import math
from collections.abc import Sequence

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import correlate, hilbert, welch
from scipy.stats import theilslopes

from sigpipe.objects.measures.report import DirectWave
from sigpipe.objects.model import Array, Model
from sigpipe.objects.records.stream import Stream


class Windows(Model):
    """The samples of each trace in the surface-wave window and in the noise window."""

    signal: Array  # bool, by trace and sample
    noise: Array  # bool, by trace and sample
    where: str  # which noise window was used


def signal_windows(
    offsets: np.ndarray,
    times: np.ndarray,
    min_velocity: float,
    max_velocity: float,
    padding: float,
    within: np.ndarray | None = None,
) -> Windows | None:
    """The surface-wave window of each trace, between the arrivals at `max_velocity` and
    `min_velocity` (m/s) widened by `padding` seconds on both sides, and a noise window: before
    the trigger when the record has samples there, else after the slowest arrival of every trace
    when the record is long enough, else after the slowest arrival of the traces `within` the
    reach (beyond it no trace carries the wave, and none is measured: a long line's record is
    long enough for its reach); None when it is not."""
    starts = offsets / max_velocity - padding
    stops = offsets / min_velocity + padding
    signal = (times[None, :] >= starts[:, None]) & (times[None, :] <= stops[:, None])
    if times[0] < -padding:
        noise = np.broadcast_to(times < 0.0, signal.shape)
        return Windows(signal=signal, noise=np.array(noise), where="before the trigger")
    every = np.ones(offsets.size, dtype=bool)
    reached = every
    for traces in (every, within):
        if traces is None or not traces.any():
            continue
        reached = traces
        if times[-1] - float(stops[traces].max()) >= (stops[traces] - starts[traces]).mean():
            break
    else:
        return None
    after = float(stops[reached].max())
    noise = np.broadcast_to(times > after, signal.shape)
    return Windows(
        signal=signal, noise=np.array(noise), where=f"after the slowest arrival, {after:.2f} s on"
    )


def dead_clipped_nan(
    amplitudes: np.ndarray, dead_ratio: float, clip_share: float
) -> tuple[np.ndarray, ...]:
    """Masks of the dead traces (RMS below `dead_ratio` of the median), the clipped ones (more
    than `clip_share` of their samples at their extreme) and those holding NaN."""
    nan = np.asarray(np.isnan(amplitudes).any(axis=1))
    finite = np.nan_to_num(amplitudes)
    rms = np.sqrt(np.mean(finite**2, axis=1))
    dead = rms < dead_ratio * np.median(rms[~nan]) if (~nan).any() else rms == 0
    peak = np.abs(finite).max(axis=1, keepdims=True)
    at_peak = np.abs(finite) >= (1 - 1e-3) * np.where(peak > 0, peak, 1.0)
    clipped = (at_peak.mean(axis=1) > clip_share) & ~dead
    return dead, clipped, nan


def rms_decay_outliers(
    rms: np.ndarray, offsets: np.ndarray, usable: np.ndarray, mad_count: float, factor: float = 2.0
) -> np.ndarray:
    """Traces whose RMS is far from the fit of log RMS against log offset (the decay with
    distance): by more than `mad_count` median absolute deviations, and by at least `factor`; among
    the usable traces."""
    outliers = np.zeros(rms.size, dtype=bool)
    fit_on = usable & (rms > 0) & (offsets > 0)
    if fit_on.sum() < 4:
        return outliers
    x, y = np.log(offsets[fit_on]), np.log(rms[fit_on])
    fit = np.asarray(theilslopes(y, x))  # robust: one bad trace does not tilt it
    slope, intercept = fit[0], fit[1]
    residuals = y - (slope * x + intercept)
    mad = np.median(np.abs(residuals - np.median(residuals)))
    limit = max(mad_count * 1.4826 * mad, math.log(factor))
    outliers[fit_on] = np.abs(residuals - np.median(residuals)) > limit
    return outliers


def trace_snrs(
    stream: Stream, min_velocity: float, max_velocity: float, padding: float, shot_time: float
) -> tuple[np.ndarray, np.ndarray] | None:
    """Each trace's distance from the shot and its SNR in dB (surface-wave window against noise
    window, see signal_windows), its times from the shot at `shot_time` (a record whose time
    origin was left where its file puts the trigger); None when the record leaves no room for a
    noise window."""
    offsets = stream.acquisition.offsets
    times = stream.times - shot_time
    windows = signal_windows(offsets, times, min_velocity, max_velocity, padding)
    if windows is None:
        return None
    return offsets, snr_db(np.nan_to_num(stream.amplitudes), windows)


def snr_reach(
    measured: Sequence[tuple[np.ndarray, np.ndarray]], min_snr_db: float, bin_width: float
) -> float | None:
    """How far from the shot the traces still carry the wave: over every record's traces
    `measured` (offsets, SNR), binned every `bin_width` m from the shot, the distance where the
    bins' median SNR first falls below `min_snr_db`, between the centres of the last bin above and
    the first below; None when no bin falls below."""
    if not measured or bin_width <= 0:
        return None
    offsets = np.concatenate([one[0] for one in measured])
    snrs = np.concatenate([one[1] for one in measured])
    bins = np.floor(offsets / bin_width).astype(int)
    previous: tuple[float, float] | None = None
    for index in range(int(bins.max()) + 1):
        values = snrs[bins == index]
        if values.size == 0:
            continue
        centre, median = (index + 0.5) * bin_width, float(np.median(values))
        if median < min_snr_db:
            if previous is None:
                return round(centre, 2)
            before, above = previous
            return round(before + (above - min_snr_db) / (above - median) * (centre - before), 2)
        previous = (centre, median)
    return None


def snr_db(amplitudes: np.ndarray, windows: Windows) -> np.ndarray:
    """Each trace's energy per sample in the signal window over the noise window, in dB."""
    signal = energy_per_sample(amplitudes, windows.signal)
    noise = energy_per_sample(amplitudes, windows.noise)
    return 10 * np.log10((signal + 1e-30) / (noise + 1e-30))


def usable_band(
    amplitudes: np.ndarray,
    sampling_frequency: float,
    windows: Windows,
    band_db: float,
    peak_db: float = 20.0,
) -> tuple[float, float] | None:
    """The band of frequencies, around the signal spectrum's peak, where the signal windows'
    spectrum exceeds the noise windows' by `band_db` and stays within `peak_db` of its peak
    among them (a hum's line, as loud in the noise, sets no peak); None when no frequency
    does."""
    spectra = window_spectra(amplitudes, windows, sampling_frequency)
    if spectra is None:
        return None
    frequencies, signal_power, noise_power = spectra
    above = 10 * np.log10((signal_power + 1e-30) / (noise_power + 1e-30)) > band_db
    if not above.any():
        return None
    peak_power = float(signal_power[above].max())
    above &= 10 * np.log10((signal_power + 1e-30) / (peak_power + 1e-30)) > -peak_db
    peak = int(np.argmax(np.where(above, signal_power, -np.inf)))
    low = peak
    while low > 0 and above[low - 1]:
        low -= 1
    high = peak
    while high < above.size - 1 and above[high + 1]:
        high += 1
    return float(frequencies[low]), float(frequencies[high])


def lateral_coherence(
    amplitudes: np.ndarray, windows: Windows, sampling_frequency: float, max_lag: float
) -> tuple[np.ndarray, np.ndarray]:
    """For each pair of neighbouring traces, the peak of their normalized cross-correlation in
    the signal window within `max_lag` seconds, and its sign: the coherence, and the polarity."""
    max_lag_sample_count = max(1, round(max_lag * sampling_frequency))
    peaks = np.zeros(amplitudes.shape[0] - 1)
    for i in range(amplitudes.shape[0] - 1):
        mask = windows.signal[i] | windows.signal[i + 1]
        # In double precision: squared sums of large samples (a correlation's) overflow single.
        trace, next_trace = amplitudes[i][mask].astype(float), amplitudes[i + 1][mask].astype(float)
        norm = np.sqrt(np.sum(trace**2) * np.sum(next_trace**2))
        if norm == 0:
            continue
        full = correlate(trace, next_trace, mode="full") / norm
        centre = trace.size - 1
        window = full[max(0, centre - max_lag_sample_count) : centre + max_lag_sample_count + 1]
        peaks[i] = window[np.argmax(np.abs(window))]
    return np.abs(peaks), np.sign(peaks)


def _envelope(amplitudes: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Each trace's envelope, smoothed over 5 ms."""
    span = max(3, round(0.005 / max(float(times[1] - times[0]), 1e-9)))
    return uniform_filter1d(np.abs(np.asarray(hilbert(amplitudes, axis=1))), span, axis=1)


def first_breaks(
    amplitudes: np.ndarray, times: np.ndarray, windows: Windows, ratio: float
) -> np.ndarray:
    """Each trace's first break: where its envelope, smoothed over 5 ms, first rises above
    `ratio` times its noise RMS; NaN when it never does."""
    noise_rms = np.sqrt(energy_per_sample(amplitudes, windows.noise))
    envelope = _envelope(amplitudes, times)
    breaks = np.full(amplitudes.shape[0], np.nan)
    for i, trace in enumerate(envelope):
        above = np.flatnonzero(trace > ratio * noise_rms[i])
        if above.size:
            breaks[i] = times[above[0]]
    return breaks


def pulse_durations(
    amplitudes: np.ndarray, times: np.ndarray, breaks: np.ndarray, ratio: float, max_duration: float
) -> np.ndarray:
    """Each trace's pulse, how long its energy lasts from its first break: to where its envelope,
    smoothed over 5 ms, falls back below `ratio` times the peak it reaches within `max_duration`
    seconds of the break. NaN without a break, or when it has not fallen back by then."""
    envelope = _envelope(amplitudes, times)
    pulses = np.full(amplitudes.shape[0], np.nan)
    for i, (trace, start) in enumerate(zip(envelope, breaks, strict=True)):
        if np.isnan(start):
            continue
        after = np.flatnonzero((times >= start) & (times <= start + max_duration))
        if after.size < 2:
            continue
        peak = after[np.argmax(trace[after])]
        fallen = after[(after > peak) & (trace[after] < ratio * trace[peak])]
        if fallen.size:
            pulses[i] = float(times[fallen[0]] - start)
    return pulses


def trigger_shift(
    breaks: np.ndarray, offsets: np.ndarray, nearest_count: int | None = None
) -> DirectWave | None:
    """The first breaks fitted as t = trigger_error + offset / velocity, robustly (Theil-Sen): a
    DirectWave (the trigger's error, the velocity, the breaks' scatter about the line, as 1.4826
    x their median absolute deviation); None with fewer than 4 breaks. With `nearest_count`,
    that many breaks nearest the shot alone: the direct wave's, whose line runs through the shot
    (farther, a refractor's head wave arrives first, its line crossing the shot's time at its
    intercept time, no trigger's). Without, every break, spanning half the offsets at least (a
    noisy far half fakes a shift)."""
    valid = ~np.isnan(breaks)
    if nearest_count is not None:
        chosen = [i for i in np.argsort(offsets) if valid[i]][:nearest_count]
        valid = np.zeros(breaks.size, dtype=bool)
        valid[chosen] = True
    if valid.sum() < 4:
        return None
    span = offsets[valid].max() - offsets[valid].min()
    if nearest_count is None and span < 0.5 * (offsets.max() - offsets.min()):
        return None
    fit = np.asarray(theilslopes(breaks[valid], offsets[valid]))
    slowness, trigger_error = float(fit[0]), float(fit[1])
    if slowness <= 0:
        return None
    residuals = breaks[valid] - (trigger_error + slowness * offsets[valid])
    scatter = float(1.4826 * np.median(np.abs(residuals - np.median(residuals))))
    return DirectWave(trigger_error=trigger_error, velocity=float(1 / slowness), scatter=scatter)


def energy_per_sample(amplitudes: np.ndarray, mask: np.ndarray) -> np.ndarray:
    counts = mask.sum(axis=1)
    energy = np.sum(np.where(mask, amplitudes, 0.0) ** 2, axis=1)
    return np.where(counts > 0, energy / np.maximum(counts, 1), 0.0)


def window_spectra(
    amplitudes: np.ndarray, windows: Windows, sampling_frequency: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """The traces' mean power spectra in their surface-wave window and in their noise window,
    per sample, at one resolution: each trace's noise window cut in pieces as long as its
    surface-wave window (half overlapping), each piece and the window tapered (Hann) and
    zero-padded to the record's length, the pieces averaged. A short window cannot resolve a
    line (a hum's): its lobe spreads over 2 / its length on each side; compared with the long
    noise window's sharp line, its sides would seem signal. None without a trace holding both."""
    sample_count = amplitudes.shape[1]
    signal_power = np.zeros(sample_count // 2 + 1)
    noise_power = np.zeros(sample_count // 2 + 1)
    counted = 0
    for trace, in_signal, in_noise in zip(amplitudes, windows.signal, windows.noise, strict=True):
        signal_at = np.flatnonzero(in_signal)
        noise_at = np.flatnonzero(in_noise)
        length = min(signal_at.size, noise_at.size)
        if signal_at.size < 2 or length < 2:
            continue
        taper = np.hanning(signal_at.size)
        signal_power += _tapered_power(trace[signal_at], taper, sample_count)
        # A noise window shorter than the surface-wave window (before an early trigger): one
        # piece of it, as long as it is.
        piece = np.hanning(length)
        starts = range(0, noise_at.size - length + 1, max(1, length // 2))
        noise_power += np.mean(
            [
                _tapered_power(trace[noise_at[start : start + length]], piece, sample_count)
                for start in starts
            ],
            axis=0,
        )
        counted += 1
    if counted == 0:
        return None
    frequencies = np.fft.rfftfreq(sample_count, d=1 / sampling_frequency)
    return frequencies, signal_power / counted, noise_power / counted


def _tapered_power(samples: np.ndarray, taper: np.ndarray, sample_count: int) -> np.ndarray:
    """`samples` tapered and zero-padded to `sample_count`: their power spectrum per sample."""
    return np.abs(np.fft.rfft(samples * taper, n=sample_count)) ** 2 / float(np.sum(taper**2))


def spectral_deviations(
    amplitudes: np.ndarray,
    sampling_frequency: float,
    band: tuple[float, float],
    neighbour_count: int,
    drop_db: float,
    usable: np.ndarray | None = None,
    shape: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Each trace's power spectrum (Welch's, 1 s pieces) against the median of its
    `neighbour_count` neighbours on each side that are `usable`, over `band` (Hz): how far it
    sits from theirs, the median of |10 log10(its / theirs)| (dB: a gain or a response of its
    own), and the share of the band where it falls more than `drop_db` below theirs (a dead
    band). With `shape`, each spectrum's own level taken out first: a shot's traces, louder the
    nearer, compared by their shapes. NaN for a trace not `usable`, with no usable neighbour,
    or no frequency in `band`."""
    trace_count = amplitudes.shape[0]
    usable = np.ones(trace_count, dtype=bool) if usable is None else usable
    segment_sample_count = min(amplitudes.shape[1], max(8, round(sampling_frequency)))
    frequencies, power = welch(
        amplitudes, fs=sampling_frequency, nperseg=segment_sample_count, axis=1
    )
    inside = (frequencies >= band[0]) & (frequencies <= band[1])
    deviation = np.full(trace_count, np.nan)
    dropped = np.full(trace_count, np.nan)
    if not inside.any():
        return deviation, dropped
    level = 10 * np.log10(np.maximum(power[:, inside], 1e-30))
    if shape:
        level -= np.median(level, axis=1, keepdims=True)
    for i in range(trace_count):
        if not usable[i]:
            continue
        around = [
            j
            for j in range(max(0, i - neighbour_count), min(trace_count, i + neighbour_count + 1))
            if j != i and usable[j]
        ]
        if not around:
            continue
        difference = level[i] - np.median(level[around], axis=0)
        deviation[i] = float(np.median(np.abs(difference)))
        dropped[i] = float(np.mean(difference < -drop_db))
    return deviation, dropped
