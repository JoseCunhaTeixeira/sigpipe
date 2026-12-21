"""Measures of a record's signal: dead, clipped and NaN
traces; amplitudes off the decay with offset; the SNR and the usable band, from a surface-wave
window against a noise window; how far from the shot the traces carry the wave; lateral
coherence; the first breaks, the trigger they point to and the shot's pulse after them; each
trace's spectrum against its neighbours' (a noise record's too)."""

import math
from collections.abc import Sequence
from typing import Annotated

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import correlate, hilbert, medfilt, welch
from scipy.stats import theilslopes

from sigpipe.objects.acquisition.acquisition import known_acquisition
from sigpipe.objects.measures.report import DirectWave
from sigpipe.objects.model import Array, Model, array_schema
from sigpipe.objects.records.stream import Stream

# A sample within this fraction of its trace's peak is at it: a clipped trace's flat top (the
# digitiser's last count, give or take its rounding), never a wave's crest.
CLIP_MARGIN_FRACTION = 1e-3


class Windows(Model):
    """The samples of each trace in the surface-wave window and in the noise window."""

    signal: Annotated[Array, array_schema(2, "boolean")]  # bool, by trace and sample
    noise: Annotated[Array, array_schema(2, "boolean")]  # bool, by trace and sample
    where: str  # which noise window was used


def signal_windows(
    offsets_m: np.ndarray,
    times_s: np.ndarray,
    min_velocity_m_per_s: float,
    max_velocity_m_per_s: float,
    padding_s: float,
    within: np.ndarray | None = None,
) -> Windows | None:
    """The surface-wave window of each trace, between the arrivals at `max_velocity_m_per_s` and
    `min_velocity_m_per_s` (m/s) widened by `padding_s` seconds on both sides, and a noise window:
    before the trigger when the record has samples there, else after the slowest arrival of every
    trace when the record is long enough, else after the slowest arrival of the traces `within` the
    reach (beyond it no trace carries the wave, and none is measured: a long profile's record is
    long enough for its reach); None when it is not."""
    starts_s = offsets_m / max_velocity_m_per_s - padding_s
    stops_s = offsets_m / min_velocity_m_per_s + padding_s
    signal = (times_s[None, :] >= starts_s[:, None]) & (times_s[None, :] <= stops_s[:, None])
    if times_s[0] < -padding_s:
        noise = np.broadcast_to(times_s < 0.0, signal.shape)
        return Windows(signal=signal, noise=np.array(noise), where="before the trigger")
    every = np.ones(offsets_m.size, dtype=bool)
    reached = every
    for traces in (every, within):
        if traces is None or not traces.any():
            continue
        reached = traces
        if (
            times_s[-1] - float(stops_s[traces].max())
            >= (stops_s[traces] - starts_s[traces]).mean()
        ):
            break
    else:
        return None
    after_s = float(stops_s[reached].max())
    noise = np.broadcast_to(times_s > after_s, signal.shape)
    return Windows(
        signal=signal, noise=np.array(noise), where=f"after the slowest arrival, {after_s:.2f} s on"
    )


def dead_clipped_nan(
    amplitudes: np.ndarray, dead_ratio: float, clip_fraction: float
) -> tuple[np.ndarray, ...]:
    """Masks of the dead traces (RMS below `dead_ratio` of the median), the clipped ones (more
    than `clip_fraction` of their samples at their extreme) and those holding NaN."""
    nan = np.asarray(np.isnan(amplitudes).any(axis=1))
    finite = np.nan_to_num(amplitudes)
    rms = np.sqrt(np.mean(finite**2, axis=1))
    dead = rms < dead_ratio * np.median(rms[~nan]) if (~nan).any() else rms <= 0
    peak = np.abs(finite).max(axis=1, keepdims=True)
    at_peak = np.abs(finite) >= (1 - CLIP_MARGIN_FRACTION) * np.where(peak > 0, peak, 1.0)
    clipped = (at_peak.mean(axis=1) > clip_fraction) & ~dead
    return dead, clipped, nan


def rms_decay_outliers(
    rms: np.ndarray,
    offsets_m: np.ndarray,
    usable: np.ndarray,
    mad_count: float,
    factor: float = 2.0,
) -> np.ndarray:
    """Traces whose RMS is far from the fit of log RMS against log offset (the decay with
    distance): by more than `mad_count` median absolute deviations, and by at least `factor`; among
    the usable traces."""
    outliers = np.zeros(rms.size, dtype=bool)
    fit_on = usable & (rms > 0) & (offsets_m > 0)
    if fit_on.sum() < 4:
        return outliers
    x, y = np.log(offsets_m[fit_on]), np.log(rms[fit_on])
    fit = np.asarray(theilslopes(y, x))  # robust: one bad trace does not tilt it
    slope, intercept = fit[0], fit[1]
    residuals = y - (slope * x + intercept)
    mad = np.median(np.abs(residuals - np.median(residuals)))
    limit = max(mad_count * 1.4826 * mad, math.log(factor))
    outliers[fit_on] = np.abs(residuals - np.median(residuals)) > limit
    return outliers


def trace_snrs(
    stream: Stream,
    min_velocity_m_per_s: float,
    max_velocity_m_per_s: float,
    padding_s: float,
    shot_time_s: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Each trace's distance from the shot and its SNR in dB (surface-wave window against noise
    window, see signal_windows), its times from the shot at `shot_time_s` (a record whose time
    origin was left where its file puts the trigger); None when the record leaves no room for a
    noise window."""
    offsets_m = known_acquisition(stream.acquisition).offsets_m
    times_s = stream.times_s - shot_time_s
    windows = signal_windows(
        offsets_m, times_s, min_velocity_m_per_s, max_velocity_m_per_s, padding_s
    )
    if windows is None:
        return None
    return offsets_m, snr_db(np.nan_to_num(stream.amplitudes), windows)


def snr_reach(
    measured: Sequence[tuple[np.ndarray, np.ndarray]], min_snr_db: float, bin_width_m: float
) -> float | None:
    """How far from the shot the traces still carry the wave: over every record's traces
    `measured` (offsets, SNR), binned every `bin_width_m` m from the shot, the distance where the
    bins' median SNR first falls below `min_snr_db`, between the centers of the last bin above and
    the first below; None when no bin falls below."""
    if not measured or bin_width_m <= 0:
        return None
    offsets_m = np.concatenate([one[0] for one in measured])
    snrs_db = np.concatenate([one[1] for one in measured])
    bins = np.floor(offsets_m / bin_width_m).astype(int)
    previous: tuple[float, float] | None = None
    for index in range(int(bins.max()) + 1):
        values = snrs_db[bins == index]
        if values.size == 0:
            continue
        center, median = (index + 0.5) * bin_width_m, float(np.median(values))
        if median < min_snr_db:
            if previous is None:
                return round(center, 2)
            before, above = previous
            return round(before + (above - min_snr_db) / (above - median) * (center - before), 2)
        previous = (center, median)
    return None


def snr_db(amplitudes: np.ndarray, windows: Windows) -> np.ndarray:
    """Each trace's energy per sample in the signal window over the noise window, in dB."""
    signal = energy_per_sample(amplitudes, windows.signal)
    noise = energy_per_sample(amplitudes, windows.noise)
    return 10 * np.log10((signal + 1e-30) / (noise + 1e-30))


def usable_band(
    amplitudes: np.ndarray,
    sampling_frequency_hz: float,
    windows: Windows,
    band_db: float,
    peak_db: float = 20.0,
) -> tuple[float, float] | None:
    """The band of frequencies, around the signal spectrum's peak, where the signal windows'
    spectrum exceeds the noise windows' by `band_db` and stays within `peak_db` of its peak
    among them (a hum's line, as loud in the noise, sets no peak); None when no frequency
    does."""
    spectra = window_spectra(amplitudes, windows, sampling_frequency_hz)
    if spectra is None:
        return None
    frequencies_hz, signal_power, noise_power = spectra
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
    return float(frequencies_hz[low]), float(frequencies_hz[high])


def lateral_coherence(
    amplitudes: np.ndarray, windows: Windows, sampling_frequency_hz: float, max_lag_s: float
) -> tuple[np.ndarray, np.ndarray]:
    """For each pair of neighbouring traces, the peak of their normalized cross-correlation in
    the signal window within `max_lag_s` seconds, and its sign: the coherence, and the polarity."""
    max_lag_sample_count = max(1, round(max_lag_s * sampling_frequency_hz))
    peaks = np.zeros(amplitudes.shape[0] - 1)
    for i in range(amplitudes.shape[0] - 1):
        mask = windows.signal[i] | windows.signal[i + 1]
        # In double precision: squared sums of large samples (a correlation's) overflow single.
        trace, next_trace = amplitudes[i][mask].astype(float), amplitudes[i + 1][mask].astype(float)
        norm = np.sqrt(np.sum(trace**2) * np.sum(next_trace**2))
        if norm <= 0:  # a trace silent there: nothing to correlate
            continue
        full = correlate(trace, next_trace, mode="full") / norm
        center = trace.size - 1
        window = full[max(0, center - max_lag_sample_count) : center + max_lag_sample_count + 1]
        peaks[i] = window[np.argmax(np.abs(window))]
    return np.abs(peaks), np.sign(peaks)


def _envelope(amplitudes: np.ndarray, times_s: np.ndarray) -> np.ndarray:
    """Each trace's envelope, smoothed over 5 ms."""
    span = max(3, round(0.005 / max(float(times_s[1] - times_s[0]), 1e-9)))
    return uniform_filter1d(np.abs(np.asarray(hilbert(amplitudes, axis=1))), span, axis=1)


def first_breaks(
    amplitudes: np.ndarray, times_s: np.ndarray, fraction: float, window_s: float
) -> np.ndarray:
    """Each trace's first break, in two stages: where its envelope (its one-sample spikes taken
    out) last rises through `fraction` of its peak before the peak, the arrival's rise (a noise
    blip before it not taken); then, in the `window_s` seconds before (ten samples at least), its
    last quiet sample, a sample before Maeda's AIC splits it into a quiet start and the rest
    (aic_split). NaN for a dead trace."""
    width = max(10, round(window_s / float(times_s[1] - times_s[0])))
    envelope = np.abs(np.asarray(hilbert(medfilt(amplitudes, (1, 3)), axis=1)))
    breaks_s = np.full(amplitudes.shape[0], np.nan)
    for i, trace in enumerate(amplitudes):
        if not np.any(envelope[i]):
            continue
        peak = int(np.argmax(envelope[i]))
        below = np.flatnonzero(envelope[i, : peak + 1] < fraction * envelope[i, peak])
        rise = int(below[-1]) + 1 if below.size else 0
        start = max(0, rise - width)
        split = aic_split(trace[start : rise + 1])
        if split is not None:
            breaks_s[i] = times_s[max(0, start + split - 1)]
    return breaks_s


def aic_split(trace: np.ndarray) -> int | None:
    """Maeda's AIC onset: the sample splitting `trace` into a start and a rest of least summed
    log variance, each weighed by its length, three samples each at least (the first sample of the
    rest); None for a trace under 8 samples."""
    count = trace.size
    if count < 8:
        return None
    centred = trace - trace[: max(4, count // 20)].mean()  # its offset, for the sums' precision
    sums, squares = np.cumsum(centred), np.cumsum(centred * centred)
    before = np.arange(3, count - 3)
    after = count - before
    variance_before = squares[before - 1] / before - (sums[before - 1] / before) ** 2
    variance_after = (squares[-1] - squares[before - 1]) / after - (
        (sums[-1] - sums[before - 1]) / after
    ) ** 2
    floor = 1e-30 * max(float(squares[-1]) / count, 1e-300)  # a silent part: its log bounded
    aic = before * np.log(np.maximum(variance_before, floor)) + (after - 1) * np.log(
        np.maximum(variance_after, floor)
    )
    return int(before[np.argmin(aic)])


def pulse_durations(
    amplitudes: np.ndarray,
    times_s: np.ndarray,
    breaks_s: np.ndarray,
    ratio: float,
    max_duration_s: float,
) -> np.ndarray:
    """Each trace's pulse, how long its energy lasts from its first break: to where its envelope,
    smoothed over 5 ms, falls back below `ratio` times the peak it reaches within `max_duration_s`
    seconds of the break. NaN without a break, or when it has not fallen back by then."""
    envelope = _envelope(amplitudes, times_s)
    pulses = np.full(amplitudes.shape[0], np.nan)
    for i, (trace, start) in enumerate(zip(envelope, breaks_s, strict=True)):
        if np.isnan(start):
            continue
        after = np.flatnonzero((times_s >= start) & (times_s <= start + max_duration_s))
        if after.size < 2:
            continue
        peak = after[np.argmax(trace[after])]
        fallen = after[(after > peak) & (trace[after] < ratio * trace[peak])]
        if fallen.size:
            pulses[i] = float(times_s[fallen[0]] - start)
    return pulses


def trigger_shift(
    breaks_s: np.ndarray, offsets_m: np.ndarray, nearest_count: int | None = None
) -> DirectWave | None:
    """The first breaks fitted as t = trigger_error_s + offset / velocity, robustly (Theil-Sen): a
    DirectWave (the trigger's error, the velocity, the breaks' scatter about the line, as 1.4826
    x their median absolute deviation); None with fewer than 4 breaks. With `nearest_count`,
    that many breaks nearest the shot alone: the direct wave's, whose line runs through the shot
    (farther, a refractor's head wave arrives first, its line crossing the shot's time at its
    intercept time, no trigger's). Without, every break, spanning half the offsets at least (a
    noisy far half fakes a shift)."""
    valid = ~np.isnan(breaks_s)
    if nearest_count is not None:
        chosen = [i for i in np.argsort(offsets_m) if valid[i]][:nearest_count]
        valid = np.zeros(breaks_s.size, dtype=bool)
        valid[chosen] = True
    if valid.sum() < 4:
        return None
    span_m = offsets_m[valid].max() - offsets_m[valid].min()
    if nearest_count is None and span_m < 0.5 * (offsets_m.max() - offsets_m.min()):
        return None
    fit = np.asarray(theilslopes(breaks_s[valid], offsets_m[valid]))
    slowness_s_per_m, trigger_error_s = float(fit[0]), float(fit[1])
    if slowness_s_per_m <= 0:
        return None
    residuals_s = breaks_s[valid] - (trigger_error_s + slowness_s_per_m * offsets_m[valid])
    scatter_s = float(1.4826 * np.median(np.abs(residuals_s - np.median(residuals_s))))
    return DirectWave(
        trigger_error_s=trigger_error_s,
        velocity_m_per_s=float(1 / slowness_s_per_m),
        scatter_s=scatter_s,
    )


def energy_per_sample(amplitudes: np.ndarray, mask: np.ndarray) -> np.ndarray:
    counts = mask.sum(axis=1)
    energy = np.sum(np.where(mask, amplitudes, 0.0) ** 2, axis=1)
    return np.where(counts > 0, energy / np.maximum(counts, 1), 0.0)


def window_spectra(
    amplitudes: np.ndarray, windows: Windows, sampling_frequency_hz: float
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
    frequencies_hz = np.fft.rfftfreq(sample_count, d=1 / sampling_frequency_hz)
    return frequencies_hz, signal_power / counted, noise_power / counted


def _tapered_power(samples: np.ndarray, taper: np.ndarray, sample_count: int) -> np.ndarray:
    """`samples` tapered and zero-padded to `sample_count`: their power spectrum per sample."""
    return np.abs(np.fft.rfft(samples * taper, n=sample_count)) ** 2 / float(np.sum(taper**2))


def spectral_deviations(
    amplitudes: np.ndarray,
    sampling_frequency_hz: float,
    band_hz: tuple[float, float],
    neighbour_count: int,
    drop_db: float,
    usable: np.ndarray | None = None,
    shape: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Each trace's power spectrum (Welch's, 1 s pieces) against the median of its
    `neighbour_count` neighbours on each side that are `usable`, over `band_hz` (Hz): how far it
    sits from theirs, the median of |10 log10(its / theirs)| (dB: a gain or a response of its
    own), and the fraction of the band where it falls more than `drop_db` below theirs (a dead
    band). With `shape`, each spectrum's own level taken out first: a shot's traces, louder the
    nearer, compared by their shapes. NaN for a trace not `usable`, with no usable neighbour,
    or no frequency in `band_hz`."""
    trace_count = amplitudes.shape[0]
    usable = np.ones(trace_count, dtype=bool) if usable is None else usable
    segment_sample_count = min(amplitudes.shape[1], max(8, round(sampling_frequency_hz)))
    frequencies_hz, power = welch(
        amplitudes, fs=sampling_frequency_hz, nperseg=segment_sample_count, axis=1
    )
    inside = (frequencies_hz >= band_hz[0]) & (frequencies_hz <= band_hz[1])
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
