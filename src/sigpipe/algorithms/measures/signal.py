"""The measures of a signal (of a record, or of a window's stacked correlations), one definition
for whoever reads them: each measure with the object it
describes (`of`: the signal, or its spectrum) and what it covers (`over`: which traces, which
window), judged against its limit. A record's with a shot, and a virtual shot's (the stacked
correlations, their source a receiver), alike; a noise record's, its traces only.

What a dispersion image is made of decides what is measured: the phase shift divides each trace's
spectrum by its own amplitude, so a filter common to the traces cannot change the image, nor a
common delay (the trigger) when nothing is muted. The SNR and the coherence are measured in the
signal's usable band (the frequencies where its surface waves stand over its noise), the noise and
the arrivals on the record before its muting."""

from collections.abc import Callable, Collection, Sequence
from typing import Literal

import numpy as np
from scipy.signal import butter, sosfiltfilt

from sigpipe.algorithms.measures.traces import (
    Windows,
    dead_clipped_nan,
    first_breaks,
    lateral_coherence,
    pulse_durations,
    rms_decay_outliers,
    signal_windows,
    snr_db,
    snr_reach,
    spectral_deviations,
    trigger_shift,
    usable_band,
)
from sigpipe.objects.measures.limits import SignalLimits
from sigpipe.objects.measures.report import Measure, SignalReport, number_text
from sigpipe.objects.model import Float32Array, Float64Array, Model
from sigpipe.objects.records.selection import Selection
from sigpipe.objects.records.stream import Stream

# What a signal is measured from: a shot at a known time (a record), a virtual shot (stacked
# correlations: their source a receiver, its own trace aside), or none (a noise record).
Source = Literal["shot", "virtual", "none"]


def measure_signal(
    stream: Stream,
    limits: SignalLimits,
    *,
    source: Source,
    shot_time: float,
    applied_shift: float | None = None,
    excluded: Collection[int] = (),
    reach: float | None = None,
    before_muting: tuple[Stream, float] | None = None,
    spectra: bool = False,
    records_muted: bool = False,
    image_band: tuple[float, float] | None = None,
) -> SignalReport:
    """`stream`'s measures against `limits`. Its traces `excluded` already (receiver indices)
    are left out of every measure; the decay with offset, the SNR, the usable band and the
    lateral coherence are measured on the traces within `reach` of the source (the line's
    reach, beyond which the traces carry no wave; a virtual source's own trace aside), and the
    record is long enough when it leaves them room for a noise window. Times from the source at
    `shot_time`; `applied_shift`, the shift the muting applied (None: off). The SNR and the
    coherence are measured in the usable band (as a filter to it would, which changes no image),
    within the band the dispersion images use (`image_band`: the dispersion's min_frequency and
    max_frequency); the noise, the usable band, the first breaks and the shot's pulse on the
    record before its muting (`before_muting`: it, and where its shot is on it), when muted. With
    `spectra`, the traces off their neighbours' spectra, reported. A virtual shot (stacked
    correlations) is measured as a shot, each lag scaled for the samples it sums;
    `records_muted`: its records muted before they were correlated, its SNR and band not
    measured without the correlations of the records before their muting (`before_muting`)."""
    amplitudes = stream.amplitudes
    trace_count = amplitudes.shape[0]
    left_out = _left_out(trace_count, excluded)
    dead, clipped, nan = (
        mask & ~left_out
        for mask in dead_clipped_nan(amplitudes, limits.dead_ratio, limits.clip_share)
    )
    bad = dead | clipped | nan | left_out
    considered = f"{_traces(int((~left_out).sum()), trace_count)}" + (
        f" ({int(left_out.sum())} left out)" if left_out.any() else ""
    )
    measures = [
        Measure(
            name=name,
            value=int(mask.sum()),
            threshold=0,
            bound="max",
            passed=not mask.any(),
            unit="",
            of="signal",
            over=considered,
        )
        for name, mask in (("dead_traces", dead), ("clipped_traces", clipped), ("nan_traces", nan))
    ]
    if spectra:
        off, judged = spectral_outliers(
            stream,
            limits,
            excluded,
            shots=source != "none",
            near_trace_count=_near_traces(source, limits),
        )
        spectra_band = (
            limits.spectra_min_frequency,
            limits.spectra_max_frequency_share * stream.sampling_frequency / 2,
        )
        measures.append(
            Measure(
                name="spectral_outliers",
                value=int(off.sum()),
                passed=True,
                unit="",
                of="spectrum",
                over=f"{_traces(int(judged.sum()), trace_count)}, "
                f"{number_text(spectra_band[0])}-{number_text(spectra_band[1])} Hz"
                + (", their shapes" if source != "none" else ""),
            )
        )

    if source == "none":
        return SignalReport(measures=tuple(measures), reach=reach)
    offsets = stream.acquisition.offsets
    within = _within(offsets, reach)
    if source == "virtual":
        within &= offsets > 0  # the virtual source's own trace: its autocorrelation
    # Times from the shot where it should be: its windows on its arrivals, muted or not.
    times = stream.times - shot_time
    windows = signal_windows(
        offsets,
        times,
        limits.min_group_velocity,
        limits.max_group_velocity,
        limits.window_padding,
        within,
    )
    if windows is None:
        return SignalReport(measures=tuple(measures), reach=reach)

    # In double precision: a correlation's samples are products of traces, and their squares'
    # sums overflow a record's single precision.
    scale = _lags_scaled if source == "virtual" else _as_is
    finite = scale(np.nan_to_num(np.asarray(amplitudes, dtype=float)))
    outliers = np.zeros(trace_count, dtype=bool)
    if source == "shot":
        # Reported, not left out: a trace off the decay in this record alone (the one nearest
        # the shot, where the fitted decay overshoots; a burst of noise) is no bad geophone.
        # The line judges each receiver over every record (judge_receivers). The record's own
        # measures leave them out.
        rms = np.sqrt(np.mean(finite**2, axis=1))
        outliers, fitted = _off_decay(
            rms, offsets, ~(dead | clipped | nan), within, left_out, limits
        )
        measures.append(
            Measure(
                name="rms_outliers",
                value=int(outliers.sum()),
                passed=True,
                unit="",
                of="signal",
                over=f"{_traces(int(fitted.sum()), trace_count)} alive" + _reach(reach, within),
            )
        )
    usable = ~(bad | outliers)
    measured = usable & within if (usable & within).any() else usable
    unmuted = _unmuted(before_muting, finite, times, windows, offsets, limits, within, scale)
    noise = unmuted.windows
    # A virtual shot of muted records without their correlations before the muting: its noise
    # window zeroed, its SNR hundreds of dB whatever the data.
    zeroed = source == "virtual" and records_muted and not unmuted.muted
    over = f"{_traces(int(measured.sum()), trace_count)}" + _reach(reach, within)
    if source == "virtual":
        over += ", the virtual source's own aside, each lag scaled for the samples it sums"
    noise_window = noise.where + (", before the muting" if unmuted.muted else "")
    found = (
        usable_band(
            unmuted.amplitudes[measured],
            stream.sampling_frequency,
            Windows(signal=noise.signal[measured], noise=noise.noise[measured], where=noise.where),
            limits.band_db,
            limits.peak_db,
        )
        if measured.any() and not zeroed
        else None
    )
    band = found if found is not None and found[1] - found[0] >= limits.min_bandwidth else None
    # The part of it the dispersion images use: above it, a record's near-source energy no image
    # uses, where neighbouring traces agree less.
    imaged_band = _imaged(band, image_band, limits.min_bandwidth)
    # The SNR and the coherence in that band, as a filter to it would give them: a filter common
    # to the traces changes no dispersion image, so neither may it change these measures.
    snr = snr_db(_band_passed(unmuted.amplitudes, stream.sampling_frequency, imaged_band), noise)
    median_snr_db = float(np.median(snr[measured])) if measured.any() else float("nan")
    snr_ok = zeroed or median_snr_db >= limits.min_snr_db
    within = " within the images'" if image_band is not None else ""
    in_band = (
        f"in its usable band{within}, {number_text(imaged_band[0])}-{number_text(imaged_band[1])} Hz"
        if imaged_band is not None
        else f"its whole spectrum, no usable band{within}"
    )
    not_measured = "not measured: its records muted before correlating, their noise zeroed"
    measures.append(
        Measure(
            name="snr_db",
            value=None if zeroed else _finite(median_snr_db),
            threshold=limits.min_snr_db,
            bound="min",
            passed=snr_ok,
            unit="dB",
            of="signal",
            over=not_measured if zeroed else f"{over}; {in_band}; noise {noise_window}",
        )
    )
    measures.append(
        Measure(
            name="usable_band_hz",
            value=None if found is None else _finite(found[1] - found[0]),
            threshold=limits.min_bandwidth,
            bound="min",
            passed=zeroed or imaged_band is not None,
            unit="Hz",
            of="spectrum",
            over=not_measured
            if zeroed
            else f"{over}; {limits.band_db:g} dB over the noise {noise_window}"
            + (
                f"; reaching the images' band, {number_text(image_band[0])}-{number_text(image_band[1])} Hz"
                if image_band is not None
                else ""
            ),
        )
    )
    max_lag = (  # s
        float(np.diff(np.sort(offsets)).min()) / limits.min_group_velocity
        if offsets.size > 1
        else 0.0
    )
    coherence, _ = lateral_coherence(
        _band_passed(finite, stream.sampling_frequency, imaged_band),
        windows,
        stream.sampling_frequency,
        max_lag,
    )
    # Within the reach too: pairs of noise traces beyond it are not the record's fault.
    pair_ok = measured[:-1] & measured[1:]
    median_coherence = float(np.median(coherence[pair_ok])) if pair_ok.any() else float("nan")
    measures.append(
        Measure(
            name="lateral_coherence",
            value=_finite(median_coherence),
            threshold=limits.min_coherence,
            bound="min",
            passed=median_coherence >= limits.min_coherence,
            unit="",
            of="signal",
            over=f"{int(pair_ok.sum())} pairs of neighbouring traces, in the surface-wave window"
            + (f", in its usable band{within}" if imaged_band is not None else ""),
        )
    )
    if source == "virtual":
        return SignalReport(
            measures=tuple(measures),
            noise_window=noise_window,
            median_snr_db=None if zeroed else _finite(median_snr_db),
            usable_band=band,
            imaged_band=imaged_band,
            median_coherence=_finite(median_coherence),
            reach=reach,
        )

    # The arrivals on the record before its muting: a mute zeroes what comes before the fastest
    # arrival, and a first break on it is the mute's edge.
    arrivals = unmuted.muted or applied_shift is None
    breaks = (
        first_breaks(unmuted.amplitudes, unmuted.times, noise, limits.first_break_ratio)
        if arrivals
        else np.full(trace_count, np.nan)
    )
    # Only the traces whose own SNR passes: a noisy trace's envelope crosses the threshold on
    # noise, early or late.
    breaks[~usable | (snr < limits.min_snr_db)] = np.nan
    # The shot's pulse: how long its energy lasts after the first break, the median over the traces
    # nearest the shot that show one; the width a mute keeps after the slowest arrival.
    pulse_duration: float | None = None
    if arrivals:
        pulses = pulse_durations(
            unmuted.amplitudes,
            unmuted.times,
            breaks,
            limits.pulse_ratio,
            limits.max_pulse_duration,
        )
        nearest = [i for i in np.argsort(offsets) if np.isfinite(pulses[i])]
        found_pulse = (
            float(np.median(pulses[nearest[: limits.pulse_trace_count]])) if nearest else None
        )
        pulse_duration = _finite(found_pulse)
        measures.append(
            Measure(
                name="pulse_s",
                value=pulse_duration,
                passed=True,
                unit="s",
                of="signal",
                over=f"the {min(len(nearest), limits.pulse_trace_count)} traces nearest the shot "
                "showing one" + (", before the muting" if unmuted.muted else ""),
            )
        )
    # The trigger from the breaks nearest the shot: the direct wave's line runs through the
    # shot (farther, a refractor's head wave arrives first, its intercept no trigger's). Their
    # scatter about a line through every break: per-trace delays, which no correction fixes.
    # Without four breaks, or on a noisy record whose breaks come late, neither is measured,
    # nor wrong.
    direct_wave = (
        trigger_shift(breaks, offsets, nearest_count=limits.trigger_trace_count) if snr_ok else None
    )
    every = trigger_shift(breaks, offsets) if snr_ok else None
    trigger_error = None if direct_wave is None else direct_wave.trigger_error
    first_break_scatter = None if every is None else every.scatter
    break_count = int(np.isfinite(breaks).sum())
    before = ", before the muting" if unmuted.muted else ""
    error_over = (
        f"the first breaks of the {min(break_count, limits.trigger_trace_count)} traces nearest "
        f"the shot whose SNR passes{before}"
    )
    # The trigger is the muting's: unmuted, a common delay changes no image, reported.
    muted = applied_shift is not None
    measures += [
        Measure(
            name="trigger_error_s",
            value=_finite(trigger_error),
            threshold=limits.max_trigger_error if muted else None,
            bound="max" if muted else None,
            passed=not muted
            or trigger_error is None
            or abs(trigger_error) <= limits.max_trigger_error,
            unit="s",
            of="signal",
            over=error_over,
        ),
        Measure(
            name="trigger_scatter_s",
            value=_finite(first_break_scatter),
            threshold=limits.max_trigger_scatter,
            bound="max",
            passed=first_break_scatter is None or first_break_scatter <= limits.max_trigger_scatter,
            unit="s",
            of="signal",
            over=f"the first breaks of the {break_count} traces whose SNR passes{before}",
        ),
    ]
    return SignalReport(
        measures=tuple(measures),
        noise_window=noise_window,
        median_snr_db=_finite(median_snr_db),
        usable_band=band,
        imaged_band=imaged_band,
        median_coherence=_finite(median_coherence),
        direct_wave=direct_wave,
        first_break_scatter=first_break_scatter,
        pulse_duration=pulse_duration,
        reach=reach,
    )


def line_reach(
    trace_snrs: Sequence[tuple[np.ndarray, np.ndarray]], limits: SignalLimits, span: float
) -> float | None:
    """How far from the shots the line's traces still carry the wave: each trace's SNR over
    every record (`trace_snrs`: each record's traces' distances from its shot and their SNRs,
    before its muting, as the measures' trace_snrs gives them), binned every fifteenth of the
    line (`span`, m), where their median falls under `reach_snr_db` (snr_reach); None when it
    never does."""
    return snr_reach(trace_snrs, limits.reach_snr_db, span / 15) if span > 0 else None


def selection_measures(selection: Selection, limits: SignalLimits) -> tuple[Measure, ...]:
    """A passive window's fk segment selection (as its job saved it), measured: the segments it
    judged, the share it kept (at least min_fk_kept_share), those it flipped."""
    over = f"the window's {selection.segment_count} segments, |f-k ratio| > {selection.threshold:g}"
    return (
        Measure(
            name="fk_segments",
            value=selection.segment_count,
            passed=True,
            unit="",
            of="selection",
            over=over,
        ),
        Measure(
            name="fk_kept",
            value=round(selection.kept_share, 4),
            threshold=limits.min_fk_kept_share,
            bound="min",
            passed=selection.kept_share >= limits.min_fk_kept_share,
            unit="",
            of="selection",
            over=over,
        ),
        Measure(
            name="fk_flipped",
            value=selection.flipped_count,
            passed=True,
            unit="",
            of="selection",
            over=over,
        ),
    )


def decay_outliers(
    stream: Stream,
    limits: SignalLimits,
    excluded: Collection[int] = (),
    reach: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The record's traces off the decay with offset (receiver indices as a mask), and those
    judged for it: alive, within `reach` of the shot, not `excluded`."""
    amplitudes = stream.amplitudes
    left_out = _left_out(amplitudes.shape[0], excluded)
    dead, clipped, nan = dead_clipped_nan(amplitudes, limits.dead_ratio, limits.clip_share)
    offsets = stream.acquisition.offsets
    rms = np.sqrt(np.mean(np.nan_to_num(amplitudes) ** 2, axis=1))
    return _off_decay(
        rms, offsets, ~(dead | clipped | nan), _within(offsets, reach), left_out, limits
    )


def spectral_outliers(
    stream: Stream,
    limits: SignalLimits,
    excluded: Collection[int] = (),
    shots: bool = False,
    near_trace_count: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The traces off their neighbours' spectra (a gain or a response of their own, a dead
    band), and those judged: a noise record's by level and shape, a shot's by shape alone with
    the `near_trace_count` traces nearest its shot aside (its limits' by default); the traces
    `excluded`, dead, clipped or NaN neither judged nor compared with."""
    amplitudes = stream.amplitudes
    dead, clipped, nan = dead_clipped_nan(amplitudes, limits.dead_ratio, limits.clip_share)
    usable = ~(dead | clipped | nan | _left_out(amplitudes.shape[0], excluded))
    if shots:
        offsets = stream.acquisition.offsets
        aside = limits.spectra_near_trace_count if near_trace_count is None else near_trace_count
        usable[np.argsort(offsets)[:aside]] = False
    band = (
        limits.spectra_min_frequency,
        limits.spectra_max_frequency_share * stream.sampling_frequency / 2,
    )
    deviation, dropped = spectral_deviations(
        np.nan_to_num(np.asarray(amplitudes, dtype=float)),
        stream.sampling_frequency,
        band,
        limits.spectra_neighbour_count,
        limits.dead_band_db,
        usable,
        shape=shots,
    )
    judged = np.isfinite(deviation)
    off = judged & (
        (deviation > limits.max_spectral_deviation_db) | (dropped > limits.max_dead_band_share)
    )
    return off, judged


def _near_traces(source: Source, limits: SignalLimits) -> int:
    """The traces nearest a source its spectra comparison leaves aside: a shot's, louder and
    brighter by their distance alone; a virtual source's own, its autocorrelation."""
    return 1 if source == "virtual" else limits.spectra_near_trace_count


class _Unmuted(Model):
    """The traces a signal's noise, usable band and arrivals are measured on: its own, or, when
    muted, the record's before its muting (its times from its shot)."""

    amplitudes: Float32Array
    times: Float64Array
    windows: Windows
    muted: bool  # the record before its muting's


def _unmuted(
    before_muting: tuple[Stream, float] | None,
    finite: np.ndarray,
    times: np.ndarray,
    windows: Windows,
    offsets: np.ndarray,
    limits: SignalLimits,
    within: np.ndarray,
    scale: Callable[[np.ndarray], np.ndarray],
) -> _Unmuted:
    """The record before its muting (`before_muting`: it, and where its shot is on it), scaled
    as the signal is; the signal itself (`finite`, `times`, `windows`) when not muted, or when the
    record before its muting leaves no room for a noise window."""
    if before_muting is None:
        return _Unmuted(amplitudes=finite, times=times, windows=windows, muted=False)
    stream, shot_time = before_muting
    its_times = stream.times - shot_time
    found = signal_windows(
        offsets,
        its_times,
        limits.min_group_velocity,
        limits.max_group_velocity,
        limits.window_padding,
        within,
    )
    if found is None or stream.amplitudes.shape != finite.shape:
        return _Unmuted(amplitudes=finite, times=times, windows=windows, muted=False)
    return _Unmuted(
        amplitudes=scale(np.nan_to_num(np.asarray(stream.amplitudes, dtype=float))),
        times=its_times,
        windows=found,
        muted=True,
    )


def _imaged(
    band: tuple[float, float] | None, image_band: tuple[float, float] | None, min_width: float
) -> tuple[float, float] | None:
    """The part of usable `band` within `image_band` (the band the dispersion images use), when
    at least `min_width` wide; `band` itself without an image band."""
    if band is None or image_band is None:
        return band
    low, high = max(band[0], image_band[0]), min(band[1], image_band[1])
    return (low, high) if high - low >= min_width else None


def _as_is(amplitudes: np.ndarray) -> np.ndarray:
    return amplitudes


def _lags_scaled(amplitudes: np.ndarray) -> np.ndarray:
    """Stacked causal correlations, each lag scaled by the square root of the share of samples
    it sums (n - k of the n correlated, at lag k): noise alone then as strong at every lag, as
    on a record, where unscaled it reads 4 to 5 dB louder early than late."""
    sample_count = amplitudes.shape[1]
    return amplitudes / np.sqrt((sample_count - np.arange(sample_count)) / sample_count)[None, :]


def _band_passed(
    amplitudes: np.ndarray, sampling_frequency: float, band: tuple[float, float] | None
) -> np.ndarray:
    """`amplitudes` filtered to `band` as the preprocessing's IIR filter does (a 4th-order
    Butterworth, run both ways), its top kept under Nyquist as FilterIIR keeps it (0.95 of it); left
    whole without a band, or with a band over the whole spectrum."""
    if band is None:
        return amplitudes
    nyquist = sampling_frequency / 2
    low, high = band[0], min(band[1], 0.95 * nyquist)
    top = high >= 0.95 * nyquist
    if (low <= 0 and top) or low >= high:
        return amplitudes
    if low <= 0:
        sections = butter(4, high / nyquist, btype="low", output="sos")
    elif top:
        sections = butter(4, low / nyquist, btype="high", output="sos")
    else:
        sections = butter(4, [low / nyquist, high / nyquist], btype="band", output="sos")
    return np.asarray(sosfiltfilt(sections, amplitudes, axis=-1))


def _off_decay(
    rms: np.ndarray,
    offsets: np.ndarray,
    alive: np.ndarray,
    within: np.ndarray,
    left_out: np.ndarray,
    limits: SignalLimits,
) -> tuple[np.ndarray, np.ndarray]:
    """The traces off the decay with offset, and those judged. The decay is fitted on every
    trace `alive` within the reach, those already left out among them: excluding a trace must
    not move the fit, or each round excludes more. Within the reach only: over the whole line
    the noise floor flattens the fit, and the traces nearest the shots, the strongest, read too
    loud."""
    fit_on = alive & within
    outliers = (
        rms_decay_outliers(
            rms, offsets, fit_on, limits.rms_outlier_mad_count, limits.rms_outlier_factor
        )
        & ~left_out
        & within
    )
    return outliers, fit_on & ~left_out


def _within(offsets: np.ndarray, reach: float | None) -> np.ndarray:
    """The traces within the line's reach: beyond it they carry no wave, and no window stacks
    them."""
    if reach is not None and (offsets <= reach).any():
        return offsets <= reach
    return np.ones(offsets.size, dtype=bool)


def _left_out(trace_count: int, excluded: Collection[int]) -> np.ndarray:
    left_out = np.zeros(trace_count, dtype=bool)
    left_out[[index for index in excluded if 0 <= index < trace_count]] = True
    return left_out


def _traces(count: int, total: int) -> str:
    return f"{count} of {total} traces" if count != total else f"all {total} traces"


def _reach(reach: float | None, within: np.ndarray) -> str:
    """The reach, when it leaves some traces out."""
    return (
        f", within {number_text(reach)} m of the source"
        if reach is not None and not within.all()
        else ""
    )


def _finite(value: float | None) -> float | None:
    return None if value is None or not np.isfinite(value) else round(float(value), 4)
