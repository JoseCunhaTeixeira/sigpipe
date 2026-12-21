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
from typing import Annotated, Literal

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
from sigpipe.objects.acquisition.acquisition import known_acquisition
from sigpipe.objects.coordinate import POSITION_MARGIN_M
from sigpipe.objects.measures.limits import SignalLimits
from sigpipe.objects.measures.report import Measure, SignalReport, number_text
from sigpipe.objects.model import Float32Array, Float64Array, Model, array_schema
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
    shot_time_s: float,
    applied_shift_s: float | None = None,
    excluded: Collection[int] = (),
    reach_m: float | None = None,
    before_muting: tuple[Stream, float] | None = None,
    spectra: bool = False,
    records_muted: bool = False,
    image_band_hz: tuple[float, float] | None = None,
) -> SignalReport:
    """`stream`'s measures against `limits`. Its traces `excluded` already (receiver indices)
    are left out of every measure; the decay with offset, the SNR, the usable band and the
    lateral coherence are measured on the traces within `reach_m` of the source (the profile's
    reach, beyond which the traces carry no wave; a virtual source's own trace aside), and the
    record is long enough when it leaves them room for a noise window. Times from the source at
    `shot_time_s`; `applied_shift_s`, the shift the muting applied (None: off). The SNR and the
    coherence are measured in the usable band (as a filter to it would, which changes no image),
    within the band the dispersion images use (`image_band_hz`: the dispersion's min_frequency_hz
    and max_frequency_hz); the noise, the usable band, the first breaks and the shot's pulse on the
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
        for mask in dead_clipped_nan(amplitudes, limits.dead_ratio, limits.clip_fraction)
    )
    bad = dead | clipped | nan | left_out
    considered = f"{_traces(int((~left_out).sum()), trace_count)}" + (
        f" ({int(left_out.sum())} left out)" if left_out.any() else ""
    )
    measures = [
        Measure(
            name=name,
            kind="number",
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
        spectra_band_hz = (
            limits.spectra_min_frequency_hz,
            limits.spectra_max_frequency_nyquist_fraction * stream.sampling_frequency_hz / 2,
        )
        measures.append(
            Measure(
                name="spectral_outliers",
                kind="number",
                value=int(off.sum()),
                passed=True,
                unit="",
                of="spectrum",
                over=f"{_traces(int(judged.sum()), trace_count)}, "
                f"{number_text(spectra_band_hz[0])}-{number_text(spectra_band_hz[1])} Hz"
                + (", their shapes" if source != "none" else ""),
            )
        )

    if source == "none":
        return SignalReport(measures=tuple(measures), reach_m=reach_m)
    offsets_m = known_acquisition(stream.acquisition).offsets_m
    within = _within(offsets_m, reach_m)
    if source == "virtual":
        within &= offsets_m > 0  # the virtual source's own trace: its autocorrelation
    # Times from the shot where it should be: its windows on its arrivals, muted or not.
    times_s = stream.times_s - shot_time_s
    windows = signal_windows(
        offsets_m,
        times_s,
        limits.min_group_velocity_m_per_s,
        limits.max_group_velocity_m_per_s,
        limits.window_padding_s,
        within,
    )
    if windows is None:
        return SignalReport(measures=tuple(measures), reach_m=reach_m)

    # In double precision: a correlation's samples are products of traces, and their squares'
    # sums overflow a record's single precision.
    scale = _lags_scaled if source == "virtual" else _as_is
    finite = scale(np.nan_to_num(np.asarray(amplitudes, dtype=float)))
    outliers = np.zeros(trace_count, dtype=bool)
    if source == "shot":
        # Reported, not left out: a trace off the decay in this record alone (the one nearest
        # the shot, where the fitted decay overshoots; a burst of noise) is no bad geophone,
        # which only every record of the profile together tells. The record's own measures leave
        # them out.
        rms = np.sqrt(np.mean(finite**2, axis=1))
        outliers, fitted = _off_decay(
            rms, offsets_m, ~(dead | clipped | nan), within, left_out, limits
        )
        measures.append(
            Measure(
                name="rms_outliers",
                kind="number",
                value=int(outliers.sum()),
                passed=True,
                unit="",
                of="signal",
                over=f"{_traces(int(fitted.sum()), trace_count)} alive" + _reach(reach_m, within),
            )
        )
    usable = ~(bad | outliers)
    measured = usable & within if (usable & within).any() else usable
    unmuted = _unmuted(before_muting, finite, times_s, windows, offsets_m, limits, within, scale)
    noise = unmuted.windows
    # A virtual shot of muted records without their correlations before the muting: its noise
    # window zeroed, its SNR hundreds of dB whatever the data.
    zeroed = source == "virtual" and records_muted and not unmuted.muted
    over = f"{_traces(int(measured.sum()), trace_count)}" + _reach(reach_m, within)
    if source == "virtual":
        over += ", the virtual source's own aside, each lag scaled for the samples it sums"
    noise_window = noise.where + (", before the muting" if unmuted.muted else "")
    found = (
        usable_band(
            unmuted.amplitudes[measured],
            stream.sampling_frequency_hz,
            Windows(signal=noise.signal[measured], noise=noise.noise[measured], where=noise.where),
            limits.band_db,
            limits.peak_db,
        )
        if measured.any() and not zeroed
        else None
    )
    band_hz = (
        found if found is not None and found[1] - found[0] >= limits.min_bandwidth_hz else None
    )
    # The part of it the dispersion images use: above it, a record's near-source energy no image
    # uses, where neighbouring traces agree less.
    imaged_band_hz = _imaged(band_hz, image_band_hz, limits.min_bandwidth_hz)
    # The SNR and the coherence in that band, as a filter to it would give them: a filter common
    # to the traces changes no dispersion image, so neither may it change these measures.
    snrs_db = snr_db(
        _band_passed(unmuted.amplitudes, stream.sampling_frequency_hz, imaged_band_hz), noise
    )
    median_snr_db = float(np.median(snrs_db[measured])) if measured.any() else float("nan")
    snr_ok = zeroed or median_snr_db >= limits.min_snr_db
    within = " within the images'" if image_band_hz is not None else ""
    in_band = (
        f"in its usable band{within}, "
        f"{number_text(imaged_band_hz[0])}-{number_text(imaged_band_hz[1])} Hz"
        if imaged_band_hz is not None
        else f"its whole spectrum, no usable band{within}"
    )
    not_measured = "not measured: its records muted before correlating, their noise zeroed"
    measures.append(
        Measure(
            name="snr_db",
            kind="number",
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
            kind="number",
            value=None if found is None else _finite(found[1] - found[0]),
            threshold=limits.min_bandwidth_hz,
            bound="min",
            passed=zeroed or imaged_band_hz is not None,
            unit="Hz",
            of="spectrum",
            over=not_measured
            if zeroed
            else f"{over}; {limits.band_db:g} dB over the noise {noise_window}"
            + (
                f"; reaching the images' band, "
                f"{number_text(image_band_hz[0])}-{number_text(image_band_hz[1])} Hz"
                if image_band_hz is not None
                else ""
            ),
        )
    )
    max_lag_s = (  # s
        float(np.diff(np.sort(offsets_m)).min()) / limits.min_group_velocity_m_per_s
        if offsets_m.size > 1
        else 0.0
    )
    coherence, _ = lateral_coherence(
        _band_passed(finite, stream.sampling_frequency_hz, imaged_band_hz),
        windows,
        stream.sampling_frequency_hz,
        max_lag_s,
    )
    # Within the reach too: pairs of noise traces beyond it are not the record's fault.
    pair_ok = measured[:-1] & measured[1:]
    median_coherence = float(np.median(coherence[pair_ok])) if pair_ok.any() else float("nan")
    measures.append(
        Measure(
            name="lateral_coherence",
            kind="number",
            value=_finite(median_coherence),
            threshold=limits.min_coherence,
            bound="min",
            passed=median_coherence >= limits.min_coherence,
            unit="",
            of="signal",
            over=f"{int(pair_ok.sum())} pairs of neighbouring traces, in the surface-wave window"
            + (f", in its usable band{within}" if imaged_band_hz is not None else ""),
        )
    )
    if source == "virtual":
        return SignalReport(
            measures=tuple(measures),
            noise_window=noise_window,
            median_snr_db=None if zeroed else _finite(median_snr_db),
            usable_band_hz=band_hz,
            imaged_band_hz=imaged_band_hz,
            median_coherence=_finite(median_coherence),
            reach_m=reach_m,
        )

    # The arrivals on the record before its muting: a mute zeroes what comes before the fastest
    # arrival, and a first break on it is the mute's edge.
    arrivals = unmuted.muted or applied_shift_s is None
    breaks_s = (
        first_breaks(
            unmuted.amplitudes,
            unmuted.times_s,
            limits.first_break_fraction,
            limits.first_break_window_s,
        )
        if arrivals
        else np.full(trace_count, np.nan)
    )
    # Only the traces whose own SNR passes: on a noisy trace, noise may rise first.
    breaks_s[~usable | (snrs_db < limits.min_snr_db)] = np.nan
    # The shot's pulse: how long its energy lasts after the first break, the median over the traces
    # nearest the shot that show one; the width a mute keeps after the slowest arrival.
    pulse_duration_s: float | None = None
    if arrivals:
        pulses = pulse_durations(
            unmuted.amplitudes,
            unmuted.times_s,
            breaks_s,
            limits.pulse_ratio,
            limits.max_pulse_duration_s,
        )
        nearest = [i for i in np.argsort(offsets_m) if np.isfinite(pulses[i])]
        found_pulse = (
            float(np.median(pulses[nearest[: limits.pulse_trace_count]])) if nearest else None
        )
        pulse_duration_s = _finite(found_pulse)
        measures.append(
            Measure(
                name="pulse_s",
                kind="number",
                value=pulse_duration_s,
                passed=True,
                unit="s",
                of="signal",
                over=f"the {min(len(nearest), limits.pulse_trace_count)} traces nearest the shot "
                "showing one" + (", before the muting" if unmuted.muted else ""),
            )
        )
    # The trigger from the breaks nearest the shot: the direct wave's line runs through the
    # shot (farther, a refractor's head wave arrives first, its intercept no trigger's), and
    # from a shot farther than a receiver spacing from every receiver, its nearest breaks may be
    # a head wave's already: not measured. Their scatter about a line through every break:
    # per-trace delays, which no correction fixes. Without four breaks, or on a noisy record
    # whose breaks come late, neither is measured, nor wrong.
    near = _receiver_near_the_shot(stream, offsets_m)
    direct_wave = (
        trigger_shift(breaks_s, offsets_m, nearest_count=limits.trigger_trace_count)
        if snr_ok and near
        else None
    )
    every = trigger_shift(breaks_s, offsets_m) if snr_ok else None
    trigger_error_s = None if direct_wave is None else direct_wave.trigger_error_s
    first_break_scatter_s = None if every is None else every.scatter_s
    break_count = int(np.isfinite(breaks_s).sum())
    before = ", before the muting" if unmuted.muted else ""
    error_over = (
        f"the first breaks of the {min(break_count, limits.trigger_trace_count)} traces nearest "
        f"the shot whose SNR passes{before}"
        if near
        else "none: no receiver within a receiver spacing of the shot"
    )
    # The trigger is the muting's: unmuted, a common delay changes no image, reported.
    muted = applied_shift_s is not None
    measures += [
        Measure(
            name="trigger_error_s",
            kind="two_sided",
            value=_finite(trigger_error_s),
            threshold=limits.max_trigger_error_s if muted else None,
            bound="max" if muted else None,
            passed=not muted
            or trigger_error_s is None
            or abs(trigger_error_s) <= limits.max_trigger_error_s,
            unit="s",
            of="signal",
            over=error_over,
        ),
        Measure(
            name="trigger_scatter_s",
            kind="number",
            value=_finite(first_break_scatter_s),
            threshold=limits.max_trigger_scatter_s,
            bound="max",
            passed=first_break_scatter_s is None
            or first_break_scatter_s <= limits.max_trigger_scatter_s,
            unit="s",
            of="signal",
            over=f"the first breaks of the {break_count} traces whose SNR passes{before}",
        ),
    ]
    return SignalReport(
        measures=tuple(measures),
        noise_window=noise_window,
        median_snr_db=_finite(median_snr_db),
        usable_band_hz=band_hz,
        imaged_band_hz=imaged_band_hz,
        median_coherence=_finite(median_coherence),
        direct_wave=direct_wave,
        first_break_scatter_s=first_break_scatter_s,
        pulse_duration_s=pulse_duration_s,
        reach_m=reach_m,
    )


def profile_reach(
    measured: Sequence[tuple[np.ndarray, np.ndarray]], limits: SignalLimits, span_m: float
) -> float | None:
    """How far from the shots the profile's traces still carry the wave: each trace's SNR over
    every record (`measured`: each record's traces' distances from its shot and their SNRs,
    before its muting, as the measures' trace_snrs gives them), binned every fifteenth of the
    profile (`span_m`, m), where their median falls under `reach_snr_db` (snr_reach); None when it
    never does."""
    return snr_reach(measured, limits.reach_snr_db, span_m / 15) if span_m > 0 else None


def selection_measures(selection: Selection, limits: SignalLimits) -> tuple[Measure, ...]:
    """A passive window's fk segment selection (as its job saved it), measured: the segments it
    judged, the fraction it kept (at least min_fk_kept_fraction), those it flipped."""
    over = f"the window's {selection.segment_count} segments, |f-k ratio| > {selection.threshold:g}"
    kept_fraction = selection.kept_fraction
    return (
        Measure(
            name="fk_segments",
            kind="number",
            value=selection.segment_count,
            passed=True,
            unit="",
            of="selection",
            over=over,
        ),
        Measure(
            name="fk_kept",
            kind="fraction",
            value=None if kept_fraction is None else round(kept_fraction, 4),
            threshold=limits.min_fk_kept_fraction,
            bound="min",
            # Without a segment, none kept: the window holds nothing to image.
            passed=kept_fraction is not None and kept_fraction >= limits.min_fk_kept_fraction,
            unit="",
            of="selection",
            over=over,
        ),
        Measure(
            name="fk_flipped",
            kind="number",
            value=selection.flipped_count,
            passed=True,
            unit="",
            of="selection",
            over=over,
        ),
    )


def stack_measures(stack_count: int) -> tuple[Measure, ...]:
    """A window's correlations stacked in `stack_count` stacks, one a geometry (StackStep), said
    when they are more than one, with why: their traces at other distances from their sources,
    an excluded trace or relief between a window's near and far shots; nothing for one stack."""
    if stack_count < 2:
        return ()
    over = (
        f"the window's correlations in {stack_count} stacks, their traces at other distances "
        "from their sources (an excluded trace or relief): a stack a geometry"
    )
    return (
        Measure(
            name="stack_count",
            kind="number",
            value=stack_count,
            passed=True,
            unit="",
            of="stack",
            over=over,
        ),
    )


def decay_outliers(
    stream: Stream,
    limits: SignalLimits,
    excluded: Collection[int] = (),
    reach_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The record's traces off the decay with offset (receiver indices as a mask), and those
    judged for it: alive, within `reach_m` of the shot, not `excluded`."""
    amplitudes = stream.amplitudes
    left_out = _left_out(amplitudes.shape[0], excluded)
    dead, clipped, nan = dead_clipped_nan(amplitudes, limits.dead_ratio, limits.clip_fraction)
    offsets_m = known_acquisition(stream.acquisition).offsets_m
    rms = np.sqrt(np.mean(np.nan_to_num(amplitudes) ** 2, axis=1))
    return _off_decay(
        rms, offsets_m, ~(dead | clipped | nan), _within(offsets_m, reach_m), left_out, limits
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
    dead, clipped, nan = dead_clipped_nan(amplitudes, limits.dead_ratio, limits.clip_fraction)
    usable = ~(dead | clipped | nan | _left_out(amplitudes.shape[0], excluded))
    if shots:
        offsets_m = known_acquisition(stream.acquisition).offsets_m
        aside = limits.spectra_near_trace_count if near_trace_count is None else near_trace_count
        usable[np.argsort(offsets_m)[:aside]] = False
    band_hz = (
        limits.spectra_min_frequency_hz,
        limits.spectra_max_frequency_nyquist_fraction * stream.sampling_frequency_hz / 2,
    )
    deviation, dropped = spectral_deviations(
        np.nan_to_num(np.asarray(amplitudes, dtype=float)),
        stream.sampling_frequency_hz,
        band_hz,
        limits.spectra_neighbour_count,
        limits.dead_band_db,
        usable,
        shape=shots,
    )
    judged = np.isfinite(deviation)
    off = judged & (
        (deviation > limits.max_spectral_deviation_db) | (dropped > limits.max_dead_band_fraction)
    )
    return off, judged


def _near_traces(source: Source, limits: SignalLimits) -> int:
    """The traces nearest a source its spectra comparison leaves aside: a shot's, louder and
    brighter by their distance alone; a virtual source's own, its autocorrelation."""
    return 1 if source == "virtual" else limits.spectra_near_trace_count


class _Unmuted(Model):
    """The traces a signal's noise, usable band and arrivals are measured on: its own, or, when
    muted, the record's before its muting (its times from its shot)."""

    amplitudes: Annotated[Float32Array, array_schema(2)]
    times_s: Float64Array
    windows: Windows
    muted: bool  # the record before its muting's


def _unmuted(
    before_muting: tuple[Stream, float] | None,
    finite: np.ndarray,
    times_s: np.ndarray,
    windows: Windows,
    offsets_m: np.ndarray,
    limits: SignalLimits,
    within: np.ndarray,
    scale: Callable[[np.ndarray], np.ndarray],
) -> _Unmuted:
    """The record before its muting (`before_muting`: it, and where its shot is on it), scaled
    as the signal is; the signal itself (`finite`, `times_s`, `windows`) when not muted, or when the
    record before its muting leaves no room for a noise window."""
    if before_muting is None:
        return _Unmuted(amplitudes=finite, times_s=times_s, windows=windows, muted=False)
    stream, shot_time_s = before_muting
    its_times_s = stream.times_s - shot_time_s
    found = signal_windows(
        offsets_m,
        its_times_s,
        limits.min_group_velocity_m_per_s,
        limits.max_group_velocity_m_per_s,
        limits.window_padding_s,
        within,
    )
    if found is None or stream.amplitudes.shape != finite.shape:
        return _Unmuted(amplitudes=finite, times_s=times_s, windows=windows, muted=False)
    return _Unmuted(
        amplitudes=scale(np.nan_to_num(np.asarray(stream.amplitudes, dtype=float))),
        times_s=its_times_s,
        windows=found,
        muted=True,
    )


def _imaged(
    band_hz: tuple[float, float] | None,
    image_band_hz: tuple[float, float] | None,
    min_width_hz: float,
) -> tuple[float, float] | None:
    """The part of usable `band_hz` within `image_band_hz` (the band the dispersion images use),
    when at least `min_width_hz` wide; `band_hz` itself without an image band."""
    if band_hz is None or image_band_hz is None:
        return band_hz
    low_hz, high_hz = max(band_hz[0], image_band_hz[0]), min(band_hz[1], image_band_hz[1])
    return (low_hz, high_hz) if high_hz - low_hz >= min_width_hz else None


def _as_is(amplitudes: np.ndarray) -> np.ndarray:
    return amplitudes


def _lags_scaled(amplitudes: np.ndarray) -> np.ndarray:
    """Stacked causal correlations, each lag scaled by the square root of the fraction of samples
    it sums (n - k of the n correlated, at lag k): noise alone then as strong at every lag, as
    on a record, where unscaled it reads 4 to 5 dB louder early than late."""
    sample_count = amplitudes.shape[1]
    return amplitudes / np.sqrt((sample_count - np.arange(sample_count)) / sample_count)[None, :]


def _band_passed(
    amplitudes: np.ndarray, sampling_frequency_hz: float, band_hz: tuple[float, float] | None
) -> np.ndarray:
    """`amplitudes` filtered to `band_hz` as the preprocessing's IIR filter does (a 4th-order
    Butterworth, run both ways), its top kept under Nyquist as FilterIIR keeps it (0.95 of it); left
    whole without a band, or with a band over the whole spectrum."""
    if band_hz is None:
        return amplitudes
    nyquist_hz = sampling_frequency_hz / 2
    low_hz, high_hz = band_hz[0], min(band_hz[1], 0.95 * nyquist_hz)
    top = high_hz >= 0.95 * nyquist_hz
    if (low_hz <= 0 and top) or low_hz >= high_hz:
        return amplitudes
    if low_hz <= 0:
        sections = butter(4, high_hz / nyquist_hz, btype="low", output="sos")
    elif top:
        sections = butter(4, low_hz / nyquist_hz, btype="high", output="sos")
    else:
        sections = butter(
            4, [low_hz / nyquist_hz, high_hz / nyquist_hz], btype="band", output="sos"
        )
    return np.asarray(sosfiltfilt(sections, amplitudes, axis=-1))


def _off_decay(
    rms: np.ndarray,
    offsets_m: np.ndarray,
    alive: np.ndarray,
    within: np.ndarray,
    left_out: np.ndarray,
    limits: SignalLimits,
) -> tuple[np.ndarray, np.ndarray]:
    """The traces off the decay with offset, and those judged. The decay is fitted on every
    trace `alive` within the reach, those already left out among them: excluding a trace must
    not move the fit, or each round excludes more. Within the reach only: over the whole profile
    the noise floor flattens the fit, and the traces nearest the shots, the strongest, read too
    loud."""
    fit_on = alive & within
    outliers = (
        rms_decay_outliers(
            rms, offsets_m, fit_on, limits.rms_outlier_mad_count, limits.rms_outlier_factor
        )
        & ~left_out
        & within
    )
    return outliers, fit_on & ~left_out


def _within(offsets_m: np.ndarray, reach_m: float | None) -> np.ndarray:
    """The traces within the profile's reach: beyond it they carry no wave, and no window stacks
    them."""
    if reach_m is not None and (offsets_m <= reach_m).any():
        return offsets_m <= reach_m
    return np.ones(offsets_m.size, dtype=bool)


def _left_out(trace_count: int, excluded: Collection[int]) -> np.ndarray:
    left_out = np.zeros(trace_count, dtype=bool)
    left_out[[index for index in excluded if 0 <= index < trace_count]] = True
    return left_out


def _traces(count: int, total: int) -> str:
    return f"{count} of {total} traces" if count != total else f"all {total} traces"


def _reach(reach_m: float | None, within: np.ndarray) -> str:
    """The reach, when it leaves some traces out."""
    return (
        f", within {number_text(reach_m)} m of the source"
        if reach_m is not None and not within.all()
        else ""
    )


def _finite(value: float | None) -> float | None:
    return None if value is None or not np.isfinite(value) else round(float(value), 4)


def _receiver_near_the_shot(stream: Stream, offsets_m: np.ndarray) -> bool:
    """Whether a receiver of `stream` is within a receiver spacing of its shot (the median
    spacing of its receivers along x), `offsets_m` its receivers' distances from the shot."""
    positions_m = np.sort(
        [receiver.x_m for receiver in known_acquisition(stream.acquisition).receivers]
    )
    if positions_m.size < 2:
        return False
    spacing_m = float(np.median(np.diff(positions_m)))
    return bool(offsets_m.min() <= spacing_m + POSITION_MARGIN_M)
