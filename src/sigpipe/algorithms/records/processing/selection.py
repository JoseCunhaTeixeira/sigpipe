"""A record's segments selected by their f-k energy: those whose waves run along the profile mostly
one way are kept (selection_fk), and the selection is kept as it was made (selection_scores).

Under numpy's sign convention a wave running toward larger offsets has its energy at negative
wavenumbers: an fk_ratio above 0 says the segment's waves run mostly toward smaller offsets."""

from collections.abc import Sequence

import numpy as np
from numpy.fft import fft, fftfreq
from scipy.fft import rfft, rfftfreq
from scipy.fftpack import next_fast_len

from sigpipe.algorithms.records.processing.flipping import flip
from sigpipe.algorithms.records.processing.stacking.stacked import (
    OFFSET_MARGIN_IN_SPACINGS,
    offset_margin_m,
)
from sigpipe.objects.acquisition.acquisition import Acquisition, known_acquisition
from sigpipe.objects.records.selection import Selection
from sigpipe.objects.records.stream import FlipAxis, Stream

# The uneven spacings an f-k selection's refusal names, at most.
LISTED_SPACING_COUNT = 3


def fk_ratio(
    stream: Stream,
    min_velocity_m_per_s: float | None = None,
    max_velocity_m_per_s: float | None = None,
) -> float:
    """How lopsided `stream`'s f-k energy is between positive and negative wavenumbers, in the
    velocity band between `min_velocity_m_per_s` and `max_velocity_m_per_s` (each when given): from
    -1 (all negative) to 1 (all positive), 0 when balanced. What `selection_fk` keeps a segment
    by."""
    return fk_ratios(stream, [(min_velocity_m_per_s, max_velocity_m_per_s)])[0]


def fk_ratios(
    stream: Stream, velocity_bands_m_per_s: Sequence[tuple[float | None, float | None]]
) -> list[float]:
    """fk_ratio in each of `velocity_bands_m_per_s` (min_velocity_m_per_s, max_velocity_m_per_s),
    from one f-k spectrum, on receivers evenly spaced along the ground (even_spacing_m)."""
    if stream.trace_count < 2:
        raise ValueError(f"A wavenumber axis needs at least 2 receivers. Got {stream.trace_count}.")

    # Time FFT (real signal -> non-negative frequencies only)
    time_length = next_fast_len(stream.sample_count)
    frequencies_hz = rfftfreq(time_length, d=1.0 / stream.sampling_frequency_hz)
    spectra = np.asarray(rfft(stream.amplitudes, n=time_length, axis=1), dtype=np.complex64)

    # Space FFT -> f-k spectrum, shape (wavenumbers, frequencies), at the traces' own count: a
    # count padded to an even one (7 to 8) gains a Nyquist wavenumber. An even count's runs
    # neither way along the profile (fftfreq files it as negative) and is left out of both: counted
    # negative, it tilted every ratio that way (white noise's to -0.14 on 7 traces, -0.09 on 11).
    spacing_m = even_spacing_m(known_acquisition(stream.acquisition))
    trace_count = stream.trace_count
    wavenumbers_rad_per_m = 2 * np.pi * fftfreq(trace_count, d=spacing_m)
    magnitudes = np.abs(fft(spectra, axis=0)).astype(np.float32)
    indices = np.arange(trace_count)
    positive_side = (indices > 0) & (2 * indices < trace_count)
    negative_side = 2 * indices > trace_count

    # Keep, per wavenumber row, only frequencies inside the velocity band, each bound when given:
    #   min_velocity_m_per_s * |k| <= 2πf <= max_velocity_m_per_s * |k|
    # inside has shape (wavenumbers, frequencies); True = inside the band (kept).
    wavenumber_column_rad_per_m = np.abs(wavenumbers_rad_per_m)[:, None]
    angular_frequency_row_rad_per_s = 2 * np.pi * frequencies_hz[None, :]
    ratios: list[float] = []
    for min_velocity_m_per_s, max_velocity_m_per_s in velocity_bands_m_per_s:
        inside = np.ones(
            (wavenumber_column_rad_per_m.shape[0], angular_frequency_row_rad_per_s.shape[1]),
            dtype=bool,
        )
        if min_velocity_m_per_s is not None:
            inside &= (
                angular_frequency_row_rad_per_s
                >= min_velocity_m_per_s * wavenumber_column_rad_per_m
            )
        if max_velocity_m_per_s is not None:
            inside &= (
                angular_frequency_row_rad_per_s
                <= max_velocity_m_per_s * wavenumber_column_rad_per_m
            )
        in_band = magnitudes * inside  # zeros everything out of band

        positive = in_band[positive_side].sum()
        negative = in_band[negative_side].sum()
        total = positive + negative
        ratios.append(float((positive - negative) / total) if total > 0 else 0.0)
    return ratios


def even_spacing_m(acquisition: Acquisition) -> float:
    """The spacing of `acquisition`'s receivers along the ground, the f-k's (m: their offsets'
    median step, negative where they decrease), each step within offset_margin_m of it
    (OFFSET_MARGIN_IN_SPACINGS of a spacing: positions surveyed to the millimetre are even).
    ValueError naming the steps that are not: an f-k reads its traces as evenly spaced."""
    spacings_m = np.diff(acquisition.offsets_m)
    spacing_m = float(np.median(spacings_m))
    margin_m = offset_margin_m(acquisition)
    uneven = np.flatnonzero(np.abs(spacings_m - spacing_m) > margin_m)
    if uneven.size == 0:
        return spacing_m
    receivers = acquisition.receivers
    listed = ", ".join(
        f"{abs(spacings_m[index]):g} m between the receivers at x = {receivers[index].x_m:g} and "
        f"{receivers[index + 1].x_m:g} m ({abs(spacings_m[index] - spacing_m):.3g} m off)"
        for index in uneven[:LISTED_SPACING_COUNT]
    )
    more = (
        f" and {uneven.size - LISTED_SPACING_COUNT} more"
        if uneven.size > LISTED_SPACING_COUNT
        else ""
    )
    raise ValueError(
        f"The FK selection needs evenly spaced receivers, within {margin_m:.3g} m "
        f"({OFFSET_MARGIN_IN_SPACINGS:.0%} of a spacing) of their {abs(spacing_m):g} m: "
        f"{listed}{more}. A left-out trace or relief spaces a window's receivers unevenly along "
        "the ground. Include the trace again, or select the segments another way (no "
        "SelectionFK)."
    )


def selection_fk(
    streams: Sequence[Stream],
    threshold: float,
    min_velocity_m_per_s: float | None = None,
    max_velocity_m_per_s: float | None = None,
    flip_negatives: bool = False,
) -> tuple[list[Stream], Selection]:
    """The `streams` (a record's segments) whose in-band f-k energy is asymmetric enough between
    positive and negative wavenumbers (|fk_ratio| > threshold), in their order, and the selection
    made (each one's ratio and whether it was kept: selection_scores). The band is between
    `min_velocity_m_per_s` and `max_velocity_m_per_s`, each when given. With `flip_negatives`, a
    stream whose waves run mostly the negative way, toward smaller offsets (fk_ratio > 0), is
    space-flipped with its receivers: its traces in reverse order, each on its own receiver, its
    first trace the one its waves leave from, so that a correlation on its first trace runs toward
    larger offsets as an unflipped stream's does. Its receivers evenly spaced (even_spacing_m),
    its correlations then lie where the unflipped streams' do."""
    scores: list[tuple[float, bool]] = []
    kept: list[Stream] = []
    for stream in streams:
        ratio = fk_ratio(stream, min_velocity_m_per_s, max_velocity_m_per_s)
        chosen = select_by_ratio(stream, ratio, threshold, flip_negatives)
        scores.append((ratio, chosen is not None))
        if chosen is not None:
            kept.append(chosen)
    return kept, selection_scores(scores, threshold, flip_negatives)


def select_by_ratio(
    stream: Stream, ratio: float, threshold: float, flip_negatives: bool = False
) -> Stream | None:
    """`selection_fk`'s decision on `stream`, its fk_ratio `ratio` measured: kept when
    |ratio| > `threshold`, space-flipped with its receivers when `flip_negatives` and `ratio` >
    0."""
    if not 0 <= threshold <= 1:
        raise ValueError(f"threshold must be from 0 to 1. Got {threshold}.")

    if np.abs(ratio) <= threshold:
        return None

    if flip_negatives and ratio > 0:
        return flip(stream=stream, axis=FlipAxis.SPACE, flip_acquisition=True)

    return stream


def selection_scores(
    scores: Sequence[tuple[float, bool]], threshold: float, flip_negatives: bool
) -> Selection:
    """The selection's `scores` (each segment's ratio and whether it was kept) as kept, each ratio
    as the selection judged it (its sign says whether a kept segment was flipped)."""
    return Selection(
        threshold=threshold,
        flip_negatives=flip_negatives,
        ratios=tuple(float(ratio) for ratio, _ in scores),
        kept=tuple(bool(kept) for _, kept in scores),
    )
