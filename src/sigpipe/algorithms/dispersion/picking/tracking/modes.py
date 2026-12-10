"""Picking the modes of one dispersion image: mode 0, then each higher mode above the previous
one."""

import math
from typing import Annotated

import numpy as np
from scipy.ndimage import median_filter

from sigpipe.algorithms.dispersion.picking.peaks import (
    brightest_peaks,
    clean_picks,
    curve_from_picks,
    lasso_cells,
    lasso_curve,
    lasso_picks,
    prominences,
    resample_wavelength,
)
from sigpipe.algorithms.dispersion.picking.tracking.ridges import (
    corridor,
    followed_ridge,
    lowest_ridge,
    track,
)
from sigpipe.algorithms.dispersion.resolution import (
    check_phase_image,
    longest_reached_wavelength,
    max_resolvable_wavelength,
    min_resolvable_wavelength,
    noise_floor,
    plane_wave_columns,
    shortest_picked_wavelength,
)
from sigpipe.objects.dispersion.dispersion import DispersionCurve, DispersionCurves, DispersionImage
from sigpipe.objects.dispersion.picking import (
    ARTEFACT_SPEED_M_PER_S,
    CONSTANT_WAVELENGTH_SLOPE_RATIO,
    JUMP_SLOPE,
    ON_DATA_VELOCITY_FRACTION,
    Picking,
)
from sigpipe.objects.model import Array, Model, array_schema


def pick_modes(image: DispersionImage, picking: Picking = Picking()) -> DispersionCurves | None:
    """The curves of `image`'s modes, from mode 0 up; None when not even mode 0 stands above the
    noise floor.

    Each mode is searched above the corridor of the one below it, then its pick goes on past
    its run's ends as far as its ridge does, its kept points picked as a lasso drawn along its
    corridor picks them, resampled over wavelength every `wavelength_step_m` metres. The search
    stops at the first mode with fewer than `min_point_count` kept points, or whose kept points
    have a median coherence under `min_mode_ratio` times the noise floor. With a lasso
    (`lasso_vertices`), mode 0 is picked inside it as pick_lasso picks (none when it holds fewer
    than 2 peaks), each higher mode searched above it. ValueError for an image of group
    velocities (check_phase_image).
    """
    check_phase_image(image)
    frequencies_hz = image.frequencies_hz
    velocities_m_per_s = image.velocities_m_per_s
    values = image.energies.astype(float)
    velocity_count = velocities_m_per_s.size

    # The search starts at min_wavelength_m spacings: one by default, a ridge followed into the
    # aliasing zone (under two spacings), where its points are flagged by the checks, not cut.
    shortest = (
        shortest_picked_wavelength(image.acquisition, picking.min_wavelength_in_spacings) or 0.0
    )
    start = np.searchsorted(velocities_m_per_s, shortest * frequencies_hz, side="left")
    # Above the longest wavelength searched, if limited (in window lengths along the ground), the
    # search stops.
    stop = np.full(frequencies_hz.size, velocity_count - 1)
    window_length_m = max_resolvable_wavelength(image.acquisition)
    if picking.max_wavelength_in_window_lengths is not None and window_length_m is not None:
        longest_m = picking.max_wavelength_in_window_lengths * window_length_m
        stop = np.searchsorted(velocities_m_per_s, longest_m * frequencies_hz, side="right") - 1

    # A band cut (the first fix for a mode jump): the columns outside are not searched.
    outside = np.zeros(frequencies_hz.size, dtype=bool)
    if picking.min_frequency_hz is not None:
        outside |= frequencies_hz < picking.min_frequency_hz
    if picking.max_frequency_hz is not None:
        outside |= frequencies_hz > picking.max_frequency_hz
    # A guide steers within its own band: beyond its ends it says nothing (the neighbours give no
    # curve there), and a corridor held on its last velocity would follow the noise.
    if picking.guide_points:
        guided = [frequency_hz for frequency_hz, _ in picking.guide_points]
        outside |= (frequencies_hz < min(guided)) | (frequencies_hz > max(guided))
    start = np.where(outside, velocity_count, start)

    curves: list[DispersionCurve] = []
    for number in range(picking.mode_count):
        if number == 0 and picking.lasso_vertices is not None:
            lassoed = _lassoed(image, picking, start, stop)
            if lassoed is None:
                break
            curve, start = lassoed
            if curve is not None:
                curves.append(curve)
            continue

        span = _longest_run(start < stop)
        if span is None or span.stop - span.start < picking.min_point_count:
            break

        guide = picking.guide_points if number == 0 else None
        if guide:
            ridge = _guided_ridge(
                guide, frequencies_hz[span], velocities_m_per_s, start[span], stop[span]
            )
            tracked = _mode(_tracked(image, span, ridge, start, stop, picking), picking)
        else:
            # The lowest maxima that reach the noise floor, as the points are judged: random
            # phases sum to about it, so a maximum under it is noise, where a column holds a
            # stronger one.
            floor = picking.min_point_ratio * noise_floor(image)
            tracked = _searched(image, span, start, stop, picking, floor)
            # No mode along the lowest maxima, or one mostly off its columns' brightest values:
            # searched again, the maxima fainter than a mode skipped where a column holds a
            # stronger one (noise or an alias under the ridge, not the fundamental mode).
            on_data = _on_data(values[span], velocities_m_per_s, tracked)
            if on_data < picking.min_on_data_fraction:
                floor = picking.min_mode_ratio * noise_floor(image)
                above = _searched(image, span, start, stop, picking, floor)
                if _on_data(values[span], velocities_m_per_s, above) > on_data:
                    tracked = above
        if tracked is None:
            break

        # The kept points, as a lasso along the ridge the search tracked picks them.
        curve = _curve(
            image,
            frequencies_hz[span][tracked.kept],
            _picked(image, span, tracked),
            number,
            picking.wavelength_step_m,
        )
        if curve is not None:
            curves.append(curve)

        # The next mode lies above this one's corridor, where this one was tracked.
        next_start = np.full_like(start, velocity_count)
        next_start[span] = tracked.high + 1
        start = next_start

    return DispersionCurves(curves=tuple(curves)) if curves else None


class _Tracked(Model):
    """A ridge tracked through its corridor, over the columns searched."""

    high: Array  # the corridor's top: the next mode is searched above it
    low: Array  # the corridor's bottom
    path: Array  # velocity index of the pick at each frequency
    pinned: Annotated[Array, array_schema(1, "boolean")]
    coherence: Array
    ratio: Array  # the coherence over the noise floor
    kept: Annotated[Array, array_schema(1, "boolean")]


def _searched(
    image: DispersionImage,
    span: slice,
    start: np.ndarray,
    stop: np.ndarray,
    picking: Picking,
    floor: float,
) -> _Tracked | None:
    """The mode along the lowest ridge of `span`'s columns (their maxima under `floor` skipped
    where one reaches it), or None. The pick found, it goes on past its run's ends as far as its
    ridge does, where the lowest ridge drops under it onto a dimmer sidelobe or alias: further to
    the low and high frequencies, on the same ridge."""
    values = image.energies.astype(float)[span]
    velocities_m_per_s = image.velocities_m_per_s
    ridge = lowest_ridge(values, start[span], stop[span], picking.threshold, floor)
    tracked = _tracked(image, span, ridge, start, stop, picking)
    if tracked.kept.any():
        run = np.flatnonzero(tracked.kept)
        followed = followed_ridge(
            values,
            velocities_m_per_s,
            start[span],
            stop[span],
            picking.threshold,
            picking.corridor,
            (int(run[0]), int(run[-1])),
            floor,
        )
        if not np.array_equal(followed, ridge):
            tracked = _tracked(image, span, followed, start, stop, picking)
    return _mode(tracked, picking)


def _mode(tracked: _Tracked, picking: Picking) -> _Tracked | None:
    """`tracked` when it is a mode: enough kept points, their median coherence at the level a
    mode must reach."""
    if tracked.kept.sum() < picking.min_point_count:
        return None
    if float(np.median(tracked.ratio[tracked.kept])) < picking.min_mode_ratio:
        return None
    return tracked


def _on_data(values: np.ndarray, velocities_m_per_s: np.ndarray, tracked: _Tracked | None) -> float:
    """The fraction of `tracked`'s kept points on the data (within ON_DATA_VELOCITY_FRACTION of
    their column's brightest velocity, as the curve's checks count it), over the whole column: a
    pick held where the search starts, on the flank of an alias under it, lies off it; 0 without
    a mode."""
    if tracked is None:
        return 0.0
    rows = np.flatnonzero(tracked.kept)
    brightest_m_per_s = velocities_m_per_s[np.argmax(values[rows], axis=1)]
    picked_m_per_s = velocities_m_per_s[tracked.path[rows]]
    return float(
        np.mean(
            np.abs(brightest_m_per_s - picked_m_per_s) / picked_m_per_s < ON_DATA_VELOCITY_FRACTION
        )
    )


def _tracked(
    image: DispersionImage,
    span: slice,
    ridge: np.ndarray,
    start: np.ndarray,
    stop: np.ndarray,
    picking: Picking,
    bridged: np.ndarray | None = None,
) -> _Tracked:
    """`ridge` (over the columns of `span`) fenced in by its corridor and tracked, and the points
    of the track kept. Where the ridge leaves its level for a faster ridge and comes back to it
    (_faster_ridge: a higher mode brighter there, mode 0 a shoulder under it), it is tracked again
    along its level there (_levelled), the columns `bridged` holding no point of the mode's: left
    out, the run going on across them."""
    frequencies_hz = image.frequencies_hz[span]
    velocities_m_per_s = image.velocities_m_per_s
    values = image.energies.astype(float)[span]
    low, high = corridor(velocities_m_per_s, ridge, start[span], stop[span], picking.corridor)
    path, on_edge = track(values, velocities_m_per_s, frequencies_hz, low, high, picking.smoothness)
    # A ridge cut by a search bound stays pinned, wherever the smoothing moved the pick.
    pinned = on_edge | (ridge == start[span]) | (ridge == stop[span])
    coherence = values[np.arange(path.size), path]
    ratio = coherence / noise_floor(image)
    # Judged on its kept points only: pinned points are where a bound, not the data, decided,
    # and 0 Hz has no wavelength.
    kept = ~pinned & (ratio >= picking.min_point_ratio) & (frequencies_hz > 0)
    # Points far below the mode's typical coherence are sidelobes or noise, not its ridge.
    if kept.any():
        kept &= coherence >= picking.min_relative_coherence * np.median(coherence[kept])
    # Where even a perfect plane wave barely varies over the grid, the window resolves no
    # velocity: the pick there is the tracker's, not the data's.
    if picking.min_contrast is not None and kept.any():
        kept &= _resolved(
            image, frequencies_hz, velocities_m_per_s[path], kept, picking.min_contrast
        )
    if bridged is None:
        strength = values[np.arange(ridge.size), ridge]
        bridged = _faster_ridge(
            frequencies_hz, velocities_m_per_s[ridge], strength, kept, picking.min_point_count
        )
        if bridged.any():
            levelled = _levelled(frequencies_hz, velocities_m_per_s, ridge, bridged)
            return _tracked(image, span, levelled, start, stop, picking, bridged)
    kept &= ~bridged
    # Where the ridge breaks, at either end, the pick stops: its longest continuous run.
    if picking.max_frequency_gap_hz is not None:
        kept = _continuous_run(
            frequencies_hz,
            velocities_m_per_s[path],
            kept,
            picking.max_frequency_gap_hz,
            picking.break_slope,
            picking.reach_slope,
            (
                min_resolvable_wavelength(image.acquisition),
                longest_reached_wavelength(image.acquisition),
            ),
            picking.min_point_count,
            _slower_below(
                values, velocities_m_per_s, path, picking.min_point_ratio * noise_floor(image)
            ),
            bridged,
        )
    # Where it slows down toward its lowest frequencies, at wavelengths longer than the window
    # (its length along the ground), its low end is dropped.
    window_length_m = max_resolvable_wavelength(image.acquisition)
    if picking.max_low_fall is not None and window_length_m is not None:
        kept = _low_end(
            frequencies_hz, velocities_m_per_s[path], kept, picking.max_low_fall, window_length_m
        )
    return _Tracked(
        high=high, low=low, path=path, pinned=pinned, coherence=coherence, ratio=ratio, kept=kept
    )


def _guided_ridge(
    guide: tuple[tuple[float, float], ...],
    frequencies_hz: np.ndarray,
    velocities_m_per_s: np.ndarray,
    start: np.ndarray,
    stop: np.ndarray,
) -> np.ndarray:
    """The guide's velocity at each frequency (interpolated, held flat beyond its ends), as
    indices on the velocity grid within the search bounds: where the corridor is centerd."""
    points = np.array(sorted(guide), dtype=float)
    center = np.interp(frequencies_hz, points[:, 0], points[:, 1])
    ridge = np.searchsorted(velocities_m_per_s, center, side="left")
    return np.clip(ridge, start, stop)


def _resolved(
    image: DispersionImage,
    frequencies_hz: np.ndarray,
    velocities_m_per_s: np.ndarray,
    kept: np.ndarray,
    contrast: float,
) -> np.ndarray:
    """Where a perfect plane wave at the pick's frequency and velocity stands at least
    `contrast` above its column's median, through the window's receivers (only the kept points
    are computed)."""
    resolved = np.zeros_like(kept)
    indices = np.flatnonzero(kept)
    columns = plane_wave_columns(image, frequencies_hz[indices], velocities_m_per_s[indices])
    peaks = np.minimum(
        np.searchsorted(image.velocities_m_per_s, velocities_m_per_s[indices]),
        image.velocities_m_per_s.size - 1,
    )
    resolved[indices] = prominences(columns, peaks) >= 1 + contrast
    return resolved


def _continuous_run(
    frequencies_hz: np.ndarray,
    velocities_m_per_s: np.ndarray,
    kept: np.ndarray,
    max_frequency_gap_hz: float,
    break_slope: float,
    reach_slope: float,
    resolved_wavelengths_m: tuple[float | None, float | None],
    min_point_count: int,
    slower: np.ndarray,
    bridged: np.ndarray | None = None,
) -> np.ndarray:
    """`kept` reduced to its longest continuous run (the widest in octaves; the lowest on a tie):
    consecutive kept points stay in one run while the columns between them that are not kept
    span at most `max_frequency_gap_hz` (a faster ridge's columns, `bridged`, not counted: the
    ridge left its level there and came back, _faster_ridge), and the step between them is at
    most `break_slope` in |d ln v / d ln f|, `reach_slope` where either lies beyond the window's
    reach (`resolved_wavelengths_m`: the shortest and longest wavelengths the window resolves, m;
    None: unknown, `break_slope` throughout). A pick goes down as far as the ridge holds: a ridge
    turning fast steps less than a jump onto another ridge, while beyond the reach a pick climbing
    steeply is on the smear of a ridge the window no longer resolves.

    A run starting more than HIGHER_RISE faster than the end of a run of the mode's below it (at
    least `min_point_count`, its wavelengths mostly within what the window resolves, its velocity
    falling with frequency), over a slower ridge in most of its columns (`slower`: mode 0, fainter
    there), is a higher mode's, brighter there: mode 0 is the slowest mode. A run
    rising with frequency as a constant wavelength does, or slower than any surface wave, is an
    artefact. Where another run is left, neither is kept; of the others with at least
    `min_point_count`, the widest in octaves within what the window resolves (the wavelengths it
    informs: a band in Hz favours the highest frequencies, the shortest wavelengths), or the
    lowest of those nearly as wide."""
    indices = np.flatnonzero(kept)
    if indices.size < 2:
        return kept
    shortest_m, longest_m = resolved_wavelengths_m
    column_hz = float(np.min(np.diff(frequencies_hz)))
    wavelengths_m = velocities_m_per_s / np.where(frequencies_hz > 0, frequencies_hz, np.inf)
    runs: list[tuple[int, int]] = []
    start = int(indices[0])
    for before, after in zip(indices[:-1].tolist(), indices[1:].tolist(), strict=True):
        gap_hz = frequencies_hz[after] - frequencies_hz[before] - column_hz
        if bridged is not None:
            gap_hz -= column_hz * int(bridged[before + 1 : after].sum())
        slope = abs(math.log(velocities_m_per_s[after] / velocities_m_per_s[before])) / math.log(
            frequencies_hz[after] / frequencies_hz[before]
        )
        beyond = (
            longest_m is not None and max(wavelengths_m[before], wavelengths_m[after]) > longest_m
        )
        too_wide = gap_hz > max_frequency_gap_hz + GAP_MARGIN_IN_COLUMNS * column_hz
        if too_wide or slope > (reach_slope if beyond else break_slope):
            runs.append((start, before))
            start = after
    runs.append((start, int(indices[-1])))

    def substantial(run: tuple[int, int]) -> bool:
        """A run of the mode's: enough points, mostly within what the window resolves, its
        velocity not rising with frequency as a constant wavelength does (the edge of what the
        window resolves, or an artefact near the grid's floor)."""
        within = kept[run[0] : run[1] + 1]
        if int(within.sum()) < min_point_count:
            return False
        run_wavelengths_m = wavelengths_m[run[0] : run[1] + 1][within]
        resolved_here = (run_wavelengths_m >= (shortest_m or 0.0)) & (
            run_wavelengths_m <= (longest_m or np.inf)
        )
        log_frequencies = np.log(frequencies_hz[run[0] : run[1] + 1][within])
        trend = float(
            np.polyfit(log_frequencies, np.log(velocities_m_per_s[run[0] : run[1] + 1][within]), 1)[
                0
            ]
        )
        return float(np.mean(resolved_here)) > 0.5 and trend < MODE_RISE

    def trend(run: tuple[int, int]) -> float:
        """The run's log-log slope of velocity against frequency; 0 under 3 kept points."""
        within = kept[run[0] : run[1] + 1]
        if int(within.sum()) < 3:
            return 0.0
        log_frequencies = np.log(frequencies_hz[run[0] : run[1] + 1][within])
        return float(
            np.polyfit(log_frequencies, np.log(velocities_m_per_s[run[0] : run[1] + 1][within]), 1)[
                0
            ]
        )

    candidates: list[tuple[int, int]] = []
    below: tuple[int, int] | None = None  # the last run of the mode's, at lower frequencies
    for run in runs:
        higher = (
            below is not None
            and velocities_m_per_s[run[0]] > (1 + HIGHER_RISE) * velocities_m_per_s[below[1]]
            and float(np.mean(slower[run[0] : run[1] + 1][kept[run[0] : run[1] + 1]])) > 0.5
        )
        # Rising with frequency as a constant wavelength does, or slower than any surface wave:
        # an artefact, no mode's.
        within = kept[run[0] : run[1] + 1]
        slow = (
            float(np.median(velocities_m_per_s[run[0] : run[1] + 1][within]))
            < ARTEFACT_SPEED_M_PER_S
        )
        if not higher and not slow and trend(run) < CONSTANT_WAVELENGTH_SLOPE_RATIO:
            candidates.append(run)
            if substantial(run):
                below = run
    # A run of fewer than `min_point_count` is no mode's, as a pick of fewer is none.
    long_enough = [
        run for run in candidates if int(kept[run[0] : run[1] + 1].sum()) >= min_point_count
    ]
    chosen = long_enough or candidates or runs

    def octaves(run: tuple[int, int], reach: bool) -> float:
        """The run's width in octaves (log of its highest frequency over its lowest: the
        wavelengths it spans at a steady velocity, without the fall of a smear's), over its kept
        points within what the window resolves if `reach`; 0 under 2 such points."""
        within = kept[run[0] : run[1] + 1]
        band = frequencies_hz[run[0] : run[1] + 1][within]
        if reach:
            run_wavelengths_m = wavelengths_m[run[0] : run[1] + 1][within]
            band = band[
                (run_wavelengths_m >= (shortest_m or 0.0))
                & (run_wavelengths_m <= (longest_m or np.inf))
            ]
        return math.log(band.max() / band.min()) if band.size >= 2 else 0.0

    widths = [octaves(run, reach=True) for run in chosen]
    if max(widths) <= 0.0:  # none within what the window resolves: their whole bands
        widths = [octaves(run, reach=False) for run in chosen]
    # The widest; the lowest of those nearly as wide: its longer wavelengths inform more ground.
    first, last = next(
        run for run, width in zip(chosen, widths, strict=True) if width >= TIE * max(widths)
    )
    within = np.zeros_like(kept)
    within[first : last + 1] = kept[first : last + 1]
    return within


# How much faster than the run of the mode's below it a run starts, at most, before it is taken
# for a higher mode's: a picked curve's largest step between neighbouring points.
HIGHER_RISE = 0.3
# A run whose velocity rises with frequency at this log-log slope or more is no mode's: a mode
# slows down with frequency, or rises mildly over a bump.
MODE_RISE = 0.5
# Runs at least this fraction as wide as the widest, in octaves, tie with it: the lowest is kept.
TIE = 0.9
# A gap within this fraction of a column of the widest bridged is as wide: a gap is a whole number
# of columns, to the frequencies' float noise.
GAP_MARGIN_IN_COLUMNS = 0.01
# How much faster than the level the ridge climbs, at least, to be bridged: a higher mode, where
# it outshines mode 0, runs half again as fast or more, while a ridge's own wiggle in noise stays
# within a third of its level.
BRIDGED_RISE = 0.4
# How close to the level it held a ridge comes back, as a fraction of it, to be on it again: at
# most LEVEL_BAND faster (the fraction that also bounds the columns holding the level) and
# LEVEL_FALL slower (mode 0 slowing with frequency across the faster ridge; a ridge far slower is
# an artefact's).
LEVEL_BAND = 0.12
LEVEL_FALL = 0.2
# How bright the level's ridge is, at least, as a fraction of the faster ridge's: mode 0 holding its
# level, not a faint ridge under the mode (an alias, a smear's edge) the mode would seem to leave.
LEVEL_STRENGTH = 0.75
# The widest faster ridge bridged, as the log of its frequencies' ratio (0.4: a third wider at its
# top than at its foot, about half an octave), and the fraction of its columns kept at least: a
# higher mode brighter over a short band, a ridge of its own, not the noise or stripes of a wide
# stretch the ridge would seem to come back from.
BRIDGED_WIDTH = 0.4
BRIDGED_KEPT = 0.5


def _faster_ridge(
    frequencies_hz: np.ndarray,
    velocities_m_per_s: np.ndarray,
    strength: np.ndarray,
    kept: np.ndarray,
    min_point_count: int,
) -> np.ndarray:
    """The columns where the ridge followed (`velocities_m_per_s` and its value `strength`, at each
    column) has left its level for a faster ridge it comes back to the level from: those between the
    last kept column within LEVEL_BAND of the level before the rise and the first kept one back
    within it, its median over 5 kept columns too and the next `min_point_count` kept columns'. The
    ridge rises more than BRIDGED_RISE above the level, by a step steeper than JUMP_SLOPE from that
    last column. The level is the one the ridge holds just before: the slowest of its medians over 5
    kept columns at the `min_point_count` kept columns before the rise, all within LEVEL_BAND of it
    (a ridge falling fast, or a stray column far below, holds none), the ridge there at least
    LEVEL_STRENGTH as bright as the faster one. Mode 0 is the slowest mode: the faster ridge is a
    higher mode's, brighter there, mode 0 under it a shoulder whose columns hold no peak of it. A
    ridge that rises gently (a bump of its own) or does not come back stays."""
    faster = np.zeros_like(kept)
    indices = np.flatnonzero(kept)
    if indices.size <= 2 * min_point_count:
        return faster
    kept_frequencies_hz = frequencies_hz[indices]
    kept_velocities_m_per_s = velocities_m_per_s[indices]
    kept_strengths = strength[indices]
    medians = median_filter(kept_velocities_m_per_s, size=5, mode="nearest")
    position = min_point_count
    while position < kept_velocities_m_per_s.size:
        before = medians[position - min_point_count : position]
        level = float(before.min())
        band = (1 + LEVEL_BAND) * level
        if before.max() > band or kept_velocities_m_per_s[position] <= (1 + BRIDGED_RISE) * level:
            position += 1
            continue
        floor = (1 - LEVEL_FALL) * level
        foot = position - 1
        while foot >= 0 and not floor <= kept_velocities_m_per_s[foot] <= band:
            foot -= 1
        back = position + 1
        while back < kept_velocities_m_per_s.size and not (
            floor <= kept_velocities_m_per_s[back] <= band and floor <= medians[back] <= band
        ):
            back += 1
        after = medians[back : back + min_point_count]
        steep = foot >= 0 and (
            math.log(kept_velocities_m_per_s[position] / kept_velocities_m_per_s[foot])
            / math.log(kept_frequencies_hz[position] / kept_frequencies_hz[foot])
            > JUMP_SLOPE
        )
        held = (
            after.size == min_point_count
            and float(after.max()) <= band
            and float(after.min()) >= floor
        )
        bright = float(
            np.median(kept_strengths[position - min_point_count : position])
        ) >= LEVEL_STRENGTH * float(np.median(kept_strengths[foot + 1 : back]))
        narrow = (
            steep
            and back < kept_velocities_m_per_s.size
            and (
                math.log(kept_frequencies_hz[back] / kept_frequencies_hz[foot]) <= BRIDGED_WIDTH
                and (back - foot - 1) >= BRIDGED_KEPT * (indices[back] - indices[foot] - 1)
            )
        )
        if steep and held and bright and narrow:
            faster[indices[foot] + 1 : indices[back]] = True
            position = back
        else:
            position += 1
    return faster


def _levelled(
    frequencies_hz: np.ndarray,
    velocities_m_per_s: np.ndarray,
    ridge: np.ndarray,
    bridged: np.ndarray,
) -> np.ndarray:
    """`ridge` (velocity indices) along its level across each stretch of `bridged` columns: its
    velocity there interpolated, in log-log, between the columns on either side."""
    levelled = ridge.copy()
    columns = np.flatnonzero(bridged)
    for stretch in np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1):
        first, last = int(stretch[0]) - 1, int(stretch[-1]) + 1
        ends = np.log(frequencies_hz[[first, last]])
        level = np.exp(
            np.interp(
                np.log(frequencies_hz[stretch]),
                ends,
                np.log(velocities_m_per_s[ridge[[first, last]]]),
            )
        )
        levelled[stretch] = np.searchsorted(velocities_m_per_s, level, side="left")
    return levelled


def _slower_below(
    values: np.ndarray, velocities_m_per_s: np.ndarray, path: np.ndarray, floor: float
) -> np.ndarray:
    """Per column, whether a slower ridge stands under the pick: a local maximum reaching `floor`
    between SLOWER_BAND times the pick's velocity, where mode 0 lies under a higher mode."""
    low, high = SLOWER_BAND
    inner = (values[:, 1:-1] >= values[:, :-2]) & (values[:, 1:-1] >= values[:, 2:])
    peaks = np.zeros(values.shape, dtype=bool)
    peaks[:, 1:-1] = inner & (values[:, 1:-1] >= floor)
    picked_m_per_s = velocities_m_per_s[path][:, None]
    within = (velocities_m_per_s[None, :] >= low * picked_m_per_s) & (
        velocities_m_per_s[None, :] <= high * picked_m_per_s
    )
    return (peaks & within).any(axis=1)  # pyright: ignore[reportReturnType]


# Where a slower ridge under a pick lies, as fractions of its velocity: mode 0 under a higher mode
# (at 1.3 to 2.5 times mode 0), beyond its own corridor.
SLOWER_BAND = (0.4, 0.8)


def _low_end(
    frequencies_hz: np.ndarray,
    velocities_m_per_s: np.ndarray,
    kept: np.ndarray,
    fall: float,
    length_m: float,
) -> np.ndarray:
    """`kept` without its low-frequency end where the pick slows down toward low frequencies,
    where its wavelengths are longer than the window (`length_m`, m): from the lowest kept point
    up, each more than `fall` slower than the fastest kept point above it there is dropped, until
    one is not. A mode's velocity rises toward its lowest frequencies; one that falls there is the
    near field, or a ridge the window no longer resolves. At shorter wavelengths nothing is cut:
    a bump or a rise stays."""
    indices = np.flatnonzero(kept & (velocities_m_per_s >= length_m * frequencies_hz))
    trimmed = kept.copy()
    for position, index in enumerate(indices.tolist()):
        above = indices[position + 1 :]
        if (
            not above.size
            or velocities_m_per_s[index] >= (1 - fall) * velocities_m_per_s[above].max()
        ):
            break
        trimmed[index] = False
    return trimmed


def _longest_run(mask: np.ndarray) -> slice | None:
    """The longest run of consecutive True values in `mask`, as a slice."""
    best: slice | None = None
    run_start: int | None = None
    for index, value in enumerate([*mask.tolist(), False]):
        if value and run_start is None:
            run_start = index
        elif not value and run_start is not None:
            if best is None or index - run_start > best.stop - best.start:
                best = slice(run_start, index)
            run_start = None
    return best


def _picked(image: DispersionImage, span: slice, tracked: _Tracked) -> np.ndarray:
    """The velocities of `tracked`'s kept points, as a lasso drawn along its corridor picks them
    (pick_lasso): each the brightest peak of its column within the corridor (brightest_peaks;
    where the column has none there, the tracked velocity), cleaned (clean_picks): a peak
    standing apart from its neighbours' (noise, a ridge too broad to place it) gives way to their
    median, where an interpolation over a run of such peaks, at a broad end, would carry them on.

    The search finds which ridge to follow and where it holds; its smoothness, which keeps it on
    one ridge through noise, holds it off the crest where the ridge turns fast (a steep branch,
    its knee, a bump) and where a column's maxima pull its corridor away. Each column's peak is
    that frequency's velocity."""
    kept = tracked.kept
    rows = np.arange(image.frequencies_hz.size)[span][kept]
    grid_m_per_s = image.velocities_m_per_s
    if rows.size == 0:
        return np.empty(0)
    cells = np.arange(grid_m_per_s.size)
    within = (cells[None, :] >= tracked.low[kept, None]) & (
        cells[None, :] <= tracked.high[kept, None]
    )
    values = image.energies[rows]
    found, peaks = brightest_peaks(values, grid_m_per_s, within)
    velocities_m_per_s = grid_m_per_s[tracked.path[kept]]
    velocities_m_per_s[found] = peaks
    neighbours = median_filter(velocities_m_per_s, size=5, mode="nearest")
    return clean_picks(image.frequencies_hz[rows], velocities_m_per_s, fallback=neighbours)


def _lassoed(
    image: DispersionImage,
    picking: Picking,
    start: np.ndarray,
    stop: np.ndarray,
) -> tuple[DispersionCurve | None, np.ndarray] | None:
    """Mode 0 picked inside the picking's lasso as pick_lasso picks, within the search bounds
    `start` to `stop`: each column's brightest peak inside, cleaned, kept where it reaches the
    noise floor as the tracker's points must (min_point_ratio), none where the lasso's edge cuts
    a ridge still rising there; its curve resampled every wavelength_step_m metres of wavelength
    (None when under 2 of its points stay inside). With where the next mode is searched from,
    above the lasso's top; None when the lasso holds fewer than 2 such peaks."""
    lasso_vertices = picking.lasso_vertices or ()
    grid_m_per_s = image.velocities_m_per_s
    cells = np.arange(grid_m_per_s.size)
    inside = (
        lasso_cells(image, lasso_vertices)
        & (cells[None, :] >= start[:, None])
        & (cells[None, :] <= stop[:, None])
    )
    rows, picked = lasso_picks(image, inside, picking.min_point_ratio * noise_floor(image))
    if rows.size < 2:
        return None
    held = np.flatnonzero(inside.any(axis=1))
    span = slice(int(held[0]), int(held[-1]) + 1)
    within = inside[span]
    last = grid_m_per_s.size - 1 - np.argmax(within[:, ::-1], axis=1)
    above = np.full_like(start, grid_m_per_s.size)
    above[span] = np.where(within.any(axis=1), last + 1, grid_m_per_s.size)
    curve = lasso_curve(image, rows, picked, lasso_vertices, 0, picking.wavelength_step_m)
    return curve, above


def _curve(
    image: DispersionImage,
    frequencies_hz: np.ndarray,
    velocities_m_per_s: np.ndarray,
    number: int,
    step_m: float,
) -> DispersionCurve | None:
    """The kept points as a sigpipe curve, like a box's or a lasso's picks (curve_from_picks):
    labelled mode <n>, resampled over wavelength every `step_m` metres, along the curve where its
    wavelength turns back."""
    if frequencies_hz.size < 2:
        return None
    curve = curve_from_picks(image, frequencies_hz, velocities_m_per_s, number)
    return resample_wavelength(curve, step_m=step_m, along=True)
