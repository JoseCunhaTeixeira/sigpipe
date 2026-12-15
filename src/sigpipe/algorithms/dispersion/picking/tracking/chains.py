"""Mode 0's ridges as chains of an image's peaks, and the pieces of them mode 0 runs through.

Each column's peaks (its local maxima above the noise floor) are the nodes; a chain links peaks of
nearby columns whose velocities differ by no more than a ridge turns (a small step, a rise held
tighter than a fall: mode 0 slows down with frequency, a bump rises gently), skipping a few columns
where the ridge dims (each skipped column costs). The best chain is the one whose peaks stand
highest above the noise floor in all (exact dynamic programming over the peaks): a ridge followed
as far as it holds, through columns where a stray maximum (noise, a sidelobe, an alias) stands
elsewhere. Of the image's ridges so found, mode 0 runs through the stretches where each is the
slowest (pieces), from the low frequencies up, never rising far (sequence); a ridge's sidelobes
(sidelobes) and the air wave (air_wave) are no mode's.

An image's values are arrays by frequency then velocity, both regular grids.
"""

import math

import numpy as np
from scipy.optimize import isotonic_regression

from sigpipe.objects.model import Array, Model

# A piece's frequencies compared within this margin: they are the image's grid, to its float
# noise.
FREQUENCY_MARGIN_HZ = 1e-9


class Peaks(Model):
    """The peaks of an image's columns, column by column (ascending), each column's from the
    slowest."""

    columns: Array  # the column of each peak
    cells: Array  # its velocity cell
    velocities_m_per_s: Array  # its velocity, between cells (the parabola through its 3 cells)
    values: Array  # the image's value there
    column_starts: Array  # column i's peaks are [column_starts[i], column_starts[i + 1])


def peaks(
    values: np.ndarray,
    velocities_m_per_s: np.ndarray,
    frequencies_hz: np.ndarray,
    start: np.ndarray,
    stop: np.ndarray,
    floor: float,
    threshold: float,
) -> Peaks:
    """Each column's inner local maxima between `start` and `stop` (cells, included) that reach
    `floor` and `threshold` times the column's largest value there. 0 Hz holds none."""
    frequency_count, velocity_count = values.shape
    cells = np.arange(velocity_count)
    inside = (cells[None, :] >= start[:, None]) & (cells[None, :] <= stop[:, None])
    inside &= (frequencies_hz > 0)[:, None]
    largest = np.where(inside, values, -np.inf).max(axis=1, initial=-np.inf)
    inner = np.zeros_like(inside)
    inner[:, 1:-1] = (
        (values[:, 1:-1] >= values[:, :-2])
        & (values[:, 1:-1] > values[:, 2:])
        & inside[:, :-2]
        & inside[:, 2:]
    )
    inner &= inside & (values >= floor) & (values >= threshold * largest[:, None])
    columns, peak_cells = np.nonzero(inner)
    # Between cells: the vertex of the parabola through the peak's cell and its neighbours.
    below = values[columns, peak_cells - 1]
    here = values[columns, peak_cells]
    above = values[columns, peak_cells + 1]
    curvatures = below - 2 * here + above
    shifts = np.where(
        curvatures < 0, 0.5 * (below - above) / np.where(curvatures < 0, curvatures, -1), 0
    )
    step_m_per_s = (
        float(velocities_m_per_s[1] - velocities_m_per_s[0]) if velocity_count > 1 else 1.0
    )
    return Peaks(
        columns=columns,
        cells=peak_cells,
        velocities_m_per_s=velocities_m_per_s[peak_cells]
        + np.clip(shifts, -0.5, 0.5) * step_m_per_s,
        values=here,
        column_starts=np.searchsorted(columns, np.arange(frequency_count + 1)),
    )


def subset(found: Peaks, keep: np.ndarray, frequency_count: int) -> Peaks:
    """`found`'s peaks where `keep`."""
    columns = found.columns[keep]
    return Peaks(
        columns=columns,
        cells=found.cells[keep],
        velocities_m_per_s=found.velocities_m_per_s[keep],
        values=found.values[keep],
        column_starts=np.searchsorted(columns, np.arange(frequency_count + 1)),
    )


class Linking(Model):
    """How peaks of nearby columns link into a chain."""

    max_skipped_columns: int  # most columns skipped between two linked peaks
    gap_cost: float  # a skipped column's cost, in peaks' scores
    rise: float  # steepest rise, d ln v / d ln f, between linked peaks
    fall: float  # steepest fall


def best_chain(
    found: Peaks,
    frequencies_hz: np.ndarray,
    allowed: np.ndarray,
    scores: np.ndarray,
    jitters: np.ndarray,
    linking: Linking,
) -> np.ndarray:
    """The peaks (indices into `found`, by column) of the chain whose scores, less its skipped
    columns' costs, sum highest: among the `allowed` peaks, each linked to the previous one within
    `linking`'s gap and steps, plus the later peak's `jitters` (a relative step allowed whatever
    the frequencies' ratio: its crest's wobble). Empty when no peak is allowed."""
    frequency_count = found.column_starts.size - 1
    log_frequencies = np.log(np.where(frequencies_hz > 0, frequencies_hz, np.nan))
    log_velocities = np.log(found.velocities_m_per_s)
    best = np.full(found.columns.size, -np.inf)
    back = np.full(found.columns.size, -1)
    for column in range(frequency_count):
        here = np.arange(found.column_starts[column], found.column_starts[column + 1])
        here = here[allowed[here]]
        if not here.size:
            continue
        reached = np.zeros(here.size)
        sources = np.full(here.size, -1)
        for earlier in range(max(0, column - linking.max_skipped_columns - 1), column):
            there = np.arange(found.column_starts[earlier], found.column_starts[earlier + 1])
            there = there[allowed[there] & np.isfinite(best[there])]
            if not there.size:
                continue
            spread = log_frequencies[column] - log_frequencies[earlier]
            steps = log_velocities[here][:, None] - log_velocities[there][None, :]
            wobbles = jitters[here][:, None]
            linked = (steps <= wobbles + linking.rise * spread) & (
                -steps <= wobbles + linking.fall * spread
            )
            candidates = np.where(linked, best[there][None, :], -np.inf) - linking.gap_cost * (
                column - earlier - 1
            )
            chosen = np.argmax(candidates, axis=1)
            totals = candidates[np.arange(here.size), chosen]
            better = totals > reached
            reached[better] = totals[better]
            sources[better] = there[chosen[better]]
        best[here] = scores[here] + reached
        back[here] = sources
    if not np.isfinite(best).any():
        return np.empty(0, dtype=int)
    node = int(np.argmax(best))
    chain = [node]
    while back[node] >= 0:
        node = int(back[node])
        chain.append(node)
    return np.asarray(chain[::-1], dtype=int)


def chain_velocities(
    found: Peaks, chain: np.ndarray, frequencies_hz: np.ndarray
) -> tuple[np.ndarray, slice]:
    """The chain's velocity at each column of its band (its peaks', in log-log between them) and
    that band, as a slice of the columns."""
    columns = found.columns[chain]
    band = slice(int(columns[0]), int(columns[-1]) + 1)
    velocities_m_per_s = np.exp(
        np.interp(
            np.log(frequencies_hz[band]),
            np.log(frequencies_hz[columns]),
            np.log(found.velocities_m_per_s[chain]),
        )
    )
    return velocities_m_per_s, band


def trend(found: Peaks, chain: np.ndarray, frequencies_hz: np.ndarray) -> float:
    """The chain's log-log slope of velocity against frequency (least squares); 0 under 3 peaks."""
    if chain.size < 3:
        return 0.0
    log_frequencies = np.log(frequencies_hz[found.columns[chain]])
    return float(np.polyfit(log_frequencies, np.log(found.velocities_m_per_s[chain]), 1)[0])


def octaves(found: Peaks, chain: np.ndarray, frequencies_hz: np.ndarray) -> float:
    """The chain's band in octaves."""
    ends_hz = frequencies_hz[found.columns[chain[[0, -1]]]]
    return math.log2(ends_hz[1] / ends_hz[0])


def medians(values: np.ndarray, halves: np.ndarray) -> np.ndarray:
    """`values` (a chain's, by frequency) each the median of its neighbours' within its `halves`
    points on either side (fewer at the chain's ends): a crest's steady fall or rise is kept as it
    is (the median of a monotone run is its middle point), its wobble and a stray peak are not."""
    out = np.empty(values.size)
    count = values.size
    for index, half in enumerate(np.asarray(halves, dtype=int).tolist()):
        reach = min(half, index, count - 1 - index)
        out[index] = np.median(values[index - reach : index + reach + 1])
    return out


def means(values: np.ndarray, halves: np.ndarray) -> np.ndarray:
    """`values` each the mean of its neighbours' within its `halves` points on either side: a step
    between two medians (where the scatter has two sides) becomes a ramp."""
    out = np.empty(values.size)
    count = values.size
    for index, half in enumerate(np.asarray(halves, dtype=int).tolist()):
        reach = min(half, index, count - 1 - index)
        out[index] = values[index - reach : index + reach + 1].mean()
    return out


def falling(values: np.ndarray) -> np.ndarray:
    """`values` (ln v by frequency) made to fall with frequency, as little changed as can be
    (isotonic regression): mode 0's lobe rises toward the low frequencies, the noise scattering
    its peaks about it."""
    return np.asarray(isotonic_regression(values, increasing=False).x, dtype=np.float64)


def sidelobes(
    found: Peaks,
    chain: np.ndarray,
    other: np.ndarray,
    frequencies_hz: np.ndarray,
    positions_m: np.ndarray,
    floor: float,
    margin: float,
) -> float:
    """The fraction of `other`'s peaks (all of them) that are `chain`'s sidelobes, within its
    band: no brighter than `chain`'s ridge puts there through the window (a perfect plane wave at
    the chain's velocity, seen by the receivers at `positions_m`, scaled to the chain's value, the
    noise `floor` added in quadrature, times `margin`), or at one of the window's own sidelobes
    (its lobes lie at fixed steps in wavenumber from the main one, about 1.4 / L, 2.5 / L... cycles
    per metre for evenly spaced receivers: wherever the receivers put them) within a quarter of
    1 / L and at most SIDELOBE_FRACTION as bright as the chain. A ridge mostly so is the chain's
    sidelobe, not a mode."""
    velocities_m_per_s, band = chain_velocities(found, chain, frequencies_hz)
    columns = found.columns[other]
    inside = (columns >= band.start) & (columns < band.stop)
    if not inside.any():
        return 0.0
    inside_fraction = float(np.mean(inside))
    other_frequencies_hz = frequencies_hz[columns[inside]]
    lower_m_per_s = found.velocities_m_per_s[other[inside]]
    upper_m_per_s = velocities_m_per_s[columns[inside] - band.start]
    chain_values = np.interp(columns[inside], found.columns[chain], found.values[chain])
    # The step in wavenumber from the chain.
    steps_rad_per_m = 2 * np.pi * other_frequencies_hz * (1 / lower_m_per_s - 1 / upper_m_per_s)
    responses = np.abs(np.exp(1j * steps_rad_per_m[:, None] * positions_m[None, :]).mean(axis=1))
    expected = np.sqrt((responses * chain_values) ** 2 + floor**2)
    length_m = float(positions_m.max() - positions_m.min()) or 1.0
    # Within the main lobe the two ridges are not resolved: neither is the other's sidelobe.
    beyond = np.abs(steps_rad_per_m) >= 2 * np.pi * MAIN_LOBE / length_m
    other_values = found.values[other[inside]]
    faint = beyond & (other_values <= margin * expected)
    lobes_rad_per_m = _sidelobe_steps(positions_m, length_m)
    if lobes_rad_per_m.size:
        distances_rad_per_m = np.abs(
            np.abs(steps_rad_per_m)[:, None] - lobes_rad_per_m[None, :]
        ).min(axis=1)
        near_lobe = distances_rad_per_m <= 2 * np.pi * 0.25 / length_m
        faint |= near_lobe & (other_values <= SIDELOBE_FRACTION * chain_values)
    return inside_fraction * float(np.mean(faint))


def _sidelobe_steps(positions_m: np.ndarray, length_m: float) -> np.ndarray:
    """The wavenumber steps from a plane wave's main lobe to the window's sidelobes: the local
    maxima of the receivers' response out to 4 / L cycles per metre."""
    steps_rad_per_m = np.linspace(0, 2 * np.pi * 4 / length_m, 400)
    responses = np.abs(np.exp(1j * steps_rad_per_m[:, None] * positions_m[None, :]).mean(axis=1))
    inner = (responses[1:-1] > responses[:-2]) & (responses[1:-1] >= responses[2:])
    return steps_rad_per_m[1:-1][inner]


def air_wave(
    found: Peaks,
    chain: np.ndarray,
    frequencies_hz: np.ndarray,
    sound_velocities_m_per_s: tuple[float, float],
) -> bool:
    """Whether `chain` is the air wave: as fast as sound in air (`sound_velocities_m_per_s`, its
    least and its most) and as straight, over at least AIR_OCTAVES, its velocity spreading less
    than AIR_SPREAD (relative) about its median and its log-log slope under AIR_TREND: a wave that
    does not disperse, which no surface wave over a layered ground is over so wide a band (a
    lobe's tail crossing sound's speed still slows down with frequency)."""
    if chain.size < 5 or octaves(found, chain, frequencies_hz) < AIR_OCTAVES:
        return False
    velocities_m_per_s = found.velocities_m_per_s[chain]
    median_m_per_s = float(np.median(velocities_m_per_s))
    spread = float(np.median(np.abs(np.log(velocities_m_per_s / median_m_per_s))))
    straight = abs(trend(found, chain, frequencies_hz)) < AIR_TREND
    least_m_per_s, most_m_per_s = sound_velocities_m_per_s
    return least_m_per_s <= median_m_per_s <= most_m_per_s and spread < AIR_SPREAD and straight


AIR_OCTAVES = 0.4
AIR_SPREAD = 0.01
AIR_TREND = 0.05
# A ridge at one of the window's sidelobes is the chain's when at most this fraction as bright.
SIDELOBE_FRACTION = 0.7
# The main lobe's half width in wavenumber (cycles per metre), times the window's length: closer,
# no sidelobe.
MAIN_LOBE = 0.7


def near(
    found: Peaks, chain: np.ndarray, frequencies_hz: np.ndarray, margins: np.ndarray
) -> np.ndarray:
    """The peaks of `chain`'s ridge: its own and those within their `margins` (relative, per
    peak) of its velocity over its band."""
    velocities_m_per_s, band = chain_velocities(found, chain, frequencies_hz)
    inside = (found.columns >= band.start) & (found.columns < band.stop)
    at = np.where(inside, found.columns - band.start, 0)
    close = inside & (
        np.abs(np.log(found.velocities_m_per_s / velocities_m_per_s[at])) <= np.log1p(margins)
    )
    close[chain] = True
    return close


class Piece(Model):
    """The stretch of a ridge (a chain) where it is the slowest ridge the image holds."""

    peaks: Array  # into Peaks, by column
    ridge: int  # the ridge's number among those given to pieces
    start_hz: float
    end_hz: float
    first_velocity_m_per_s: float  # its velocity at its start (the median of its first peaks)
    last_velocity_m_per_s: float  # at its end
    wavelength_span_in_octaves: float  # the wavelengths it spans: the depths it informs
    frequency_span_in_octaves: float
    frequencies_hz: Array  # its peaks'
    velocities_m_per_s: Array
    brightness: float  # its peaks' median value
    wavelength_in_window_lengths: float  # its wavelengths' median over the window's length


def pieces(
    found: Peaks, ridges: list[np.ndarray], frequencies_hz: np.ndarray, length_m: float
) -> tuple[list[Piece], np.ndarray]:
    """Each column held by the slowest of `ridges` whose band holds it (its velocity there
    interpolated between its peaks), the ridges' peaks in the columns they hold, cut into pieces
    where another ridge holds the columns between: mode 0 is the slowest mode. With, for each
    ridge, the number of its peaks lying above each other ridge (in columns that one holds)."""
    slowest_m_per_s = np.full(frequencies_hz.size, np.inf)
    owners = np.full(frequencies_hz.size, -1)
    above = np.zeros((len(ridges), len(ridges)), dtype=int)
    for number, chain in enumerate(ridges):
        velocities_m_per_s, band = chain_velocities(found, chain, frequencies_hz)
        here = np.arange(band.start, band.stop)
        lower = velocities_m_per_s < slowest_m_per_s[here]
        slowest_m_per_s[here[lower]] = velocities_m_per_s[lower]
        owners[here[lower]] = number
    found_pieces: list[Piece] = []
    for number, chain in enumerate(ridges):
        held = chain[owners[found.columns[chain]] == number]
        # The columns where this ridge lies above another, slower one there.
        others = owners[found.columns[chain]]
        for other in np.unique(others[(others >= 0) & (others != number)]).tolist():
            above[number, other] = int(np.count_nonzero(others == other))
        if held.size < 2:
            continue
        columns = found.columns[held]
        # Cut where another ridge holds a column between two of its peaks.
        cuts = []
        for position in range(held.size - 1):
            between = owners[columns[position] + 1 : columns[position + 1]]
            if np.any((between >= 0) & (between != number)):
                cuts.append(position + 1)
        for part in np.split(held, cuts):
            if part.size >= 2:
                found_pieces.append(_piece(found, part, number, frequencies_hz, length_m))
    return sorted(found_pieces, key=lambda piece: piece.start_hz), above


def _piece(
    found: Peaks, part: np.ndarray, ridge: int, frequencies_hz: np.ndarray, length_m: float
) -> Piece:
    """The piece of `ridge` made of the peaks `part` (by column)."""
    part_frequencies_hz = frequencies_hz[found.columns[part]]
    part_velocities_m_per_s = found.velocities_m_per_s[part]
    longest_m = part_velocities_m_per_s[:3].max() / part_frequencies_hz[0]
    shortest_m = part_velocities_m_per_s[-3:].min() / part_frequencies_hz[-1]
    return Piece(
        peaks=part,
        ridge=ridge,
        start_hz=float(part_frequencies_hz[0]),
        end_hz=float(part_frequencies_hz[-1]),
        first_velocity_m_per_s=float(np.median(part_velocities_m_per_s[:3])),
        last_velocity_m_per_s=float(np.median(part_velocities_m_per_s[-3:])),
        wavelength_span_in_octaves=float(math.log2(longest_m / shortest_m)),
        frequency_span_in_octaves=float(
            math.log2(part_frequencies_hz[-1] / part_frequencies_hz[0])
        ),
        frequencies_hz=part_frequencies_hz,
        velocities_m_per_s=part_velocities_m_per_s,
        brightness=float(np.median(found.values[part])),
        wavelength_in_window_lengths=float(np.median(part_velocities_m_per_s / part_frequencies_hz))
        / max(length_m, 1e-9),
    )


def _octaves_between(earlier_hz: float, later_hz: float) -> float:
    """The octaves from `earlier_hz` up to `later_hz`, either held off 0."""
    return math.log2(max(later_hz, 1e-9) / max(earlier_hz, 1e-9))


def entered(
    found: Peaks,
    found_pieces: list[Piece],
    frequencies_hz: np.ndarray,
    length_m: float,
    bump: float,
    join_octaves: float,
    min_point_count: int,
    steep: float,
) -> list[Piece]:
    """`found_pieces` and, for a piece starting more than `bump` above where one before it ends
    (within `join_octaves`), its rest from where it comes within `bump` of that end (its next
    peaks' median), within `join_octaves` too, when it falls that far more steeply than `steep`
    in |d ln v / d ln f|: mode 0 going on after a vertical blob whose flank its ridge followed
    down, the blob left out (a higher mode nears mode 0's level flattening, as mode 0 does)."""
    out = list(found_pieces)
    seen: set[tuple[int, int]] = set()
    for before in found_pieces:
        for piece in found_pieces:
            if (
                piece is before
                or before.end_hz > piece.start_hz + FREQUENCY_MARGIN_HZ
                or piece.first_velocity_m_per_s <= (1 + bump) * before.last_velocity_m_per_s
            ):
                continue
            if _octaves_between(before.end_hz, piece.start_hz) > join_octaves:
                continue
            ahead_m_per_s = np.array(
                [
                    np.median(piece.velocities_m_per_s[index : index + 3])
                    for index in range(piece.velocities_m_per_s.size)
                ]
            )
            within = (ahead_m_per_s <= (1 + bump) * before.last_velocity_m_per_s) & (
                piece.frequencies_hz <= before.end_hz * 2**join_octaves
            )
            index = int(np.argmax(within))
            if not within[index] or index == 0 or piece.peaks.size - index < min_point_count:
                continue
            fall = math.log(ahead_m_per_s[index] / piece.first_velocity_m_per_s)
            if fall > -steep * math.log(piece.frequencies_hz[index] / piece.start_hz):
                continue
            if (key := (piece.ridge, int(piece.peaks[index]))) not in seen:
                seen.add(key)
                out.append(
                    _piece(found, piece.peaks[index:], piece.ridge, frequencies_hz, length_m)
                )
    return sorted(out, key=lambda piece: piece.start_hz)


def sequence(
    found_pieces: list[Piece],
    above: np.ndarray,
    bump: float,
    join_octaves: float,
    least_octaves: float,
    bright: float,
    reach_in_window_lengths: float,
    min_point_count: int,
    fall: float,
    return_width: float,
) -> list[Piece]:
    """The pieces mode 0 runs through, from the low frequencies up: each starting no more than
    `bump` faster than the one before it ends (mode 0 slows down with frequency, rising gently
    over a bump) nor falling more steeply than `fall` in |d ln v / d ln f| (and `bump`) across
    the gap, at most `join_octaves` after it, the widest band of frequencies in all; one starting
    higher but coming within `bump` of it within `return_width` of ln f is mode 0 going on after a
    faster blob (the rise left out later). A piece starting further above the end of a ridge's
    piece before it within `join_octaves` is a higher mode's (mode 0 being slower there), left
    out, where that piece is at least `bright` as bright and either its ridge lies under the
    piece's ridge over `min_point_count` peaks (the piece's ridge seen above a slower mode) or it
    is mode 0's by itself: `least_octaves` of wavelength wide at least, its wavelengths mostly
    within `reach_in_window_lengths` (not a faint artefact at the band's low end). `above`: for
    each ridge, how many of its peaks lie above each other ridge (pieces)."""

    def comes_back(before: Piece, piece: Piece) -> bool:
        """Whether `piece`, starting above `before`'s end, comes within `bump` of it within
        `return_width` of ln f from its start: mode 0 going on after a faster blob or a stripe's
        top, not a higher mode."""
        near_start = piece.frequencies_hz <= piece.start_hz * math.exp(return_width)
        return bool(
            np.any(
                piece.velocities_m_per_s[near_start] <= (1 + bump) * before.last_velocity_m_per_s
            )
        )

    def higher(piece: Piece) -> bool:
        return any(
            before.end_hz <= piece.start_hz + FREQUENCY_MARGIN_HZ
            and _octaves_between(before.end_hz, piece.start_hz) <= join_octaves
            and piece.first_velocity_m_per_s > (1 + bump) * before.last_velocity_m_per_s
            and not comes_back(before, piece)
            and before.brightness >= bright * piece.brightness
            and (
                (
                    before.ridge != piece.ridge
                    and above[piece.ridge, before.ridge] >= min_point_count
                )
                or (
                    before.wavelength_span_in_octaves >= least_octaves
                    and before.wavelength_in_window_lengths <= reach_in_window_lengths
                )
            )
            for before in found_pieces
            if before is not piece
        )

    eligible = [not higher(piece) for piece in found_pieces]
    if not any(eligible):
        return []
    best = [0.0] * len(found_pieces)
    back = [-1] * len(found_pieces)
    for position, piece in enumerate(found_pieces):
        if not eligible[position]:
            best[position] = -math.inf
            continue
        best[position] = piece.frequency_span_in_octaves
        for earlier in range(position):
            before = found_pieces[earlier]
            if not eligible[earlier] or before.end_hz > piece.start_hz + FREQUENCY_MARGIN_HZ:
                continue
            spread = math.log(max(piece.start_hz, 1e-9) / max(before.end_hz, 1e-9))
            rises = piece.first_velocity_m_per_s > (1 + bump) * before.last_velocity_m_per_s
            falls = piece.first_velocity_m_per_s < (
                before.last_velocity_m_per_s * math.exp(-fall * spread) / (1 + bump)
            )
            if (
                spread > join_octaves * math.log(2)
                or (rises and not comes_back(before, piece))
                or falls
            ):
                continue
            if best[earlier] + piece.frequency_span_in_octaves > best[position]:
                best[position] = best[earlier] + piece.frequency_span_in_octaves
                back[position] = earlier
    position = int(np.argmax(best))
    chosen = [found_pieces[position]]
    while back[position] >= 0:
        position = back[position]
        chosen.append(found_pieces[position])
    return chosen[::-1]


def overtaken(
    found: Peaks,
    lower: np.ndarray,
    upper: np.ndarray,
    frequencies_hz: np.ndarray,
    rise: float,
    min_point_count: int,
    bright: float,
) -> bool:
    """Whether `lower` lies under `upper`, less than `bright` as bright as `upper` over their
    common band, and `upper` goes on past `lower`'s top end (at least `min_point_count` peaks)
    more than `rise` times as fast as `lower` ends: were `lower` mode 0, mode 0 would rise so
    there; `upper` is the mode, `lower` an artefact under it (a slow wave, the edge of a
    smear)."""
    top = found.columns[lower[-1]]
    columns = found.columns[upper]
    if np.count_nonzero(columns > top) < min_point_count or columns[0] > top:
        return False
    velocities_m_per_s, band = chain_velocities(found, upper, frequencies_hz)
    lower_columns = found.columns[lower]
    at = np.clip(lower_columns - band.start, 0, velocities_m_per_s.size - 1)
    within = (lower_columns >= band.start) & (lower_columns < band.stop)
    if not within.any():
        return False
    ratios = found.velocities_m_per_s[lower][within] / velocities_m_per_s[at][within]
    if np.median(ratios) >= 1:
        return False
    after_m_per_s = found.velocities_m_per_s[upper[columns > top][:3]]
    common = (columns >= lower_columns[0]) & (columns <= top)
    dimmer = not common.any() or float(np.median(found.values[lower])) < bright * float(
        np.median(found.values[upper[common]])
    )
    ends_m_per_s = float(np.median(found.velocities_m_per_s[lower[-3:]]))
    return dimmer and float(np.median(after_m_per_s)) > rise * ends_m_per_s


def lies_under(
    found: Peaks,
    lower: np.ndarray,
    upper: np.ndarray,
    frequencies_hz: np.ndarray,
    min_point_count: int,
) -> bool:
    """Whether at least `min_point_count` of `lower`'s peaks lie within `upper`'s band and under
    it."""
    velocities_m_per_s, band = chain_velocities(found, upper, frequencies_hz)
    columns = found.columns[lower]
    inside = (columns >= band.start) & (columns < band.stop)
    if np.count_nonzero(inside) < min_point_count:
        return False
    under = (
        found.velocities_m_per_s[lower][inside] < velocities_m_per_s[columns[inside] - band.start]
    )
    return int(np.count_nonzero(under)) >= min_point_count
