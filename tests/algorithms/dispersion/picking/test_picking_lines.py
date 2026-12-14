"""The line's mode picker: each image's ridges as segments, labelled mode 0, mode 1, mode 2 or none
along the whole line at once, on analytic images (Gaussian ridges over the noise floor)."""

import math
from collections.abc import Callable, Sequence

import numpy as np
import pytest
from pydantic import ValidationError

from sigpipe.algorithms.dispersion.picking.line import label_line, mode_points, segments_of
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import DispersionImage
from sigpipe.objects.dispersion.picking import (
    REACHED_WAVELENGTH_IN_WINDOW_LENGTHS,
    LineRules,
    Segment,
    Verdict,
    WindowSegments,
)

SPACING_M = 1.0  # m
N = 24  # receivers: the floor 1/sqrt(24)
FREQUENCIES_HZ = np.arange(2.0, 60.0, 0.5)
VELOCITIES_M_PER_S = np.linspace(1.0, 1_000.0, 1_000)
ACQUISITION = LinearAcquisition(
    source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
    receivers=tuple(Coordinate(x_m=2.0 + k * SPACING_M, y_m=0.0, z_m=0.0) for k in range(N)),
)

type Ridge = tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]


def mode_0(frequencies_hz: np.ndarray) -> np.ndarray:
    return 150 + 250 * np.exp(-frequencies_hz / 15)


def mode_1(frequencies_hz: np.ndarray) -> np.ndarray:
    return 1.8 * mode_0(frequencies_hz)


def everywhere(frequencies_hz: np.ndarray) -> np.ndarray:
    return np.ones_like(frequencies_hz)


def above(frequency_hz: float) -> Callable[[np.ndarray], np.ndarray]:
    return lambda frequencies_hz: (frequencies_hz >= frequency_hz).astype(float)


def image(ridges: Sequence[Ridge]) -> DispersionImage:
    """Each ridge (its velocity and its amplitude, 0 to 1, at each frequency) over the floor."""
    floor = 1 / math.sqrt(N)
    values = np.zeros((FREQUENCIES_HZ.size, VELOCITIES_M_PER_S.size))
    for velocity_m_per_s, amplitude in ridges:
        ridge_velocity_m_per_s = velocity_m_per_s(FREQUENCIES_HZ)[:, None]
        values = np.maximum(
            values,
            amplitude(FREQUENCIES_HZ)[:, None]
            * np.exp(
                -0.5
                * (
                    (VELOCITIES_M_PER_S[None, :] - ridge_velocity_m_per_s)
                    / (0.04 * ridge_velocity_m_per_s)
                )
                ** 2
            ),
        )
    return DispersionImage(
        energies=floor + (1 - floor) * values,
        frequencies_hz=FREQUENCIES_HZ,
        velocities_m_per_s=VELOCITIES_M_PER_S,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=ACQUISITION,
        position=ACQUISITION.mid_position_m,
    )


def window(xmid_m: float, ridges: Sequence[Ridge]) -> WindowSegments:
    return WindowSegments(xmid_m=xmid_m, segments=tuple(segments_of(image(ridges), LineRules())))


def labels_by_velocity(found: WindowSegments, labels: Sequence[int | None]) -> list[int | None]:
    """A window's labels, its segments from the slowest."""
    order = np.argsort([float(np.median(one.velocities_m_per_s)) for one in found.segments])
    return [labels[i] for i in order]


def test_segments_follow_each_ridge_up_to_three_window_lengths_of_wavelength() -> None:
    ridges = image([(mode_0, everywhere), (mode_1, above(15.0))])
    # The line picker keeps what the window reaches, as the tracker and the checks read it.
    assert LineRules().max_wavelength_in_window_lengths == REACHED_WAVELENGTH_IN_WINDOW_LENGTHS
    assert REACHED_WAVELENGTH_IN_WINDOW_LENGTHS == 3.0

    found = segments_of(ridges, LineRules())

    assert len(found) == 2
    slow, fast = sorted(found, key=lambda one: one.velocity_m_per_s)
    # Mode 0's wavelength is three window lengths (69 m) at 4.8 Hz: kept from the next frequency up.
    assert slow.frequencies_hz[0] == pytest.approx(5.0) and slow.frequencies_hz[-1] >= 59.0
    assert np.max(slow.velocities_m_per_s / slow.frequencies_hz) <= 3 * 23.0
    assert 14.5 <= fast.frequencies_hz[0] <= 16.0
    assert np.allclose(slow.velocities_m_per_s, mode_0(slow.frequencies_hz), rtol=0.02)


def test_segments_without_a_wavelength_limit_reach_the_images_lowest_frequency() -> None:
    found = segments_of(
        image([(mode_0, everywhere)]), LineRules(max_wavelength_in_window_lengths=None)
    )

    (slow,) = found
    # From the image's lowest frequency up, past the window's reach (3 window lengths, 69 m).
    assert slow.frequencies_hz[0] <= FREQUENCIES_HZ[0] + 0.5
    assert np.max(slow.velocities_m_per_s / slow.frequencies_hz) > 3 * 23.0


def wide_image(
    ridges: Sequence[tuple[Callable[[np.ndarray], np.ndarray], float, float]],
) -> DispersionImage:
    """Each ridge (its velocity, from and to Hz) as wide in frequency as a phase shift's: a
    Gaussian in ln f and ln v about each point of its curve, over the floor."""
    values = np.zeros((FREQUENCIES_HZ.size, VELOCITIES_M_PER_S.size))
    for velocity_m_per_s, low, high in ridges:
        curve_frequencies_hz = np.linspace(low, high, 3_000)
        for frequency_hz, ridge_velocity_m_per_s in zip(
            curve_frequencies_hz, velocity_m_per_s(curve_frequencies_hz), strict=True
        ):
            across = np.exp(-0.5 * (np.log(FREQUENCIES_HZ / frequency_hz) / 0.03) ** 2)[:, None]
            values = np.maximum(
                values,
                across
                * np.exp(-0.5 * (np.log(VELOCITIES_M_PER_S / ridge_velocity_m_per_s) / 0.04) ** 2)[
                    None, :
                ],
            )
    floor = 1 / math.sqrt(N)
    return DispersionImage(
        energies=floor + (1 - floor) * values,
        frequencies_hz=FREQUENCIES_HZ,
        velocities_m_per_s=VELOCITIES_M_PER_S,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=ACQUISITION,
        position=ACQUISITION.mid_position_m,
    )


def lobe(frequencies_hz: np.ndarray) -> np.ndarray:
    """Mode 0 rising steeply under 15 Hz (v ~ f^-4), as its lobe at the lowest frequencies."""
    return mode_0(frequencies_hz) * np.where(
        frequencies_hz < 15.0, (15.0 / frequencies_hz) ** 4, 1.0
    )


def test_mode_0s_lobe_is_followed_up_its_steep_branch() -> None:
    steep = wide_image([(lobe, float(FREQUENCIES_HZ[0]), float(FREQUENCIES_HZ[-1]))])
    line = [
        WindowSegments(xmid_m=x, segments=tuple(segments_of(steep, LineRules()))) for x in range(3)
    ]
    # Up the lobe while the image stays bright between columns, to three window lengths (69 m):
    # split at its knee, its pieces one mode.
    frequencies_hz, velocities_m_per_s = mode_points(label_line(line, LineRules())[1])[0]
    lowest = int(np.argmin(frequencies_hz))
    assert frequencies_hz[lowest] <= 12.5 and velocities_m_per_s[lowest] >= 500.0
    assert frequencies_hz.max() >= 59.0
    # The slope rule alone stops where the lobe steepens past it.
    alone = segments_of(steep, LineRules(bridge=1.0))
    assert min(float(one.frequencies_hz[0]) for one in alone) >= 13.0


def test_a_steep_branch_running_into_mode_0_is_another_mode() -> None:
    def branch(frequencies_hz: np.ndarray) -> np.ndarray:
        return mode_0(frequencies_hz) * (22.0 / frequencies_hz) ** 3  # down onto mode 0 at 22 Hz

    # Mode 0 faint from 15 to 22 Hz, where a higher mode's steep branch runs down into it: one
    # ridge to follow, split where it bends.
    steep = wide_image(
        [(mode_0, 4.0, 15.0), (branch, 14.0, 22.0), (mode_0, 22.0, float(FREQUENCIES_HZ[-1]))]
    )
    line = [
        WindowSegments(xmid_m=x, segments=tuple(segments_of(steep, LineRules()))) for x in range(3)
    ]
    points = mode_points(label_line(line, LineRules())[1])
    frequencies_hz, velocities_m_per_s = points[0]
    # Mode 0 from where its wavelength is three window lengths (69 m, at 4.8 Hz) up.
    assert frequencies_hz.min() == pytest.approx(5.0) and frequencies_hz.max() >= 59.0
    high = frequencies_hz >= 23.0
    assert np.allclose(velocities_m_per_s[high], mode_0(frequencies_hz[high]), rtol=0.03)
    # The branch mode 1, down to where it meets mode 0.
    branch_fs, branch_vs = points[1]
    above = branch_fs <= 20.0
    assert branch_fs.max() <= 22.5 and np.all(branch_vs[above] > 1.2 * mode_0(branch_fs[above]))


def test_segments_leave_out_the_alias_zone_under_two_spacings() -> None:
    def alias(frequencies_hz: np.ndarray) -> np.ndarray:
        return 1.5 * SPACING_M * frequencies_hz  # a wavelength under λmin, two spacings

    found = segments_of(image([(mode_0, everywhere), (alias, everywhere)]), LineRules())
    assert len(found) == 1


def test_the_slowest_ridge_alone_is_mode_0_at_every_window() -> None:
    line = [window(x, [(mode_0, everywhere)]) for x in range(5)]
    labelled = label_line(line, LineRules())
    assert [list(one.labels) for one in labelled] == [[0]] * 5


def test_two_ridges_are_mode_0_and_mode_1_from_the_slowest() -> None:
    line = [window(x, [(mode_0, everywhere), (mode_1, above(15.0))]) for x in range(5)]
    labelled = label_line(line, LineRules())
    for found, result in zip(line, labelled, strict=True):
        assert labels_by_velocity(found, result.labels) == [0, 1]


def test_a_window_without_mode_0_reads_its_ridge_as_mode_1_from_its_neighbours() -> None:
    line = [
        window(
            x, [(mode_1, above(15.0))] if x == 3 else [(mode_0, everywhere), (mode_1, above(15.0))]
        )
        for x in range(7)
    ]
    labelled = label_line(line, LineRules())
    assert list(labelled[3].labels) == [1]
    for i in (0, 1, 2, 4, 5, 6):
        assert labels_by_velocity(line[i], labelled[i].labels) == [0, 1]


def test_an_anchor_is_kept_and_the_rest_labelled_around_it() -> None:
    anchor_frequencies_hz = FREQUENCIES_HZ[FREQUENCIES_HZ >= 20.0]
    anchors = {1: (anchor_frequencies_hz, mode_1(anchor_frequencies_hz))}  # Mode 1, given
    line = [
        WindowSegments(
            xmid_m=float(x),
            segments=tuple(
                segments_of(image([(mode_0, everywhere), (mode_1, above(15.0))]), LineRules())
            ),
            anchors=anchors if x == 2 else {},
        )
        for x in range(5)
    ]
    labelled = label_line(line, LineRules())
    kept = labelled[2]
    # The anchor's band of its ridge is left to it; the ridge past it labelled its mode.
    assert sorted(label for label in kept.labels if label is not None) == [0, 1]
    (beside,) = [one for one, label in zip(kept.segments, kept.labels, strict=True) if label == 1]
    assert float(beside.frequencies_hz.max()) < 20.0
    assert kept.anchors == anchors


def _verdict(segment: Segment, labels: set[int]) -> Verdict:
    return Verdict(
        min_frequency_hz=float(segment.frequencies_hz[0]),
        max_frequency_hz=float(segment.frequencies_hz[-1]),
        velocity_m_per_s=float(np.median(segment.velocities_m_per_s)),
        labels=frozenset(labels),
    )


def test_a_reviews_verdict_takes_a_piece_out_of_its_mode() -> None:
    line = [window(x, [(mode_0, everywhere), (mode_1, above(15.0))]) for x in range(3)]
    fast = max(line[1].segments, key=lambda one: float(np.median(one.velocities_m_per_s)))
    # Said no mode in the middle window: left out there, its neighbours' mode 1 as they were.
    line[1] = WindowSegments(
        xmid_m=1.0, segments=line[1].segments, verdicts=(_verdict(fast, {-1}),)
    )
    labelled = label_line(line, LineRules())
    assert labels_by_velocity(line[1], labelled[1].labels) == [0, None]
    assert labels_by_velocity(line[0], labelled[0].labels) == [0, 1]


def test_verdicts_no_labelling_can_keep_are_set_aside() -> None:
    line = [window(x, [(mode_0, everywhere), (mode_1, above(15.0))]) for x in range(3)]
    slow, fast = sorted(line[1].segments, key=lambda one: float(np.median(one.velocities_m_per_s)))
    # Both said mode 0 where they overlap: no labelling keeps both, the window labelled as before.
    both = (_verdict(slow, {0}), _verdict(fast, {0}))
    line[1] = WindowSegments(xmid_m=1.0, segments=line[1].segments, verdicts=both)
    labelled = label_line(line, LineRules())
    assert labels_by_velocity(line[1], labelled[1].labels) == [0, 1]


def test_the_labels_are_the_same_every_time() -> None:
    line = [
        window(
            x, [(mode_1, above(15.0))] if x == 3 else [(mode_0, everywhere), (mode_1, above(15.0))]
        )
        for x in range(7)
    ]
    first = label_line(line, LineRules())
    second = label_line(line, LineRules())
    assert [one.labels for one in first] == [one.labels for one in second]
    assert [one.margins for one in first] == [one.margins for one in second]


def test_each_labelled_segment_has_a_positive_margin() -> None:
    line = [window(x, [(mode_0, everywhere), (mode_1, above(15.0))]) for x in range(5)]
    for result in label_line(line, LineRules()):
        assert all(margin is not None and margin > 0 for margin in result.margins)


def test_a_piece_past_a_gap_far_faster_than_mode_0_was_going_is_not_mode_0() -> None:
    def low(frequencies_hz: np.ndarray) -> np.ndarray:
        return (frequencies_hz < 20.0).astype(float)

    def faster_high(frequencies_hz: np.ndarray) -> np.ndarray:
        return 1.5 * mode_0(frequencies_hz)

    line = [window(x, [(mode_0, low), (faster_high, above(26.0))]) for x in range(3)]
    for found, result in zip(line, label_line(line, LineRules()), strict=True):
        # The pieces by frequency: mode 0 under 20 Hz, the faster one past the gap another mode
        # (its median is the slower: it lies at higher frequencies).
        by_frequency = [
            result.labels[i] for i in np.argsort([one.frequencies_hz[0] for one in found.segments])
        ]
        assert by_frequency[0] == 0
        assert by_frequency[1] != 0


def test_two_higher_ridges_overlapping_a_little_are_numbered_from_the_slower() -> None:
    def between(low: float, high: float) -> Callable[[np.ndarray], np.ndarray]:
        return lambda frequencies_hz: ((frequencies_hz >= low) & (frequencies_hz <= high)).astype(
            float
        )

    def slower(frequencies_hz: np.ndarray) -> np.ndarray:
        return 1.6 * mode_0(frequencies_hz)

    def faster(frequencies_hz: np.ndarray) -> np.ndarray:
        return 2.2 * mode_0(frequencies_hz)

    # Mode 1 from 12 Hz fading at 24, mode 2 from 22.5 Hz on, faster where both are: mode 2 without
    # mode 1 visible under most of it, as mode 1 often fades.
    ridges = [(mode_0, everywhere), (slower, between(12.0, 24.0)), (faster, between(22.5, 45.0))]
    line = [window(x, ridges) for x in range(3)]
    for found, result in zip(line, label_line(line, LineRules()), strict=True):
        assert labels_by_velocity(found, result.labels) == [0, 1, 2]


def test_the_slowest_ridge_at_the_lowest_frequencies_stays_mode_0() -> None:
    def between(low: float, high: float) -> Callable[[np.ndarray], np.ndarray]:
        return lambda frequencies_hz: ((frequencies_hz >= low) & (frequencies_hz <= high)).astype(
            float
        )

    def lower_ridge(frequencies_hz: np.ndarray) -> np.ndarray:
        return 300.0 + 0 * frequencies_hz

    def slower_above(frequencies_hz: np.ndarray) -> np.ndarray:
        return 180.0 + 0 * frequencies_hz

    # A ridge from 5 to 35 Hz, then one far slower from 37 Hz on that cannot continue it: the
    # first is mode 0 (no mode starts under the one below it), the second no mode past it.
    ridges = [(lower_ridge, between(5.0, 35.0)), (slower_above, between(37.0, 59.0))]
    line = [window(x, ridges) for x in range(3)]
    for found, result in zip(line, label_line(line, LineRules()), strict=True):
        by_frequency = [
            result.labels[i] for i in np.argsort([one.frequencies_hz[0] for one in found.segments])
        ]
        assert by_frequency == [0, None]


def test_a_fragment_of_mode_0s_ridge_is_no_higher_mode() -> None:
    def piece(low: float, high: float, scale: Callable[[np.ndarray], np.ndarray]) -> Segment:
        frequencies_hz = FREQUENCIES_HZ[(low <= FREQUENCIES_HZ) & (high >= FREQUENCIES_HZ)]
        return Segment(
            frequencies_hz=frequencies_hz,
            velocities_m_per_s=mode_0(frequencies_hz) * scale(frequencies_hz),
            strengths=np.ones(frequencies_hz.size),
        )

    def on_mode_0(frequencies_hz: np.ndarray) -> np.ndarray:
        return np.ones_like(frequencies_hz)

    def bumped(frequencies_hz: np.ndarray) -> np.ndarray:
        return np.where(
            frequencies_hz < 30.25, 1.2, 1.0
        )  # 20 % up at its first point, then on mode 0

    # Mode 0 broken from 30 to 35 Hz, where a piece of its ridge starts too fast to join it: one
    # ridge, which a higher mode cannot share.
    segments = (
        piece(5.0, 29.5, on_mode_0),
        piece(30.0, 33.0, bumped),
        piece(35.5, 59.5, on_mode_0),
    )
    line = [WindowSegments(xmid_m=float(x), segments=segments) for x in range(3)]
    for result in label_line(line, LineRules()):
        assert result.labels[0] == 0 and result.labels[2] == 0
        assert result.labels[1] != 1


def test_two_pieces_of_mode_0_meeting_at_a_point_are_one_mode() -> None:
    def low(frequencies_hz: np.ndarray) -> np.ndarray:
        return (frequencies_hz <= 30.0).astype(float)

    def high(frequencies_hz: np.ndarray) -> np.ndarray:
        return (frequencies_hz >= 30.0).astype(float)

    def stepped(frequencies_hz: np.ndarray) -> np.ndarray:
        return 0.85 * mode_0(frequencies_hz)  # 15 % slower from 30 Hz on: the link breaks there

    line = [window(x, [(mode_0, low), (stepped, high)]) for x in range(3)]
    for result in label_line(line, LineRules()):
        assert len(result.segments) == 2
        assert list(result.labels) == [0, 0]


def test_two_pieces_of_mode_0_apart_across_a_wide_gap_are_one_mode() -> None:
    # Mode 0 falling by a third across a gap from 9.5 to 20 Hz, more than join_fall allows between
    # pieces that nearly meet, as little as its links allow over the gap: one mode.
    def steep(frequencies_hz: np.ndarray) -> np.ndarray:
        return 420.0 * (frequencies_hz / 8.0) ** -0.45

    def low(frequencies_hz: np.ndarray) -> np.ndarray:
        return ((frequencies_hz >= 7.0) & (frequencies_hz <= 9.5)).astype(float)

    line = [window(x, [(steep, low), (steep, above(20.0))]) for x in range(3)]
    for result in label_line(line, LineRules()):
        assert len(result.segments) == 2
        assert list(result.labels) == [0, 0]


def test_a_peak_split_in_two_close_maxima_is_one_ridge() -> None:
    def twin(frequencies_hz: np.ndarray) -> np.ndarray:
        return 1.05 * mode_0(frequencies_hz)

    def weaker(frequencies_hz: np.ndarray) -> np.ndarray:
        return 0.9 * np.ones_like(frequencies_hz)

    found = segments_of(image([(mode_0, everywhere), (twin, weaker)]), LineRules())
    assert len(found) == 1


def test_mode_points_keep_the_stronger_point_where_a_modes_pieces_meet() -> None:
    def low(frequencies_hz: np.ndarray) -> np.ndarray:
        return (frequencies_hz <= 30.0).astype(float)

    def high(frequencies_hz: np.ndarray) -> np.ndarray:
        return 0.5 * (frequencies_hz >= 30.0)

    def stepped(frequencies_hz: np.ndarray) -> np.ndarray:
        return 0.85 * mode_0(frequencies_hz)

    line = [window(x, [(mode_0, low), (stepped, high)]) for x in range(3)]
    frequencies_hz, velocities_m_per_s = mode_points(label_line(line, LineRules())[1])[0]
    assert np.unique(frequencies_hz).size == frequencies_hz.size
    at = np.flatnonzero(frequencies_hz == 30.0)
    assert at.size == 1 and np.isclose(
        velocities_m_per_s[at[0]], mode_0(np.array([30.0]))[0], rtol=0.02
    )


def test_mode_points_gather_each_labels_segments_in_frequency_order() -> None:
    line = [window(x, [(mode_0, everywhere), (mode_1, above(15.0))]) for x in range(3)]
    result = label_line(line, LineRules())[1]
    points = mode_points(result)
    assert sorted(points) == [0, 1]
    frequencies_hz, velocities_m_per_s = points[0]
    assert np.all(np.diff(frequencies_hz) > 0)
    assert np.allclose(velocities_m_per_s, mode_0(frequencies_hz), rtol=0.02)


def test_line_rules_named_as_before_are_refused_by_name() -> None:
    # The rules are named in full: a form saved under their old short names is refused, naming
    # what it holds, never read with defaults (the script for people converts it).
    old = {"vmin": 30.0, "max_gap_hz": 2.0, "min_points": 5, "most_segments": 8, "unexplained": 1.0}

    with pytest.raises(ValidationError) as caught:
        LineRules.model_validate(old)

    assert {error["loc"][0] for error in caught.value.errors()} == set(old)
