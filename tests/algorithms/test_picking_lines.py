"""The line's mode picker: each image's ridges as segments, labelled M0, M1, M2 or none along the
whole line at once, on analytic images (Gaussian ridges over the noise floor)."""

import math
from collections.abc import Callable, Sequence

import numpy as np

from sigpipe.algorithms.picking.dispersion.lines import (
    LineRules,
    WindowSegments,
    label_line,
    mode_points,
    segments_of,
)
from sigpipe.base import Coordinate, DispersionImage, LinearAcquisition, VelocityType

SPACING = 1.0  # m
N = 24  # receivers: the floor 1/sqrt(24)
FS = np.arange(2.0, 60.0, 0.5)
VS = np.linspace(1.0, 1000.0, 1000)
ACQUISITION = LinearAcquisition(
    source=Coordinate(0.0, 0.0, 0.0),
    receivers=tuple(Coordinate(2.0 + k * SPACING, 0.0, 0.0) for k in range(N)),
)

type Ridge = tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]


def m0(fs: np.ndarray) -> np.ndarray:
    return 150 + 250 * np.exp(-fs / 15)


def m1(fs: np.ndarray) -> np.ndarray:
    return 1.8 * m0(fs)


def everywhere(fs: np.ndarray) -> np.ndarray:
    return np.ones_like(fs)


def above(f: float) -> Callable[[np.ndarray], np.ndarray]:
    return lambda fs: (fs >= f).astype(float)


def image(ridges: Sequence[Ridge]) -> DispersionImage:
    """Each ridge (its velocity and its amplitude, 0 to 1, at each frequency) over the floor."""
    floor = 1 / math.sqrt(N)
    values = np.zeros((FS.size, VS.size))
    for velocity, amplitude in ridges:
        v = velocity(FS)[:, None]
        values = np.maximum(
            values, amplitude(FS)[:, None] * np.exp(-0.5 * ((VS[None, :] - v) / (0.04 * v)) ** 2)
        )
    return DispersionImage(
        fv_map=floor + (1 - floor) * values,
        fs=FS,
        vs=VS,
        type=VelocityType.PHASE,
        acquisition=ACQUISITION,
    )


def window(xmid: float, ridges: Sequence[Ridge]) -> WindowSegments:
    return WindowSegments(xmid=xmid, segments=tuple(segments_of(image(ridges), LineRules())))


def labels_by_velocity(found: WindowSegments, labels: Sequence[int | None]) -> list[int | None]:
    """A window's labels, its segments from the slowest."""
    order = np.argsort([float(np.median(one.vs)) for one in found.segments])
    return [labels[i] for i in order]


def test_segments_follow_each_ridge_over_its_band() -> None:
    found = segments_of(image([(m0, everywhere), (m1, above(15.0))]), LineRules())
    assert len(found) == 2
    slow, fast = sorted(found, key=lambda one: float(np.median(one.vs)))
    # From where its wavelength is within 3 window lengths (69 m) up: no point beyond the reach.
    assert slow.fs[0] <= 6.0 and slow.fs[-1] >= 59.0
    assert np.max(slow.vs / slow.fs) <= 3 * 23.0
    assert 14.5 <= fast.fs[0] <= 16.0
    assert np.allclose(slow.vs, m0(slow.fs), rtol=0.02)


def test_segments_leave_out_the_alias_zone_under_one_spacing() -> None:
    def alias(fs: np.ndarray) -> np.ndarray:
        return 0.8 * SPACING * fs  # a wavelength under one spacing

    found = segments_of(image([(m0, everywhere), (alias, everywhere)]), LineRules())
    assert len(found) == 1


def test_the_slowest_ridge_alone_is_m0_at_every_window() -> None:
    line = [window(x, [(m0, everywhere)]) for x in range(5)]
    labelled = label_line(line, LineRules())
    assert [list(one.labels) for one in labelled] == [[0]] * 5


def test_two_ridges_are_m0_and_m1_from_the_slowest() -> None:
    line = [window(x, [(m0, everywhere), (m1, above(15.0))]) for x in range(5)]
    labelled = label_line(line, LineRules())
    for found, result in zip(line, labelled, strict=True):
        assert labels_by_velocity(found, result.labels) == [0, 1]


def test_a_window_without_m0_reads_its_ridge_as_m1_from_its_neighbours() -> None:
    line = [
        window(x, [(m1, above(15.0))] if x == 3 else [(m0, everywhere), (m1, above(15.0))])
        for x in range(7)
    ]
    labelled = label_line(line, LineRules())
    assert list(labelled[3].labels) == [1]
    for i in (0, 1, 2, 4, 5, 6):
        assert labels_by_velocity(line[i], labelled[i].labels) == [0, 1]


def test_a_hand_curve_is_kept_and_the_rest_labelled_around_it() -> None:
    hand_fs = FS[FS >= 20.0]
    hand = {1: (hand_fs, m1(hand_fs))}  # M1, picked by hand
    line = [
        WindowSegments(
            xmid=float(x),
            segments=tuple(segments_of(image([(m0, everywhere), (m1, above(15.0))]), LineRules())),
            hand=hand if x == 2 else {},
        )
        for x in range(5)
    ]
    labelled = label_line(line, LineRules())
    kept = labelled[2]
    # The automatic segment on the hand curve's ridge is left to the hand curve.
    assert sorted(label for label in kept.labels if label is not None) == [0]
    assert kept.hand == hand


def test_the_labels_are_the_same_every_time() -> None:
    line = [
        window(x, [(m1, above(15.0))] if x == 3 else [(m0, everywhere), (m1, above(15.0))])
        for x in range(7)
    ]
    first = label_line(line, LineRules())
    second = label_line(line, LineRules())
    assert [one.labels for one in first] == [one.labels for one in second]
    assert [one.margins for one in first] == [one.margins for one in second]


def test_each_labelled_segment_has_a_positive_margin() -> None:
    line = [window(x, [(m0, everywhere), (m1, above(15.0))]) for x in range(5)]
    for result in label_line(line, LineRules()):
        assert all(margin is not None and margin > 0 for margin in result.margins)


def test_a_piece_past_a_gap_far_faster_than_m0_was_going_is_not_m0() -> None:
    def low(fs: np.ndarray) -> np.ndarray:
        return (fs < 20.0).astype(float)

    def faster_high(fs: np.ndarray) -> np.ndarray:
        return 1.5 * m0(fs)

    line = [window(x, [(m0, low), (faster_high, above(26.0))]) for x in range(3)]
    for found, result in zip(line, label_line(line, LineRules()), strict=True):
        assert labels_by_velocity(found, result.labels)[0] == 0
        assert labels_by_velocity(found, result.labels)[1] != 0


def test_two_pieces_of_m0_meeting_at_a_point_are_one_mode() -> None:
    def low(fs: np.ndarray) -> np.ndarray:
        return (fs <= 30.0).astype(float)

    def high(fs: np.ndarray) -> np.ndarray:
        return (fs >= 30.0).astype(float)

    def stepped(fs: np.ndarray) -> np.ndarray:
        return 0.85 * m0(fs)  # 15 % slower from 30 Hz on: the link breaks there

    line = [window(x, [(m0, low), (stepped, high)]) for x in range(3)]
    for result in label_line(line, LineRules()):
        assert len(result.segments) == 2
        assert list(result.labels) == [0, 0]


def test_a_peak_split_in_two_close_maxima_is_one_ridge() -> None:
    def twin(fs: np.ndarray) -> np.ndarray:
        return 1.05 * m0(fs)

    def weaker(fs: np.ndarray) -> np.ndarray:
        return 0.9 * np.ones_like(fs)

    found = segments_of(image([(m0, everywhere), (twin, weaker)]), LineRules())
    assert len(found) == 1


def test_mode_points_keep_the_stronger_point_where_a_modes_pieces_meet() -> None:
    def low(fs: np.ndarray) -> np.ndarray:
        return (fs <= 30.0).astype(float)

    def high(fs: np.ndarray) -> np.ndarray:
        return 0.5 * (fs >= 30.0)

    def stepped(fs: np.ndarray) -> np.ndarray:
        return 0.85 * m0(fs)

    line = [window(x, [(m0, low), (stepped, high)]) for x in range(3)]
    fs, vs = mode_points(label_line(line, LineRules())[1])[0]
    assert np.unique(fs).size == fs.size
    at = np.flatnonzero(fs == 30.0)
    assert at.size == 1 and np.isclose(vs[at[0]], m0(np.array([30.0]))[0], rtol=0.02)


def test_mode_points_gather_each_labels_segments_in_frequency_order() -> None:
    line = [window(x, [(m0, everywhere), (m1, above(15.0))]) for x in range(3)]
    result = label_line(line, LineRules())[1]
    points = mode_points(result)
    assert sorted(points) == [0, 1]
    fs, vs = points[0]
    assert np.all(np.diff(fs) > 0)
    assert np.allclose(vs, m0(fs), rtol=0.02)
