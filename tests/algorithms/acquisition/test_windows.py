import logging

import pytest

from sigpipe.algorithms.acquisition.windowing import apply_exclusions, build_windows, window_shots
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.acquisition.profile import Profile, ProfileKind, Record
from sigpipe.objects.acquisition.window import Exclusions, Window, Windowing
from sigpipe.objects.coordinate import Coordinate

RECEIVERS = tuple(Coordinate(x_m=float(x), y_m=0.0, z_m=0.0) for x in range(10))


def _profile(sources: list[float | None]) -> Profile:
    """A profile of 10 receivers 1 m apart, a record per source (None: passive)."""
    records = tuple(
        Record(
            name=f"{i}.dat",
            trace_count=len(RECEIVERS),
            sampling_frequency_hz=1_000.0,
            duration_s=1.0,
            source=None if x is None else Coordinate(x_m=x, y_m=0.0, z_m=0.0),
            trigger_time_s=None,
        )
        for i, x in enumerate(sources)
    )
    kind = ProfileKind.PASSIVE if sources == [None] * len(sources) else ProfileKind.ACTIVE
    return Profile(
        name="profile",
        kind=kind,
        records=records,
        receivers=RECEIVERS,
        trace_indices=tuple(range(len(RECEIVERS))),
    )


def test_windows_slide_along_the_profile_with_the_shots_outside_them() -> None:
    # Shots before the profile, past it, and one inside it.
    profile = _profile([-1.0, 11.0, 4.5])

    windows = build_windows(profile, Windowing(receiver_count=5, receiver_step=1))

    assert [window.xmid_m for window in windows] == [2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    for window in windows:
        receivers = [RECEIVERS[i] for i in window.receiver_indices]
        low_m, high_m = receivers[0].x_m, receivers[-1].x_m
        inside = [name for name in window.records if name == "2.dat"]
        assert inside == ([] if low_m < 4.5 < high_m else ["2.dat"])
        assert all(one.receivers == tuple(receivers) for one in window.acquisitions)


def test_built_windows_name_their_records() -> None:
    windows = build_windows(_profile([-1.0, 11.0]), Windowing(receiver_count=5, receiver_step=5))

    assert [window.records for window in windows] == [("0.dat", "1.dat")] * 2


def test_the_distance_from_the_shot_bounds_the_windows_it_serves() -> None:
    profile = _profile([-1.0])

    windows = build_windows(
        profile,
        Windowing(receiver_count=3, receiver_step=1, min_distance_m=2.0, max_distance_m=5.0),
    )

    # The window middle 2 to 5 m from the shot, both bounds excluded: xmids 2 and 3 m.
    assert [window.xmid_m for window in windows] == [2.0, 3.0]
    # A bound left out is none: the nearest from 0, the farthest at any distance.
    nearest = build_windows(
        profile, Windowing(receiver_count=3, receiver_step=1, max_distance_m=5.0)
    )
    farthest = build_windows(
        profile, Windowing(receiver_count=3, receiver_step=1, min_distance_m=2.0)
    )
    every = build_windows(profile, Windowing(receiver_count=3, receiver_step=1))
    assert [window.xmid_m for window in nearest] == [1.0, 2.0, 3.0]
    assert [window.xmid_m for window in farthest][:2] == [2.0, 3.0]
    assert every[0].xmid_m == 1.0 and len(every) == len(farthest) + 1


def test_a_window_no_shot_serves_is_left_out_and_said(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="sigpipe.algorithms.acquisition.windowing"):
        windows = build_windows(
            _profile([-1.0]),
            Windowing(receiver_count=3, receiver_step=1, min_distance_m=2.0, max_distance_m=5.0),
        )

    # Eight windows on the profile, two the shot serves: the six others said, by their place.
    assert [window.xmid_m for window in windows] == [2.0, 3.0]
    assert caplog.messages == [
        f"No valid shots for xmid={xmid_m:.2f}" for xmid_m in (1.0, 4.0, 5.0, 6.0, 7.0, 8.0)
    ]


def test_a_shot_at_an_end_receiver_or_a_bounds_distance_to_rounding_is_judged_as_one_there() -> (
    None
):
    # Positions summed from spacings are a rounding off theirs: a shot at the window's end
    # receiver, to rounding, is outside the window (kept); one at a bound's distance from its
    # middle, to rounding, is left out, as one exactly there.
    receivers, rounding_m = RECEIVERS[3:8], 1e-12  # the window from 3 to 7 m, its middle at 5 m
    for x_m in (3.0 - rounding_m, 3.0 + rounding_m, 7.0 - rounding_m, 7.0 + rounding_m):
        assert window_shots(_profile([x_m]), receivers, 5.0, None, None)[0] == ["0.dat"], x_m
    for x_m in (-1.0 - rounding_m, -1.0 + rounding_m):  # 6 m from the middle
        assert window_shots(_profile([x_m]), receivers, 5.0, 6.0, None)[0] == [], x_m
        assert window_shots(_profile([x_m]), receivers, 5.0, None, 6.0)[0] == [], x_m
        assert window_shots(_profile([x_m]), receivers, 5.0, 5.0, 7.0)[0] == ["0.dat"], x_m


def test_a_passive_profile_s_records_serve_every_window_from_its_first_receiver() -> None:
    windows = build_windows(_profile([None, None]), Windowing(receiver_count=4, receiver_step=3))

    assert [window.xmid_m for window in windows] == [1.5, 4.5, 7.5]
    for window in windows:
        assert len(window.records) == 2
        first = RECEIVERS[window.receiver_indices[0]]
        assert all(one.source == first for one in window.acquisitions)


def test_a_window_longer_than_the_profile_is_refused() -> None:
    with pytest.raises(ValueError, match="cannot exceed the 10 receivers"):
        build_windows(_profile([-1.0]), Windowing(receiver_count=11))


def test_each_record_leaves_out_its_own_traces_on_active_windows() -> None:
    receivers = tuple(Coordinate(x_m=float(x), y_m=0.0, z_m=0.0) for x in range(6))

    def acquisition(source: float) -> LinearAcquisition:
        return LinearAcquisition(
            source=Coordinate(x_m=source, y_m=0.0, z_m=0.0), receivers=receivers
        )

    window = Window(
        xmid_m=2.5,
        records=("a.dat", "b.dat", "c.dat"),
        receiver_indices=tuple(range(6)),
        acquisitions=(acquisition(-1.0), acquisition(-2.0), acquisition(7.0)),
    )
    # Trace 1 is a.dat's own; trace 4 two of the three records excluded: a receiver's defect.
    exclusions = Exclusions(traces={"a.dat": (1, 4), "b.dat": (4,)})

    # One geometry (passive): a trace any record excluded leaves every record.
    union = apply_exclusions(window, exclusions)
    assert union is not None and union.receiver_indices == (0, 2, 3, 5)
    assert union.receiver_indices_by_record is None
    # Each its own (active): the window keeps its receivers, each record gives its own.
    own = apply_exclusions(window, exclusions, "per_record")
    assert own is not None and own.receiver_indices == tuple(range(6))
    assert own.receiver_indices_by_record == ((0, 2, 3, 5), (0, 1, 2, 3, 5), (0, 1, 2, 3, 5))
    assert [len(one.receivers) for one in own.acquisitions] == [4, 5, 5]
    # One set of receivers (passive-active, correlation gathers stacked): trace 4 leaves every
    # record, and a.dat, which excluded trace 1 too, leaves the window.
    shared = apply_exclusions(window, exclusions, "shared")
    assert shared is not None and shared.receiver_indices == (0, 1, 2, 3, 5)
    assert shared.records == ("b.dat", "c.dat")
    assert shared.receiver_indices_by_record is None
    assert [len(one.receivers) for one in shared.acquisitions] == [5, 5]
    # Two records: every exclusion is half of them, so it is the union again.
    two = window.replace(records=window.records[:2], acquisitions=window.acquisitions[:2])
    both = apply_exclusions(two, Exclusions(traces={"a.dat": (1,)}), "per_record")
    assert both is not None and both.receiver_indices_by_record == ((0, 2, 3, 4, 5),) * 2


@pytest.mark.parametrize("geometry", ["per_record", "shared", "union"])
def test_exclusions_applied_again_change_nothing(geometry: str) -> None:
    # A run's saved windows (window.json) hold its exclusions already: an active one's records
    # each give their own receivers.
    receivers = tuple(Coordinate(x_m=float(x), y_m=0.0, z_m=0.0) for x in range(6))
    window = Window(
        xmid_m=2.5,
        records=("a.dat", "b.dat", "c.dat"),
        receiver_indices=tuple(range(6)),
        acquisitions=tuple(
            LinearAcquisition(source=Coordinate(x_m=x, y_m=0.0, z_m=0.0), receivers=receivers)
            for x in (-1.0, -2.0, 7.0)
        ),
    )
    exclusions = Exclusions(traces={"a.dat": (1, 4), "b.dat": (4,)})
    once = apply_exclusions(window, exclusions, geometry)  # pyright: ignore[reportArgumentType]
    assert once is not None

    assert apply_exclusions(once, exclusions, geometry) == once  # pyright: ignore[reportArgumentType]
    # And with none (process_windows' default).
    assert apply_exclusions(once, Exclusions(), geometry) == once  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("geometry", ["per_record", "shared", "union"])
def test_a_windows_own_shot_range_outlives_its_exclusions(geometry: str) -> None:
    receivers = tuple(Coordinate(x_m=float(x), y_m=0.0, z_m=0.0) for x in range(6))
    window = Window(
        xmid_m=2.5,
        records=("a.dat", "b.dat", "c.dat"),
        receiver_indices=tuple(range(6)),
        acquisitions=tuple(
            LinearAcquisition(source=Coordinate(x_m=x, y_m=0.0, z_m=0.0), receivers=receivers)
            for x in (-4.0, -5.0, 9.0)
        ),
        min_distance_m=4.0,
        max_distance_m=12.0,
    )

    kept = apply_exclusions(window, Exclusions(traces={"a.dat": (1,)}), geometry)  # pyright: ignore[reportArgumentType]

    assert kept is not None and (kept.min_distance_m, kept.max_distance_m) == (4.0, 12.0)
