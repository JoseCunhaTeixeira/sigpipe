"""MASW windows built along a profile: sliding sub-arrays of receivers, each with the records that
illuminate it, and the records and traces a run leaves out (their objects:
sigpipe.objects.acquisition.window)."""

import logging
from typing import Literal

from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.acquisition.window import Exclusions, Window, Windowing
from sigpipe.objects.coordinate import POSITION_MARGIN_M, Coordinate

logger = logging.getLogger(__name__)


def build_windows(profile: Profile, windowing: Windowing) -> list[Window]:
    profile_receiver_count = len(profile.receivers)
    if windowing.receiver_count > profile_receiver_count:
        raise ValueError(
            f"receiver_count cannot exceed the {profile_receiver_count} receivers of profile "
            f"'{profile.name}'. Got {windowing.receiver_count}."
        )

    windows: list[Window] = []

    for start in range(
        0, profile_receiver_count - windowing.receiver_count + 1, windowing.receiver_step
    ):
        stop = start + windowing.receiver_count
        receivers = profile.receivers[start:stop]

        # sigpipe finds the window middle by arc length along (x, z). The source plays no part
        # in it, so the first receiver fills that slot.
        xmid_m = LinearAcquisition(source=receivers[0], receivers=receivers).xmid_m

        records, acquisitions = window_shots(
            profile, receivers, xmid_m, windowing.min_distance_m, windowing.max_distance_m
        )

        if not records:
            logger.warning("No valid shots for xmid=%.2f", xmid_m)
            continue

        windows.append(
            Window(
                xmid_m=xmid_m,
                records=tuple(records),
                receiver_indices=tuple(range(start, stop)),
                acquisitions=tuple(acquisitions),
            )
        )

    logger.info("Built %d valid windows", len(windows))

    return windows


def window_shots(
    profile: Profile,
    receivers: tuple[Coordinate, ...],
    xmid_m: float,
    min_distance_m: float | None,
    max_distance_m: float | None,
) -> tuple[list[str], list[LinearAcquisition]]:
    """The records a window over `receivers` (its middle at `xmid_m`) stacks, by name, with their
    acquisitions: every record of a passive profile; a shot outside the window (one at an end
    receiver is) whose distance from its middle lies between `min_distance_m` and
    `max_distance_m` (m; each bound None: none; a distance at a bound is not), each place and
    distance within POSITION_MARGIN_M of another being it."""
    min_x_m, max_x_m = receivers[0].x_m, receivers[-1].x_m
    records: list[str] = []
    acquisitions: list[LinearAcquisition] = []

    for record in profile.records:
        source: Coordinate
        if record.source is None:
            # Passive: every record serves every window. LinearAcquisition needs a known
            # source, so the first receiver stands in for it; cross-correlation redefines
            # the source later anyway.
            source = receivers[0]
        else:
            source = record.source

            # The source must be outside the window...
            if min_x_m + POSITION_MARGIN_M < source.x_m < max_x_m - POSITION_MARGIN_M:
                continue

            # ...and at a usable distance from its middle, each bound when given.
            distance_m = abs(source.x_m - xmid_m)
            if min_distance_m is not None and distance_m <= min_distance_m + POSITION_MARGIN_M:
                continue
            if max_distance_m is not None and distance_m >= max_distance_m - POSITION_MARGIN_M:
                continue

        records.append(record.name)
        acquisitions.append(LinearAcquisition(source=source, receivers=receivers))
    return records, acquisitions


# How a window's records share its receivers once a run's exclusions are applied: each its own
# (active, shots imaged one by one), one set with the records bringing other exclusions left out
# (passive-active, correlation gathers stacked sample by sample), or the union (passive).
type Geometry = Literal["per_record", "shared", "union"]


def apply_exclusions(
    window: Window, exclusions: Exclusions, geometry: Geometry = "union"
) -> Window | None:
    """`window` without the records and traces excluded; None when fewer than 3 receivers or
    no record are left. The xmid stays: an exclusion never moves a window. "per_record" (active
    windows, whose shots are imaged one by one): each record leaves out only its own excluded
    traces, and a record left with fewer than 3 receivers leaves the window. "shared"
    (passive-active windows, whose correlation gathers are stacked): the receivers at least half
    the records excluded leave every record, and a record that excluded any other receiver of
    the window leaves it. "union" (passive windows, whose records are correlated trace by
    trace): a trace any record excluded leaves every record. With many shots a window, the union
    can leave no receiver."""
    if geometry == "per_record":
        return _per_record(window, exclusions)
    if geometry == "shared":
        return _shared(window, exclusions)
    kept = [index for index, name in enumerate(window.records) if name not in exclusions.records]
    records = [window.records[index] for index in kept]
    dropped = {trace for name in records for trace in exclusions.traces.get(name, ())}
    kept_slots = [
        slot for slot, receiver in enumerate(window.receiver_indices) if receiver not in dropped
    ]
    if not records or len(kept_slots) < 3:
        return None
    acquisitions = tuple(
        LinearAcquisition(
            source=window.acquisitions[index].source,
            receivers=tuple(window.acquisitions[index].receivers[slot] for slot in kept_slots),
        )
        for index in kept
    )
    return Window(
        xmid_m=window.xmid_m,
        records=tuple(records),
        receiver_indices=tuple(window.receiver_indices[slot] for slot in kept_slots),
        acquisitions=acquisitions,
        min_distance_m=window.min_distance_m,
        max_distance_m=window.max_distance_m,
    )


def _shared(window: Window, exclusions: Exclusions) -> Window | None:
    """`window` with one set of receivers for every record it keeps: the receivers at least half
    its records excluded leave, and so does every record that excluded another of its
    receivers."""
    records = [
        (name, acquisition)
        for name, acquisition in zip(window.records, window.acquisitions, strict=True)
        if name not in exclusions.records
    ]
    inside = set(window.receiver_indices)
    counts: dict[int, int] = {}
    for name, _ in records:
        for trace in set(exclusions.traces.get(name, ())) & inside:
            counts[trace] = counts.get(trace, 0) + 1
    shared = {trace for trace, count in counts.items() if 2 * count >= len(records)}
    kept = [
        (name, acquisition)
        for name, acquisition in records
        if set(exclusions.traces.get(name, ())) & inside <= shared
    ]
    kept_slots = [
        slot for slot, receiver in enumerate(window.receiver_indices) if receiver not in shared
    ]
    if not kept or len(kept_slots) < 3:
        return None
    return Window(
        xmid_m=window.xmid_m,
        records=tuple(name for name, _ in kept),
        receiver_indices=tuple(window.receiver_indices[slot] for slot in kept_slots),
        acquisitions=tuple(
            LinearAcquisition(
                source=acquisition.source,
                receivers=tuple(acquisition.receivers[slot] for slot in kept_slots),
            )
            for _, acquisition in kept
        ),
        min_distance_m=window.min_distance_m,
        max_distance_m=window.max_distance_m,
    )


def _per_record(window: Window, exclusions: Exclusions) -> Window | None:
    """`window` with each record giving the receivers it did not exclude, and none giving a
    receiver at least half the window's records excluded: a receiver's defect (a dead geophone,
    bad coupling) shows in most of its shots, while one record's (a clipped trace, a near-field
    amplitude) is its own. With two records this is the union. A window whose exclusions are
    applied already (a run's saved window) comes back the same."""
    records = [
        (name, acquisition, window.record_receiver_indices(index))
        for index, (name, acquisition) in enumerate(
            zip(window.records, window.acquisitions, strict=True)
        )
        if name not in exclusions.records
    ]
    counts: dict[int, int] = {}
    for name, _, _ in records:
        for trace in set(exclusions.traces.get(name, ())):
            counts[trace] = counts.get(trace, 0) + 1
    shared = {trace for trace, count in counts.items() if 2 * count >= len(records)}
    names: list[str] = []
    acquisitions: list[LinearAcquisition] = []
    own: list[tuple[int, ...]] = []
    for name, acquisition, receiver_indices in records:
        dropped = set(exclusions.traces.get(name, ())) | shared
        kept_slots = [
            slot for slot, receiver in enumerate(receiver_indices) if receiver not in dropped
        ]
        if len(kept_slots) < 3:
            continue
        names.append(name)
        own.append(tuple(receiver_indices[slot] for slot in kept_slots))
        acquisitions.append(
            LinearAcquisition(
                source=acquisition.source,
                receivers=tuple(acquisition.receivers[slot] for slot in kept_slots),
            )
        )
    if not names:
        return None
    untouched = all(len(indices) == len(window.receiver_indices) for indices in own)
    return Window(
        xmid_m=window.xmid_m,
        records=tuple(names),
        receiver_indices=window.receiver_indices,
        acquisitions=tuple(acquisitions),
        receiver_indices_by_record=None if untouched else tuple(own),
        min_distance_m=window.min_distance_m,
        max_distance_m=window.max_distance_m,
    )
