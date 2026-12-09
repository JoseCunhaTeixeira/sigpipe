"""Stacks of records: their amplitudes combined into one record, of the sampling, times, traces
and offsets they share, on the first one's acquisition; records of several geometries grouped,
a stack each (geometry_groups)."""

from collections.abc import Sequence

import numpy as np
from scipy.spatial import KDTree

from sigpipe.objects.acquisition.acquisition import Acquisition
from sigpipe.objects.records.stream import Stream

OFFSET_MARGIN_IN_SPACINGS = 0.01
"""How much two records' traces may differ in their distances from their sources and the records
be of one geometry, in their receivers' median spacing. At the shortest wavelength a window
images without aliasing (two spacings), 1 % of a spacing moves a trace's phase by under 2° (a
hundredth of half a wavelength: 1.8°), so float noise and positions surveyed to the millimetre
count as even."""


def offset_margin_m(acquisition: Acquisition) -> float:
    """How far a record's traces may be from those of `acquisition` and be in one geometry (m):
    OFFSET_MARGIN_IN_SPACINGS of its receivers' median spacing, each one's distance to its
    nearest (0 for one receiver)."""
    points = np.array([receiver.to_tuple() for receiver in acquisition.receivers])
    if len(points) < 2:
        return 0.0
    distances_m, _ = KDTree(points).query(points, k=2)
    return OFFSET_MARGIN_IN_SPACINGS * float(np.median(distances_m[:, 1]))


def _unlike(stream: Stream, reference: Stream) -> str | None:
    """How the traces of `stream` are not where those of `reference` (streams[0] of a stack) are:
    as many, each as far from its source within offset_margin_m (without positions, on the same
    acquisition), as stack_reference says it after `stream`'s name; None when they are."""
    if stream.trace_count != reference.trace_count:
        return (
            f"traces ({stream.trace_count}) are not as many as streams[0]'s "
            f"({reference.trace_count})"
        )
    acquisition, first = stream.acquisition, reference.acquisition
    if "any" in (acquisition.kind, first.kind):
        unknown = "offsets are not known: its receivers not streams[0]'s"
        return None if acquisition == first else unknown
    difference_m = float(np.max(np.abs(acquisition.offsets_m - first.offsets_m), initial=0.0))
    if difference_m <= offset_margin_m(first):
        return None
    return (
        f"offsets, from its source at x = {acquisition.source.x_m:g} m, are up to "
        f"{difference_m:.3g} m off streams[0]'s, from its source at x = {first.source.x_m:g} m"
    )


def stack_reference(streams: Sequence[Stream]) -> Stream:
    """The first of `streams`, the one their stack is made on, each checked to stack with it,
    so that no stack mixes geometries: ValueError for none, or for a record of another sampling
    frequency, other times, or traces elsewhere (_unlike: another count of them, or offsets
    further than offset_margin_m from its own)."""
    if not streams:
        raise ValueError("a stack needs one record at least")
    reference = streams[0]
    for index, stream in enumerate(streams[1:], start=1):
        name = f"streams[{index}]'s"
        if stream.sampling_frequency_hz != reference.sampling_frequency_hz:
            raise ValueError(
                f"{name} sampling frequency ({stream.sampling_frequency_hz:g} Hz) is not "
                f"streams[0]'s ({reference.sampling_frequency_hz:g} Hz)"
            )
        if stream.sample_count != reference.sample_count or not np.allclose(
            stream.times_s, reference.times_s
        ):
            raise ValueError(
                f"{name} times ({stream.sample_count} samples from {stream.times_s[0]:g} s) are "
                f"not streams[0]'s ({reference.sample_count} from {reference.times_s[0]:g} s)"
            )
        if (unlike := _unlike(stream, reference)) is not None:
            raise ValueError(f"{name} {unlike}")
    return reference


def geometry_groups(streams: Sequence[Stream]) -> list[list[Stream]]:
    """`streams` by geometry: each with the first group whose first record's traces are where
    its own are (_unlike), in the order the groups first appear; a window whose traces are as
    far from its last receiver as from its first, one (its near and far shots' correlations).
    Their sampling and times are their stacks' to check."""
    groups: list[list[Stream]] = []
    for stream in streams:
        group = next((one for one in groups if _unlike(stream, one[0]) is None), None)
        if group is None:
            groups.append([stream])
        else:
            group.append(stream)
    return groups


def stacked_stream(streams: Sequence[Stream], amplitudes: np.ndarray) -> Stream:
    """The stack of `streams` (stack_reference) whose amplitudes are `amplitudes`: on the first
    one's times and acquisition, its trigger the one they share (None where they do not), no
    arrivals (each record's own)."""
    reference = streams[0]
    triggers_s = {stream.trigger_time_s for stream in streams}
    return Stream(
        amplitudes=amplitudes,
        times_s=reference.times_s,
        sampling_frequency_hz=reference.sampling_frequency_hz,
        acquisition=reference.acquisition,
        trigger_time_s=triggers_s.pop() if len(triggers_s) == 1 else None,
    )
