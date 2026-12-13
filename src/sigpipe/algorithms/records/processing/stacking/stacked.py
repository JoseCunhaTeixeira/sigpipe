"""Stacks of records: their amplitudes combined into one record, of the sampling, times, traces
and offsets they share, on the first one's acquisition; records of several geometries grouped,
a stack each (geometry_groups)."""

from collections.abc import Sequence

import numpy as np
from scipy.spatial import KDTree

from sigpipe.objects.acquisition.acquisition import Acquisition
from sigpipe.objects.records.stream import Stream, time_margin_s

OFFSET_MARGIN_IN_SPACINGS = 0.01
"""How much two records' traces may differ in their distances from their sources and the records
be of one geometry, in their receivers' median spacing (and a receiver's spacing from the others',
the receivers evenly spaced: the f-k selection's). At the shortest wavelength a window images
without aliasing (two spacings), 1 % of a spacing moves a trace's phase by under 2° (a hundredth
of half a wavelength: 1.8°), so float noise and positions surveyed to the millimetre count as
even."""
SAMPLING_MARGIN_FRACTION = 1e-9
"""How much two records' sampling frequencies may differ, as a fraction of the first's, and be
the same: a million samples on, their samples then lie a thousandth of a sample apart, so a
sampling read back from a sample interval, equal to float noise, is one."""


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
    acquisition or none known), as stack_reference says it after `stream`'s name; None when they are."""
    if stream.trace_count != reference.trace_count:
        return (
            f"traces ({stream.trace_count}) are not as many as streams[0]'s "
            f"({reference.trace_count})"
        )
    acquisition, first = stream.acquisition, reference.acquisition
    if acquisition is None or first is None or "any" in (acquisition.kind, first.kind):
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
        raise ValueError("A stack needs at least one record.")
    reference = streams[0]
    for index, stream in enumerate(streams[1:], start=1):
        name = f"streams[{index}]'s"
        sampling_margin_hz = SAMPLING_MARGIN_FRACTION * reference.sampling_frequency_hz
        if abs(stream.sampling_frequency_hz - reference.sampling_frequency_hz) > sampling_margin_hz:
            raise ValueError(
                f"streams[{index}] has a sampling frequency of "
                f"{stream.sampling_frequency_hz:.12g} Hz, but streams[0]'s is "
                f"{reference.sampling_frequency_hz:.12g} Hz."
            )
        if stream.sample_count != reference.sample_count or not _same_times(
            stream.times_s, reference.times_s, time_margin_s(reference.sampling_frequency_hz)
        ):
            raise ValueError(
                f"streams[{index}] has {stream.sample_count} samples from "
                f"{stream.times_s[0]:.12g} s, but streams[0] has {reference.sample_count} from "
                f"{reference.times_s[0]:.12g} s."
            )
        if (unlike := _unlike(stream, reference)) is not None:
            raise ValueError(f"{name} {unlike}")
    return reference


def _same_times(times_s: np.ndarray, reference_times_s: np.ndarray, margin_s: float) -> bool:
    """Whether each of `times_s` is within `margin_s` of its own in `reference_times_s`."""
    return bool(np.all(np.abs(times_s - reference_times_s) <= margin_s))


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
    one's times and acquisition, its trigger and its motion those they share (the first's, each
    trigger within time_margin_s of it; None where they do not), no arrivals (each record's
    own)."""
    reference = streams[0]
    first_s, margin_s = reference.trigger_time_s, time_margin_s(reference.sampling_frequency_hz)
    shared = first_s is not None and all(
        stream.trigger_time_s is not None and abs(stream.trigger_time_s - first_s) <= margin_s
        for stream in streams
    )
    return Stream(
        amplitudes=amplitudes,
        times_s=reference.times_s,
        sampling_frequency_hz=reference.sampling_frequency_hz,
        acquisition=reference.acquisition,
        quantity=reference.quantity
        if all(stream.quantity == reference.quantity for stream in streams)
        else None,
        trigger_time_s=first_s if shared else None,
    )
