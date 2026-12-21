"""The cross-correlation: every trace against the virtual source's, as scipy's correlate gives
them, at the causal and the acausal lags, the parts asked in one shape; a shot off the profile's end
correlated on its receiver nearest it, each trace at its true distance from it."""

import numpy as np
import pytest
from scipy.signal import correlate

from sigpipe.algorithms.records.processing.correlation import (
    correlate_active_shot,
    correlate_cross,
)
from sigpipe.objects.acquisition.acquisition import LinearAcquisition, known_acquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.records.stream import Stream


@pytest.mark.parametrize("virtual_source_index", [0, 2, -1])
def test_each_trace_against_the_source_as_scipy_correlates_them(
    stream: Stream, virtual_source_index: int
) -> None:
    made = correlate_cross(stream, virtual_source_index, part="both")
    assert len(made) == 2
    causal, acausal = made[0], made[-1]

    source = stream.amplitudes[virtual_source_index]
    for i, trace in enumerate(stream.amplitudes):
        full = correlate(trace.astype(np.float64), source.astype(np.float64), mode="full")
        mid = full.size // 2
        np.testing.assert_allclose(causal.amplitudes[i], full[mid:], rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(
            acausal.amplitudes[i], full[: mid + 1][::-1], rtol=1e-5, atol=1e-4
        )
    assert causal.amplitudes.shape == acausal.amplitudes.shape == stream.amplitudes.shape
    np.testing.assert_allclose(
        causal.times_s, np.arange(stream.sample_count) / stream.sampling_frequency_hz
    )


def test_the_parts_asked_come_in_one_shape_causal_first(stream: Stream) -> None:
    made = {part: correlate_cross(stream, 1, part=part) for part in ("causal", "acausal", "both")}

    assert all(isinstance(streams, list) for streams in made.values())
    (causal,), (acausal,) = made["causal"], made["acausal"]
    both = [one.amplitudes for one in made["both"]]
    np.testing.assert_array_equal(both, [causal.amplitudes, acausal.amplitudes])


@pytest.mark.parametrize("virtual_source_index", [4, -5])
def test_a_virtual_source_off_the_traces_is_refused(
    stream: Stream, virtual_source_index: int
) -> None:
    # As Python indexes the 4 traces: 0 to 3 from the first, -1 to -4 from the last.
    said = rf"virtual_source_index must be from -4 to 3 \(the record has 4 traces\)\. Got {virtual_source_index}\."
    with pytest.raises(ValueError, match=said):
        correlate_cross(stream, virtual_source_index)


def test_a_part_other_than_the_three_is_refused_as_given(stream: Stream) -> None:
    with pytest.raises(
        ValueError, match=r"part must be 'causal', 'acausal' or 'both'\. Got 'Both'\."
    ):
        correlate_cross(stream, 0, part="Both")  # pyright: ignore[reportArgumentType]


def _shot_on(
    stream: Stream, source_x_m: float, receivers_xz_m: list[tuple[float, float]]
) -> Stream:
    """`stream`'s traces as recorded from a shot at `source_x_m` by receivers at `receivers_xz_m`
    ((x, z), m)."""
    receivers = tuple(Coordinate(x_m=x_m, y_m=0.0, z_m=z_m) for x_m, z_m in receivers_xz_m)
    source = Coordinate(x_m=source_x_m, y_m=0.0, z_m=0.0)
    return stream.replace(acquisition=LinearAcquisition(source=source, receivers=receivers))


@pytest.mark.parametrize(
    ("receivers_xz_m", "distances_m"),
    [
        ([(1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (5.0, 0.0)], [0.0, 2.0, 3.0, 4.0]),
        (
            [(1.0, 0.0), (2.0, 0.0), (3.0, 1.0), (4.0, 0.0)],
            [0.0, np.sqrt(2.0), 2 * np.sqrt(2.0), 1 + 2 * np.sqrt(2.0)],
        ),
    ],
    ids=["a spacing twice the others", "evenly in x over a bump"],
)
def test_a_shot_past_the_far_end_keeps_each_traces_true_distance(
    stream: Stream, receivers_xz_m: list[tuple[float, float]], distances_m: list[float]
) -> None:
    far = _shot_on(stream, 6.0, receivers_xz_m)

    correlated = correlate_active_shot(far)

    # Correlated on the last receiver, its traces from it outwards, each on its own receiver: its
    # distance along the ground from the virtual source.
    assert correlated is not None
    receivers = known_acquisition(far.acquisition).receivers
    assert known_acquisition(correlated.acquisition).source == receivers[-1]
    assert known_acquisition(correlated.acquisition).receivers == receivers[::-1]
    np.testing.assert_allclose(known_acquisition(correlated.acquisition).offsets_m, distances_m)
    (on_last,) = correlate_cross(far, -1, part="causal")
    np.testing.assert_array_equal(correlated.amplitudes, on_last.amplitudes[::-1])
