"""The modellers (transformers.modeling): a line's acquisitions to their records as Streams, the
modal shots (ModalShots) and the passive records (PassiveRecords), each shot stream's arrivals its
shot's, the shots made a few at once."""

import numpy as np
import pytest
from small_line import (
    ACQUISITIONS,
    CONTENT,
    DURATION,
    RECEIVERS,
    SAMPLING_FREQUENCY,
    SHOTS,
    SOIL,
    WAVELET,
)

from sigpipe.algorithms.forward.modal import modal_shot
from sigpipe.algorithms.forward.passive import passive_record
from sigpipe.objects.modeling import PassiveField
from sigpipe.transformers.modeling import PassiveRecords
from sigpipe.transformers.seeds import Draw, generator

FIELD = PassiveField(
    source_count=5, min_distance=100.0, max_distance=150.0, min_frequency=5.0, max_frequency=40.0
)
PASSIVE = PassiveRecords(
    ground=SOIL,
    sampling_frequency=250.0,
    duration=2.0,
    field=FIELD,
    quality_factor=30.0,
    seed=5,
    quantity="displacement",
)


def test_modal_shots_are_the_modal_shot_as_streams() -> None:
    streams = SHOTS.transform(ACQUISITIONS)

    for stream, given, shot_time in zip(streams, ACQUISITIONS, (0.0, 0.004), strict=True):
        traces, _ = modal_shot(
            SOIL, given.source.x, RECEIVERS, SAMPLING_FREQUENCY, DURATION, WAVELET, CONTENT,
            shot_time, quantity="displacement", reach=30.0,
        )  # fmt: skip
        np.testing.assert_array_equal(stream.amplitudes, traces.astype(np.float32))
        np.testing.assert_array_equal(stream.times, np.arange(traces.shape[1]) / SAMPLING_FREQUENCY)
        assert stream.sampling_frequency == SAMPLING_FREQUENCY and stream.acquisition == given


def test_a_streams_arrivals_are_its_shots_onsets() -> None:
    stream, truth = SHOTS.shots(ACQUISITIONS)[0]

    assert stream.arrivals is not None and len(stream.arrivals) == RECEIVERS.size
    for trace, said in enumerate(stream.arrivals):
        expected = [
            (name, float(onsets[trace]))
            for name, onsets in truth.arrivals.items()
            if np.isfinite(onsets[trace])
        ]
        assert [(arrival.label, arrival.time) for arrival in said] == expected


def test_modal_shots_record_their_quantity() -> None:
    made = SHOTS.replace(quantity="velocity").transform(ACQUISITIONS)[0]

    traces, _ = modal_shot(
        SOIL, -4.0, RECEIVERS, SAMPLING_FREQUENCY, DURATION, WAVELET, CONTENT, 0.0,
        quantity="velocity", reach=30.0,
    )  # fmt: skip
    np.testing.assert_array_equal(made.amplitudes, traces.astype(np.float32))


def test_modal_shots_take_one_shot_time_an_acquisition() -> None:
    with pytest.raises(ValueError, match="2 shot times for 1 acquisitions"):
        SHOTS.transform(ACQUISITIONS[:1])


def test_modal_shots_made_a_few_at_once_are_those_made_one_by_one_their_progress_told() -> None:
    told: list[tuple[int, int]] = []

    together = SHOTS.shots(ACQUISITIONS, workers=2, on_progress=lambda done, total: told.append((done, total)))  # fmt: skip

    for (stream, _), (alone, _) in zip(together, SHOTS.shots(ACQUISITIONS), strict=True):
        np.testing.assert_array_equal(stream.amplitudes, alone.amplitudes)
    assert told == [(0, 2), (1, 2), (2, 2)]


def test_passive_records_are_the_field_as_a_stream() -> None:
    [stream] = PASSIVE.transform(ACQUISITIONS[:1])

    expected = passive_record(
        SOIL, RECEIVERS, 250.0, 2.0, FIELD, generator(5, Draw.FIELD, 0), quality_factor=30.0,
        quantity="displacement",
    )  # fmt: skip
    np.testing.assert_array_equal(stream.amplitudes, expected.astype(np.float32))
    assert stream.acquisition == ACQUISITIONS[0] and stream.arrivals is None


def test_passive_records_record_their_quantity() -> None:
    [stream] = PASSIVE.replace(quantity="velocity").transform(ACQUISITIONS[:1])

    expected = passive_record(
        SOIL, RECEIVERS, 250.0, 2.0, FIELD, generator(5, Draw.FIELD, 0), quality_factor=30.0,
        quantity="velocity",
    )  # fmt: skip
    np.testing.assert_array_equal(stream.amplitudes, expected.astype(np.float32))
