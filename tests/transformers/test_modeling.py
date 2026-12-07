"""The modellers (transformers.modeling): a line's acquisitions to their records as Streams, the
modal shots (ModalShots), each stream's arrivals its shot's, made a few at once."""

import numpy as np
import pytest
from grounds import layered

from sigpipe.algorithms.forward.modal import modal_shot
from sigpipe.objects.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.modeling import ModeExcitation, ShotContent
from sigpipe.objects.wavelet import BandWavelet
from sigpipe.transformers.modeling import ModalShots

SOIL = layered((2.0, 4.0, 10.0), (150.0, 250.0, 600.0), (400.0, 600.0, 1_400.0), (1_700.0, 1_800.0, 2_000.0))  # fmt: skip
RECEIVERS = np.arange(12) * 2.0
SAMPLING_FREQUENCY = 500.0
DURATION = 0.5
WAVELET = BandWavelet(min_frequency=4.0, max_frequency=50.0)
CONTENT = ShotContent(
    mode_excitations=(
        ModeExcitation(mode=0, strength=1.0, min_frequency=1.0, max_frequency=120.0),
    ),
    direct_p_wave=0.3,
    head_waves=0.2,
    reflections=0.1,
    air_wave=0.2,
)
SHOTS = ModalShots(
    ground=SOIL,
    sampling_frequency=SAMPLING_FREQUENCY,
    duration=DURATION,
    wavelet=WAVELET,
    content=CONTENT,
    shot_times=(0.0, 0.004),
    quantity="displacement",
    reach=30.0,
)


def acquisition(source_position: float) -> LinearAcquisition:
    return LinearAcquisition(
        source=Coordinate(x=source_position, y=0.0, z=0.0),
        receivers=tuple(Coordinate(x=float(position), y=0.0, z=0.0) for position in RECEIVERS),
    )


ACQUISITIONS = [acquisition(-4.0), acquisition(26.0)]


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
