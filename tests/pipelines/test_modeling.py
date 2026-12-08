"""The modelling steps (pipelines.steps.forward): a line's acquisitions to their records as Streams, the
modal shots (ModalShots), SPECFEM2D's (FullWaveShots, its runs the stub's: conftest's
specfem_runs) and the passive records (ModalPassiveRecords), each shot stream's arrivals its shot's,
the shots made a few at once."""

import numpy as np
import pytest
from small_line import (
    ACQUISITIONS,
    CONTENT,
    DURATION_S,
    RECEIVERS,
    SAMPLING_FREQUENCY_HZ,
    SHOTS,
    SOIL,
    WAVELET,
)

from sigpipe.algorithms.forward.waveform.fullwave.runs import Run
from sigpipe.algorithms.forward.waveform.fullwave.shots import synthesize_shots
from sigpipe.algorithms.forward.waveform.modal.passive import passive_record
from sigpipe.algorithms.forward.waveform.modal.shots import modal_shot
from sigpipe.objects.forward.modeling import PassiveField, Specfem2D
from sigpipe.pipelines.seeds import Draw, generator
from sigpipe.pipelines.steps.forward import FullWaveShots, ModalPassiveRecords

FIELD = PassiveField(
    source_count=5,
    min_distance_m=100.0,
    max_distance_m=150.0,
    min_frequency_hz=5.0,
    max_frequency_hz=40.0,
)
PASSIVE = ModalPassiveRecords(
    ground=SOIL,
    sampling_frequency_hz=250.0,
    duration_s=2.0,
    field=FIELD,
    quality_factor=30.0,
    seed=5,
    quantity="displacement",
)


def test_modal_shots_are_the_modal_shot_as_streams() -> None:
    streams = SHOTS.run(ACQUISITIONS)

    for stream, given, shot_time_s in zip(streams, ACQUISITIONS, (0.0, 0.004), strict=True):
        traces, _ = modal_shot(
            SOIL, given.source.x_m, RECEIVERS, SAMPLING_FREQUENCY_HZ, DURATION_S, WAVELET, CONTENT,
            shot_time_s, quantity="displacement", reach_m=30.0,
        )  # fmt: skip
        np.testing.assert_array_equal(stream.amplitudes, traces.astype(np.float32))
        np.testing.assert_array_equal(
            stream.times_s, np.arange(traces.shape[1]) / SAMPLING_FREQUENCY_HZ
        )
        assert stream.sampling_frequency_hz == SAMPLING_FREQUENCY_HZ and stream.acquisition == given


def test_a_streams_arrivals_are_its_shots_onsets() -> None:
    stream, truth = SHOTS.shots(ACQUISITIONS)[0]

    assert stream.arrivals is not None and len(stream.arrivals) == RECEIVERS.size
    for trace, said in enumerate(stream.arrivals):
        expected = [
            (name, float(onsets[trace]))
            for name, onsets in truth.arrival_times_s.items()
            if np.isfinite(onsets[trace])
        ]
        assert [(arrival.label, arrival.time_s) for arrival in said] == expected


def test_modal_shots_record_their_quantity() -> None:
    made = SHOTS.replace(quantity="velocity").run(ACQUISITIONS)[0]

    traces, _ = modal_shot(
        SOIL, -4.0, RECEIVERS, SAMPLING_FREQUENCY_HZ, DURATION_S, WAVELET, CONTENT, 0.0,
        quantity="velocity", reach_m=30.0,
    )  # fmt: skip
    np.testing.assert_array_equal(made.amplitudes, traces.astype(np.float32))


def test_modal_shots_take_one_shot_time_an_acquisition() -> None:
    with pytest.raises(ValueError, match="2 shot times for 1 acquisitions"):
        SHOTS.run(ACQUISITIONS[:1])


def test_modal_shots_made_a_few_at_once_are_those_made_one_by_one_their_progress_told() -> None:
    told: list[tuple[int, int]] = []

    together = SHOTS.shots(ACQUISITIONS, workers=2, on_progress=lambda done, total: told.append((done, total)))  # fmt: skip

    for (stream, _), (alone, _) in zip(together, SHOTS.shots(ACQUISITIONS), strict=True):
        np.testing.assert_array_equal(stream.amplitudes, alone.amplitudes)
    assert told == [(0, 2), (1, 2), (2, 2)]


def test_passive_records_are_the_field_as_a_stream() -> None:
    [stream] = PASSIVE.run(ACQUISITIONS[:1])

    expected = passive_record(
        SOIL, RECEIVERS, 250.0, 2.0, FIELD, generator(5, Draw.FIELD, 0), quality_factor=30.0,
        quantity="displacement",
    )  # fmt: skip
    np.testing.assert_array_equal(stream.amplitudes, expected.astype(np.float32))
    assert stream.acquisition == ACQUISITIONS[0] and stream.arrivals is None


def test_passive_records_record_their_quantity() -> None:
    [stream] = PASSIVE.replace(quantity="velocity").run(ACQUISITIONS[:1])

    expected = passive_record(
        SOIL, RECEIVERS, 250.0, 2.0, FIELD, generator(5, Draw.FIELD, 0), quality_factor=30.0,
        quantity="velocity",
    )  # fmt: skip
    np.testing.assert_array_equal(stream.amplitudes, expected.astype(np.float32))


FULL_WAVE = FullWaveShots(
    ground=SOIL,
    sampling_frequency_hz=SAMPLING_FREQUENCY_HZ,
    duration_s=DURATION_S,
    wavelet=WAVELET,
    content=CONTENT,
    settings=Specfem2D(),
    shot_times_s=(0.0, 0.004),
    quantity="displacement",
    reach_m=30.0,
)


def test_specfem2d_shots_are_the_full_wave_algorithm_as_streams(specfem_runs: list[Run]) -> None:
    made = FULL_WAVE.shots(ACQUISITIONS)
    specfem_runs.clear()
    expected = synthesize_shots(
        SOIL, [-4.0, 26.0], RECEIVERS, SAMPLING_FREQUENCY_HZ, DURATION_S, WAVELET, CONTENT,
        [0.0, 0.004], Specfem2D(), quantity="displacement", reach_m=30.0,
    )  # fmt: skip

    for (stream, truth), (traces, said), given in zip(made, expected, ACQUISITIONS, strict=True):
        np.testing.assert_array_equal(stream.amplitudes, traces.astype(np.float32))
        np.testing.assert_array_equal(truth.surface_window_s, said.surface_window_s)
        assert stream.acquisition == given and stream.arrivals is not None
        held = [name for name, onsets in said.arrival_times_s.items() if np.isfinite(onsets[0])]
        assert [arrival.label for arrival in stream.arrivals[0]] == held
    elsewhere = ACQUISITIONS[1].replace(receivers=ACQUISITIONS[0].receivers[1:])
    with pytest.raises(ValueError, match="receivers"):
        FULL_WAVE.shots([ACQUISITIONS[0], elsewhere])


@pytest.mark.usefixtures("specfem_runs")
def test_specfem2d_shots_record_their_quantity() -> None:
    made = FULL_WAVE.replace(quantity="acceleration", shot_times_s=(0.0,)).run(ACQUISITIONS[:1])[0]

    ((traces, _),) = synthesize_shots(
        SOIL, [-4.0], RECEIVERS, SAMPLING_FREQUENCY_HZ, DURATION_S, WAVELET, CONTENT, [0.0],
        Specfem2D(), quantity="acceleration", reach_m=30.0,
    )  # fmt: skip
    np.testing.assert_array_equal(made.amplitudes, traces.astype(np.float32))
