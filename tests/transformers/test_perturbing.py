"""The perturbations (transformers.perturbing): what a line adds to its records, each record drawn
from its own stream, the bad traces the same in every record, and traffic heard in the records'
quantity."""

import numpy as np
import pytest
from small_line import ACQUISITIONS, SAMPLING_FREQUENCY, SHOTS, SOIL

from sigpipe.algorithms.processing.noises import add_white_noise
from sigpipe.transformers.perturbing import BadTraces, Bursts, Traffic, WhiteNoise
from sigpipe.transformers.seeds import Draw, generator

TRAFFIC = Traffic(
    ground=SOIL,
    strength=1.0,
    levels=(1.0, 1.0),
    heard_records=(1,),
    quality_factor=30.0,
    quantity="displacement",
    seed=9,
)


def test_a_perturbation_draws_each_record_from_its_own_stream() -> None:
    records = SHOTS.transform(ACQUISITIONS)

    noisy = WhiteNoise(snr_db=10.0, levels=(1.0, 2.0), seed=7).transform(records)

    for index, (record, out) in enumerate(zip(records, noisy, strict=True)):
        level = (1.0, 2.0)[index]
        expected = add_white_noise(
            record.amplitudes.astype(np.float64), 10.0, generator(7, Draw.NOISE, index), level=level
        )
        np.testing.assert_array_equal(out.amplitudes, expected.astype(np.float32))
        assert out.acquisition == record.acquisition and out.arrivals == record.arrivals


def test_a_white_noise_needs_both_ends_of_its_band_or_neither() -> None:
    with pytest.raises(ValueError, match="both min_frequency and max_frequency"):
        WhiteNoise(snr_db=10.0, seed=7, min_frequency=5.0)


def test_bad_traces_are_the_same_in_every_record() -> None:
    record = SHOTS.transform(ACQUISITIONS)[0]
    bad = BadTraces(traces=(("clipped", 2), ("ringing", 5), ("reversed", 1), ("dead", 7)), seed=4)

    first, second = bad.transform([record, record])

    np.testing.assert_array_equal(first.amplitudes, second.amplitudes)
    assert not first.amplitudes[7].any()
    assert np.array_equal(first.amplitudes[1], -record.amplitudes[1])
    drawn = bad.drawn(SAMPLING_FREQUENCY)
    # Drawn in the order given, applied in BAD_KINDS' order.
    assert [(one.kind, one.receiver_index) for one in drawn] == [
        ("ringing", 5),
        ("reversed", 1),
        ("clipped", 2),
        ("dead", 7),
    ]
    assert 0.1 <= next(one.fraction for one in drawn if one.kind == "clipped") <= 0.5


def test_two_perturbations_draw_independently() -> None:
    records = SHOTS.transform(ACQUISITIONS)[:1]
    noise = WhiteNoise(snr_db=10.0, levels=(1.0,), seed=7)

    def white_after(burst_count: int) -> np.ndarray:
        burst = Bursts(burst_count=burst_count, levels=(1.0,), seed=7).transform(records)
        return noise.transform(burst)[0].amplitudes.astype(np.float64) - burst[0].amplitudes

    # More bursts leave the white noise as it was (to the records' float32).
    np.testing.assert_allclose(white_after(1), white_after(3), atol=1e-5)
    # Spikes are bursts of their own stream: the same count lands elsewhere.
    bursts = Bursts(burst_count=2, levels=(1.0,), seed=7).transform(records)[0].amplitudes
    spikes = Bursts(burst_count=2, levels=(1.0,), seed=7, key=(Draw.SPIKES,))
    assert not np.array_equal(bursts, spikes.transform(records)[0].amplitudes)


def test_traffic_passes_in_the_records_heard_only() -> None:
    records = SHOTS.transform(ACQUISITIONS)

    quiet, heard = TRAFFIC.transform(records)

    np.testing.assert_array_equal(quiet.amplitudes, records[0].amplitudes)
    assert not np.array_equal(heard.amplitudes, records[1].amplitudes)
    np.testing.assert_array_equal(TRAFFIC.transform(records)[1].amplitudes, heard.amplitudes)


def test_traffic_is_heard_in_the_records_quantity() -> None:
    # The vehicle's waves in velocity: the shape of the displacement's derivative (fourth-order
    # differences), within 5 % of its RMS.
    records = SHOTS.transform(ACQUISITIONS)
    added = [
        heard.amplitudes[:, 2:-2].astype(np.float64) - records[1].amplitudes[:, 2:-2]
        for heard in (
            TRAFFIC.transform(records)[1],
            TRAFFIC.replace(quantity="velocity").transform(records)[1],
        )
    ]
    displacement = (
        TRAFFIC.transform(records)[1].amplitudes.astype(np.float64) - records[1].amplitudes
    )
    derived = 8 * (displacement[:, 3:-1] - displacement[:, 1:-3]) - (
        displacement[:, 4:] - displacement[:, :-4]
    )

    def shape(traces: np.ndarray) -> np.ndarray:
        return traces / np.sqrt(np.mean(traces**2))

    assert np.sqrt(np.mean((shape(added[1]) - shape(derived)) ** 2)) <= 0.05
    assert np.sqrt(np.mean((shape(added[1]) - shape(added[0])) ** 2)) > 0.3
