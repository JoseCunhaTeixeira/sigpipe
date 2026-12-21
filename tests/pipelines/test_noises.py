"""The noises (pipelines.steps.forward, each its function's settings: algorithms.forward.waveform
.noises): what a profile adds to its records, each record drawn from its own stream, the bad traces
the same in every record; the records SPECFEM2D's shots (the stub's: conftest's specfem_runs)
over a small profile."""

import numpy as np
import pytest
from pydantic import ValidationError
from small_profile import ACQUISITIONS, SAMPLING_FREQUENCY_HZ, SHOTS

from sigpipe.algorithms.forward.waveform.noises import add_white_noise, drawn_bad_traces
from sigpipe.algorithms.forward.waveform.seeds import Draw, generator
from sigpipe.objects.forward.noises import Defect
from sigpipe.pipelines.steps.forward import BadTraces, Bursts, WhiteNoise

pytestmark = pytest.mark.usefixtures("specfem_runs")


def test_a_perturbation_draws_each_record_from_its_own_stream() -> None:
    records = SHOTS.run(ACQUISITIONS)

    noisy = WhiteNoise(snr_db=10.0, levels=(1.0, 2.0), seed=7).run(records)

    for index, (record, out) in enumerate(zip(records, noisy, strict=True)):
        level = (1.0, 2.0)[index]
        expected = add_white_noise(
            record.amplitudes.astype(np.float64), 10.0, generator(7, Draw.NOISE, index), level=level
        )
        np.testing.assert_array_equal(out.amplitudes, expected.astype(np.float32))
        assert out.acquisition == record.acquisition and out.arrivals == record.arrivals


def test_a_white_noise_needs_both_ends_of_its_band_or_neither() -> None:
    with pytest.raises(ValueError, match="both min_frequency_hz and max_frequency_hz"):
        WhiteNoise(snr_db=10.0, seed=7, min_frequency_hz=5.0)


def test_bad_traces_are_the_same_in_every_record() -> None:
    record = SHOTS.run(ACQUISITIONS)[0]
    bad = BadTraces(traces=(("clipped", 2), ("ringing", 5), ("reversed", 1), ("dead", 7)), seed=4)

    first, second = bad.run([record, record])

    np.testing.assert_array_equal(first.amplitudes, second.amplitudes)
    assert not first.amplitudes[7].any()
    assert np.array_equal(first.amplitudes[1], -record.amplitudes[1])
    drawn = drawn_bad_traces(bad.traces, bad.seed, SAMPLING_FREQUENCY_HZ)
    # Drawn in the order given, applied in BAD_KINDS' order.
    assert [(one.kind, one.receiver_index) for one in drawn] == [
        ("ringing", 5),
        ("reversed", 1),
        ("clipped", 2),
        ("dead", 7),
    ]
    clipped_fraction = next(one.fraction for one in drawn if one.kind == "clipped")
    assert clipped_fraction is not None and 0.1 <= clipped_fraction <= 0.5
    # What a kind does not draw is not known (None), never 0: a dead trace has no frequency.
    dead = next(one for one in drawn if one.kind == "dead")
    assert (dead.fraction, dead.frequency_hz, dead.strength) == (None, None, None)
    with pytest.raises(ValidationError, match="frequency_hz and strength"):
        Defect(kind="ringing", receiver_index=5)


def test_two_perturbations_draw_independently() -> None:
    records = SHOTS.run(ACQUISITIONS)[:1]
    noise = WhiteNoise(snr_db=10.0, levels=(1.0,), seed=7)

    def white_after(burst_count: int) -> np.ndarray:
        burst = Bursts(burst_count=burst_count, levels=(1.0,), seed=7).run(records)
        return noise.run(burst)[0].amplitudes.astype(np.float64) - burst[0].amplitudes

    # More bursts leave the white noise as it was (to the records' float32).
    np.testing.assert_allclose(white_after(1), white_after(3), atol=1e-5)
    # Spikes are bursts of their own stream: the same count lands elsewhere.
    bursts = Bursts(burst_count=2, levels=(1.0,), seed=7).run(records)[0].amplitudes
    spikes = Bursts(burst_count=2, levels=(1.0,), seed=7, key=(Draw.SPIKES,))
    assert not np.array_equal(bursts, spikes.run(records)[0].amplitudes)
