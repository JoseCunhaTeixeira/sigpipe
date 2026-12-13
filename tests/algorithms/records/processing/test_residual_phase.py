"""Each arrival's residual phase: its trace's phase there, less the phase a wave of the frequency
asked accumulates by then."""

import numpy as np
import pytest

from sigpipe.algorithms.records.processing.residual_phase import arrival_residual_phase
from sigpipe.objects.records.stream import Arrival, Stream
from sigpipe.pipelines.steps.records import ArrivalResidualPhase


def test_a_waves_residual_phase_at_any_arrival_is_its_phase_at_time_zero(stream: Stream) -> None:
    # Each trace a 10 Hz wave of a phase of its own at 0 s: five whole periods, read exactly.
    frequency_hz = 10.0
    phases_rad = np.array([-2.5, -0.5, 1.0, 3.0])
    amplitudes = np.cos(2 * np.pi * frequency_hz * stream.times_s + phases_rad[:, None])
    arrivals = tuple(
        (Arrival(label="P", time_s=0.1 + 0.05 * trace, amplitude=1.0),)
        for trace in range(stream.trace_count)
    )
    picked = stream.replace(amplitudes=amplitudes, arrivals=arrivals)

    out = ArrivalResidualPhase(frequency_hz=frequency_hz)(picked)

    assert out.arrivals is not None
    residuals_rad = np.array([arrival.residual_phase_rad for (arrival,) in out.arrivals])
    # The same angles, whole turns apart.
    np.testing.assert_allclose(np.angle(np.exp(1j * (residuals_rad - phases_rad))), 0.0, atol=1e-3)
    assert [arrival.replace(residual_phase_rad=None) for (arrival,) in out.arrivals] == [
        arrival for (arrival,) in arrivals
    ]


def test_a_record_without_arrivals_says_to_pick_them_first(stream: Stream) -> None:
    with pytest.raises(ValueError, match=r"no arrivals\. Pick them first \(PickArrivals\)"):
        arrival_residual_phase(stream, frequency_hz=10.0)
