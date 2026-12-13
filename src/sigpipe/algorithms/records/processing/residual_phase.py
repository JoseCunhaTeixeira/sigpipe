"""Each arrival's residual phase at a frequency; call arrival_residual_phase."""

import numpy as np

from sigpipe.objects.records.stream import Stream


def arrival_residual_phase(stream: Stream, *, frequency_hz: float) -> Stream:
    """`stream` with each arrival's residual phase at `frequency_hz`: the trace's phase at the
    arrival, less the phase a wave of `frequency_hz` accumulates by then."""
    if stream.arrivals is None:
        raise ValueError("The record has no arrivals. Pick them first (PickArrivals).")

    phases = stream.instantaneous_phases_rad
    arrivals = []
    for trace, trace_arrivals in enumerate(stream.arrivals):
        measured = []
        for arrival in trace_arrivals:
            sample = np.argmin(np.abs(stream.times_s - arrival.time_s))
            residual_phase_rad = (
                phases[trace, sample] - 2 * np.pi * float(frequency_hz) * arrival.time_s
            )
            measured.append(arrival.replace(residual_phase_rad=float(residual_phase_rad)))
        arrivals.append(tuple(measured))

    return stream.replace(arrivals=tuple(arrivals))
