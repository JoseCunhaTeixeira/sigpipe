import numpy as np

from sigpipe.objects.stream import Stream


def arrival_residual_phase(stream: Stream, *, f0: float) -> Stream:
    """`stream` with each arrival's residual phase at frequency `f0`: the trace's phase at the
    arrival, less the phase a wave of `f0` accumulates by then."""
    if stream.arrivals is None:
        raise ValueError("ComputePhase requires arrivals. Run Pick before ComputePhase.")

    phases = stream.instantaneous_phases
    arrivals = []
    for trace, trace_arrivals in enumerate(stream.arrivals):
        measured = []
        for arrival in trace_arrivals:
            k = np.argmin(np.abs(stream.times - arrival.time))
            residual_phase = phases[trace, k] - 2 * np.pi * float(f0) * arrival.time
            measured.append(arrival.replace(residual_phase=float(residual_phase)))
        arrivals.append(tuple(measured))

    return stream.replace(arrivals=tuple(arrivals))
