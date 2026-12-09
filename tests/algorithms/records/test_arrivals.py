"""Picking arrivals (pick_arrivals): each trace's envelope maximum within its time window, the
window's bounds on a sample to float noise holding it."""

import numpy as np
import pytest

from sigpipe.algorithms.records.arrivals import pick_arrivals
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.records.stream import Stream


@pytest.mark.parametrize("bound", ["min", "max"])
def test_a_window_bound_a_hair_off_a_sample_holds_it(bound: str) -> None:
    # A spike at 0.3 s, the window ending (or starting) there, computed a hair off it.
    amplitudes = np.zeros((1, 601))
    amplitudes[0, 300] = 1.0
    times_s = np.arange(601) / 1_000
    stream = Stream(
        amplitudes=amplitudes,
        times_s=times_s,
        sampling_frequency_hz=1_000.0,
        acquisition=LinearAcquisition(
            source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
            receivers=(Coordinate(x_m=10.0, y_m=0.0, z_m=0.0),),
        ),
    )
    # Ending a hair before it, or starting a hair after it.
    if bound == "max":
        picked = pick_arrivals(stream, "spike", max_times_s=[float(times_s[300]) * (1 - 1e-12)])
    else:
        picked = pick_arrivals(stream, "spike", min_times_s=[float(times_s[300]) * (1 + 1e-12)])

    assert picked.arrivals is not None
    assert picked.arrivals[0][0].time_s == times_s[300]
