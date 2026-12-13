import numpy as np
import pytest

from sigpipe.algorithms.records.processing.muting import mute
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.records.stream import Stream


@pytest.fixture
def shot() -> Stream:
    receivers = (Coordinate(x_m=10.0, y_m=0.0, z_m=0.0), Coordinate(x_m=20.0, y_m=0.0, z_m=0.0))
    return Stream(
        amplitudes=np.ones((2, 1_001), dtype=np.float32),
        times_s=np.arange(1_001) / 1_000,
        sampling_frequency_hz=1_000.0,
        acquisition=LinearAcquisition(
            source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0), receivers=receivers
        ),
    )


def test_the_surface_wave_window_keeps_the_waves_between_two_velocities(shot: Stream) -> None:
    kept = mute(
        shot, min_velocity_m_per_s=100.0, max_velocity_m_per_s=1_000.0, taper_sample_count=50
    )

    # At 10 m: from 10 ms (1,000 m/s) to 100 ms (100 m/s), ramps of 50 samples around.
    first = kept.amplitudes[0]
    assert (first[12:100] == 1).all() and (first[150:] == 0).all()
    assert first[125] == pytest.approx(0.5, abs=0.05)  # halfway down the ramp after 100 ms
    # At 20 m: from 20 to 200 ms.
    assert (kept.amplitudes[1][22:200] == 1).all() and (kept.amplitudes[1][250:] == 0).all()


def test_a_ramp_cut_by_the_trace_start_keeps_its_width(shot: Stream) -> None:
    kept = mute(shot, max_velocity_m_per_s=1_000.0, taper_sample_count=50)

    # 10 and 20 samples of ramp before the window: the ramp's last ones, not a whole ramp
    # squeezed in (which starts at 0).
    ramp = 0.5 * (1 - np.cos(np.pi * np.arange(50) / 49))
    assert kept.amplitudes[0][0] == pytest.approx(ramp[40], abs=0.03)
    assert kept.amplitudes[1][0] == pytest.approx(ramp[30], abs=0.03)


def test_a_width_keeps_the_shots_pulse_after_the_slowest_arrival(shot: Stream) -> None:
    kept = mute(
        shot, min_velocity_m_per_s=100.0, max_velocity_m_per_s=1_000.0, pulse_duration_s=0.05
    )

    # At 10 m: from 10 ms to 100 ms + 50 ms; at 20 m, to 200 ms + 50 ms.
    assert (kept.amplitudes[0][10:150] == 1).all() and (kept.amplitudes[0][151:] == 0).all()
    assert (kept.amplitudes[1][20:250] == 1).all() and (kept.amplitudes[1][251:] == 0).all()


@pytest.mark.parametrize("hair", [1 - 1e-12, 1 + 1e-12], ids=["a hair before", "a hair after"])
@pytest.mark.parametrize("bound", ["min", "max"])
def test_a_time_bound_a_hair_off_a_sample_mutes_as_on_it(
    shot: Stream, bound: str, hair: float
) -> None:
    # A bound typed 0.3 s, or computed to it, on the sample at 0.3 s: the same mute.
    on_s, off_s = float(shot.times_s[300]), float(shot.times_s[300]) * hair
    on_it, off_it = (
        mute(shot, min_time_s=time_s) if bound == "min" else mute(shot, max_time_s=time_s)
        for time_s in (on_s, off_s)
    )

    np.testing.assert_array_equal(off_it.amplitudes, on_it.amplitudes)


def test_a_lowest_velocity_of_0_mutes_no_arrival() -> None:
    # Every arrival is faster than 0 m/s, the virtual source's own trace (offset 0) too.
    at_the_source = Coordinate(x_m=0.0, y_m=0.0, z_m=0.0)
    correlations = Stream(
        amplitudes=np.ones((2, 101), dtype=np.float32),
        times_s=np.arange(101) / 1_000,
        sampling_frequency_hz=1_000.0,
        acquisition=LinearAcquisition(
            source=at_the_source,
            receivers=(at_the_source, Coordinate(x_m=10.0, y_m=0.0, z_m=0.0)),
        ),
    )

    kept = mute(correlations, min_velocity_m_per_s=0.0)

    np.testing.assert_array_equal(kept.amplitudes, correlations.amplitudes)
    with pytest.raises(ValueError, match="max_velocity_m_per_s must be above 0"):
        mute(correlations, max_velocity_m_per_s=0.0)
