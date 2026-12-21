import numpy as np
import pytest

from sigpipe.algorithms.dispersion.imaging.phase_shift import dispersion_phase_shift
from sigpipe.algorithms.records.processing.correlation import correlate_cross
from sigpipe.algorithms.records.processing.flipping import flip
from sigpipe.algorithms.records.processing.selection import fk_ratio, fk_ratios, selection_fk
from sigpipe.objects.acquisition.acquisition import LinearAcquisition, known_acquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.records.stream import FlipAxis, Stream

SAMPLING_FREQUENCY_HZ = 500.0
TIMES_S = np.arange(1_000) / SAMPLING_FREQUENCY_HZ


def _wave(positions_m: np.ndarray, velocity_m_per_s: float = 200.0) -> Stream:
    """A 20 Hz wave running along receivers at `positions_m` (m) at `velocity_m_per_s`: toward
    larger offsets when positive, smaller ones when negative."""
    amplitudes = np.sin(
        2 * np.pi * 20 * (TIMES_S[None, :] - positions_m[:, None] / velocity_m_per_s)
    ).astype(np.float32)
    return Stream(
        amplitudes=amplitudes,
        times_s=TIMES_S,
        sampling_frequency_hz=SAMPLING_FREQUENCY_HZ,
        acquisition=LinearAcquisition(
            source=Coordinate(x_m=-1.0, y_m=0.0, z_m=0.0),
            receivers=tuple(Coordinate(x_m=float(x), y_m=0.0, z_m=0.0) for x in positions_m),
        ),
    )


def test_a_window_surveyed_to_the_millimetre_is_evenly_spaced() -> None:
    # 24 receivers 1 m apart, each placed to the millimetre: spacings 0.998 to 1.002 m.
    rng = np.random.default_rng(3)
    positions_m = np.round(np.arange(24.0) + rng.uniform(-0.001, 0.001, 24), 3)

    assert selection_fk([_wave(positions_m)], threshold=0.5)[0]


def test_a_window_with_an_excluded_trace_is_refused_by_the_fk_selection() -> None:
    # The receiver at 10 m excluded: 2 m between those at 9 and 11 m, the others 1 m apart.
    positions_m = np.delete(np.arange(24.0), 10)

    with pytest.raises(
        ValueError,
        match=r"evenly spaced receivers.* 2 m between the receivers at x = 9 and 11 m \(1 m off\)"
        r".*left-out trace or relief",
    ):
        fk_ratio(_wave(positions_m))


def test_a_flipped_segment_keeps_each_trace_on_its_receiver() -> None:
    # Running toward smaller offsets, the wave is flipped: its traces reversed with their receivers.
    stream = _wave(np.arange(24.0), velocity_m_per_s=-200.0)

    (flipped,), _ = selection_fk([stream], threshold=0.5, flip_negatives=True)

    np.testing.assert_array_equal(flipped.amplitudes, stream.amplitudes[::-1])
    assert known_acquisition(flipped.acquisition).receivers == tuple(
        reversed(known_acquisition(stream.acquisition).receivers)
    )


def test_on_an_even_window_a_flipped_segment_is_imaged_as_its_mirror_was() -> None:
    # On receivers evenly spaced, the segment flipped with its receivers correlates into the
    # gather its mirror did (its traces as if its waves ran the other way): the same image.
    stream = _wave(np.arange(24.0), velocity_m_per_s=-200.0)
    (flipped,), _ = selection_fk([stream], threshold=0.5, flip_negatives=True)

    (with_receivers,) = correlate_cross(flipped, virtual_source_index=0, part="causal")
    (as_mirror,) = correlate_cross(
        flip(stream, FlipAxis.SPACE, flip_acquisition=False), virtual_source_index=0, part="causal"
    )
    images = [
        dispersion_phase_shift(
            gather,
            wave_type="rayleigh",
            min_frequency_hz=5.0,
            max_frequency_hz=60.0,
            min_velocity_m_per_s=50.0,
            max_velocity_m_per_s=600.0,
        )
        for gather in (with_receivers, as_mirror)
    ]

    np.testing.assert_allclose(
        known_acquisition(with_receivers.acquisition).offsets_m,
        known_acquisition(as_mirror.acquisition).offsets_m,
        atol=1e-9,
    )
    np.testing.assert_allclose(images[0].energies, images[1].energies, atol=1e-6)


def test_the_fk_band_takes_each_velocity_given() -> None:
    # A 20 Hz wave moving along the profile at 200 m/s, 24 receivers 1 m apart.
    sampling_frequency_hz = 500.0
    times_s = np.arange(1_000) / sampling_frequency_hz
    receiver_positions_m = np.arange(24, dtype=float)
    xt = np.sin(2 * np.pi * 20 * (times_s[None, :] - receiver_positions_m[:, None] / 200)).astype(
        np.float32
    )
    receivers = tuple(Coordinate(x_m=float(x), y_m=0.0, z_m=0.0) for x in receiver_positions_m)
    stream = Stream(
        amplitudes=xt,
        times_s=times_s,
        sampling_frequency_hz=sampling_frequency_hz,
        acquisition=LinearAcquisition(
            source=Coordinate(x_m=-1.0, y_m=0.0, z_m=0.0), receivers=receivers
        ),
    )

    # No bound: all of its energy, one-sided, kept; above 500 m/s only, none of it.
    assert selection_fk([stream], threshold=0.5)[0] == [stream]
    assert selection_fk([stream], threshold=0.5, min_velocity_m_per_s=500.0)[0] == []


def test_the_ratios_of_several_bands_are_each_one_s() -> None:
    sampling_frequency_hz = 500.0
    times_s = np.arange(1_000) / sampling_frequency_hz
    receiver_positions_m = np.arange(12, dtype=float)
    rng = np.random.default_rng(2)
    xt = (
        np.sin(2 * np.pi * 20 * (times_s[None, :] - receiver_positions_m[:, None] / 200))
        + 0.5 * rng.standard_normal((12, 1_000))
    ).astype(np.float32)
    receivers = tuple(Coordinate(x_m=float(x), y_m=0.0, z_m=0.0) for x in receiver_positions_m)
    stream = Stream(
        amplitudes=xt,
        times_s=times_s,
        sampling_frequency_hz=sampling_frequency_hz,
        acquisition=LinearAcquisition(
            source=Coordinate(x_m=-1.0, y_m=0.0, z_m=0.0), receivers=receivers
        ),
    )
    velocity_bands_m_per_s = [(None, None), (80.0, 1_500.0), (300.0, None)]

    assert fk_ratios(stream, velocity_bands_m_per_s) == [
        fk_ratio(stream, *velocity_band_m_per_s) for velocity_band_m_per_s in velocity_bands_m_per_s
    ]


@pytest.mark.parametrize("unit", [1e-20, 1e20])
def test_the_fk_ratio_is_the_same_whatever_the_records_unit(unit: float) -> None:
    # A correlation of two records in metres per newton is near 1e-20: the energies either way
    # along the profile, and so their ratio, scale alike.
    sampling_frequency_hz = 500.0
    times_s = np.arange(1_000) / sampling_frequency_hz
    receiver_positions_m = np.arange(24, dtype=float)
    xt = np.sin(2 * np.pi * 20 * (times_s[None, :] - receiver_positions_m[:, None] / 200)).astype(
        np.float32
    )
    receivers = tuple(Coordinate(x_m=float(x), y_m=0.0, z_m=0.0) for x in receiver_positions_m)
    acquisition = LinearAcquisition(
        source=Coordinate(x_m=-1.0, y_m=0.0, z_m=0.0), receivers=receivers
    )
    ratios = [
        fk_ratio(
            Stream(
                amplitudes=amplitudes,
                times_s=times_s,
                sampling_frequency_hz=sampling_frequency_hz,
                acquisition=acquisition,
            ),
            min_velocity_m_per_s=100.0,
        )
        for amplitudes in (xt, xt * np.float32(unit))
    ]
    assert ratios[1] == pytest.approx(ratios[0], rel=1e-5)


def test_a_band_holding_none_of_the_spectrum_has_a_ratio_of_0() -> None:
    # Above 1e9 m/s no wavenumber but 0 is left, and it is neither way along the profile.
    sampling_frequency_hz = 500.0
    times_s = np.arange(1_000) / sampling_frequency_hz
    receiver_positions_m = np.arange(24, dtype=float)
    xt = np.sin(2 * np.pi * 20 * (times_s[None, :] - receiver_positions_m[:, None] / 200)).astype(
        np.float32
    )
    receivers = tuple(Coordinate(x_m=float(x), y_m=0.0, z_m=0.0) for x in receiver_positions_m)
    stream = Stream(
        amplitudes=xt,
        times_s=times_s,
        sampling_frequency_hz=sampling_frequency_hz,
        acquisition=LinearAcquisition(
            source=Coordinate(x_m=-1.0, y_m=0.0, z_m=0.0), receivers=receivers
        ),
    )

    assert fk_ratio(stream, min_velocity_m_per_s=1e9) == 0.0


@pytest.mark.parametrize("trace_count", [7, 8, 9, 11])
def test_noise_running_no_way_has_a_ratio_near_0_on_any_count_of_traces(trace_count: int) -> None:
    # White noise runs neither way: over many segments its ratio averages 0, on an even count of
    # traces too (its Nyquist wavenumber on neither side). Counted negative, it averaged -0.14 on
    # 8 traces and on 7 padded to 8, -0.09 on 11 padded to 12.
    rng = np.random.default_rng(trace_count)
    positions_m = np.arange(trace_count) * 1.5
    acquisition = _wave(positions_m).acquisition
    ratios = [
        fk_ratio(
            Stream(
                amplitudes=rng.standard_normal((trace_count, TIMES_S.size)).astype(np.float32),
                times_s=TIMES_S,
                sampling_frequency_hz=SAMPLING_FREQUENCY_HZ,
                acquisition=acquisition,
            )
        )
        for _ in range(200)
    ]
    assert abs(float(np.mean(ratios))) < 0.01
