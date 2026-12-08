import numpy as np
import pytest

from sigpipe.algorithms.records.processing.selection import fk_ratio, fk_ratios, selection_fk
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.records.stream import Stream


def test_the_fk_band_takes_each_velocity_given() -> None:
    # A 20 Hz wave moving along the line at 200 m/s, 24 receivers 1 m apart.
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
    assert selection_fk(stream, threshold=0.5) is stream
    assert selection_fk(stream, threshold=0.5, min_velocity_m_per_s=500.0) is None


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
    # along the line, and so their ratio, scale alike.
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
    # Above 1e9 m/s no wavenumber but 0 is left, and it is neither way along the line.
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
