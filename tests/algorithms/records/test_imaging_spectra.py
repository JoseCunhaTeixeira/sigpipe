"""A stream's spectra (stream_spectra): each trace's amplitude spectrum, 0 to Nyquist, scaled to
its own largest, at its receiver along the profile, the band given drawn over them."""

import numpy as np

from sigpipe.algorithms.records.spectra import stream_spectra
from sigpipe.objects.acquisition.acquisition import LinearAcquisition, PlanarAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.records.stream import Stream


def test_a_streams_spectra_peak_at_each_traces_frequency_scaled_to_its_largest() -> None:
    profile = LinearAcquisition(
        source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
        receivers=(Coordinate(x_m=2.0, y_m=0.0, z_m=0.0), Coordinate(x_m=4.0, y_m=0.0, z_m=0.0)),
    )
    times_s = np.arange(500) / 500.0
    amplitudes = np.stack(
        (np.sin(2 * np.pi * 20.0 * times_s), 3 * np.sin(2 * np.pi * 50.0 * times_s))
    )
    stream = Stream(
        amplitudes=amplitudes, times_s=times_s, sampling_frequency_hz=500.0, acquisition=profile
    )
    spectra = stream_spectra(stream, min_frequency_hz=10.0, max_frequency_hz=60.0)
    assert spectra.positions_m.tolist() == [2.0, 4.0]
    assert (spectra.frequencies_hz[0], spectra.frequencies_hz[-1]) == (0.0, 250.0)
    peaks_hz = spectra.frequencies_hz[spectra.amplitudes.argmax(axis=1)]
    assert peaks_hz.tolist() == [20.0, 50.0]
    assert spectra.amplitudes.max(axis=1).tolist() == [1.0, 1.0]
    assert (spectra.min_frequency_hz, spectra.max_frequency_hz) == (10.0, 60.0)


def test_a_profile_along_y_surveyed_to_the_millimetre_is_drawn_at_its_offsets() -> None:
    # Receivers 2 m apart along y, their x a millimetre either side of the source's: no x to
    # tell them apart, their distances from the source do.
    profile = PlanarAcquisition(
        source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
        receivers=tuple(
            Coordinate(x_m=0.001 * (-1) ** k, y_m=2.0 * k, z_m=0.0) for k in range(1, 5)
        ),
    )
    times_s = np.arange(500) / 500.0
    stream = Stream(
        amplitudes=np.sin(2 * np.pi * 20.0 * times_s)[None, :].repeat(4, axis=0),
        times_s=times_s,
        sampling_frequency_hz=500.0,
        acquisition=profile,
    )

    spectra = stream_spectra(stream)

    np.testing.assert_allclose(spectra.positions_m, profile.offsets_m)
