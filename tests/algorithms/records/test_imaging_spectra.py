"""A stream's spectra (stream_spectra): each trace's amplitude spectrum, 0 to Nyquist, scaled to
its own largest, at its receiver along the line, the band given drawn over them."""

import numpy as np

from sigpipe.algorithms.records.spectra import stream_spectra
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.records.stream import Stream


def test_a_streams_spectra_peak_at_each_traces_frequency_scaled_to_its_largest() -> None:
    line = LinearAcquisition(
        source=Coordinate(x=0.0, y=0.0, z=0.0),
        receivers=(Coordinate(x=2.0, y=0.0, z=0.0), Coordinate(x=4.0, y=0.0, z=0.0)),
    )
    times = np.arange(500) / 500.0
    amplitudes = np.stack((np.sin(2 * np.pi * 20.0 * times), 3 * np.sin(2 * np.pi * 50.0 * times)))
    stream = Stream(amplitudes=amplitudes, times=times, sampling_frequency=500.0, acquisition=line)
    spectra = stream_spectra(stream, min_frequency=10.0, max_frequency=60.0)
    assert spectra.positions.tolist() == [2.0, 4.0]
    assert (spectra.frequencies[0], spectra.frequencies[-1]) == (0.0, 250.0)
    peaks = spectra.frequencies[spectra.amplitudes.argmax(axis=1)]
    assert peaks.tolist() == [20.0, 50.0]
    assert spectra.amplitudes.max(axis=1).tolist() == [1.0, 1.0]
    assert (spectra.min_frequency, spectra.max_frequency) == (10.0, 60.0)
