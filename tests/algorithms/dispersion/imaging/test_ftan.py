"""FTAN: each trace's energies by frequency and group velocity, an image of its own (a
DispersionImage of group velocities), saved and read as one."""

from pathlib import Path

import numpy as np
import pytest
from scipy.signal import hilbert

from sigpipe.algorithms.dispersion.imaging.ftan import dispersion_ftan, ftan
from sigpipe.objects.acquisition.acquisition import LinearAcquisition, known_acquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import DispersionImage
from sigpipe.objects.records.stream import Stream


def test_ftan_gives_an_image_of_group_velocities(tmp_path: Path) -> None:
    acquisition = LinearAcquisition(
        source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
        receivers=tuple(Coordinate(x_m=5.0 + 2.0 * i, y_m=0.0, z_m=0.0) for i in range(3)),
    )
    stream = Stream(
        amplitudes=np.random.default_rng(0).standard_normal((3, 400)),
        times_s=np.arange(400) / 200.0,
        sampling_frequency_hz=200.0,
        acquisition=acquisition,
    )

    images = dispersion_ftan(
        stream,
        wave_type="rayleigh",
        min_frequency_hz=5.0,
        max_frequency_hz=40.0,
        min_velocity_m_per_s=100.0,
        max_velocity_m_per_s=600.0,
        frequency_count=12,
        velocity_count=20,
    )

    assert isinstance(images, list) and len(images) == 3
    image = images[0]
    assert isinstance(image, DispersionImage) and image.velocity_type == "group"
    assert image.energies.shape == (12, 20)
    assert image.velocities_m_per_s[[0, -1]].tolist() == [100.0, 600.0]
    image.save(tmp_path / "DispersionImage_0000.hdf5")
    loaded = DispersionImage.load(tmp_path / "DispersionImage_0000.hdf5")
    assert loaded.model_dump_json() == image.model_dump_json()


@pytest.mark.parametrize("unit", [1e-10, 1e10])
def test_ftan_s_image_is_the_same_whatever_the_records_unit(unit: float) -> None:
    # Each frequency's row over its largest value: a shot in metres per newton (near 1e-10) gives
    # the images a shot in any unit does; a dead trace's image is dark.
    acquisition = LinearAcquisition(
        source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
        receivers=tuple(Coordinate(x_m=5.0 + 2.0 * i, y_m=0.0, z_m=0.0) for i in range(3)),
    )
    xt = np.random.default_rng(0).standard_normal((3, 400))
    xt[1] = 0.0
    images = [
        [
            image.energies
            for image in dispersion_ftan(
                Stream(
                    amplitudes=amplitudes,
                    times_s=np.arange(400) / 200.0,
                    sampling_frequency_hz=200.0,
                    acquisition=acquisition,
                ),
                wave_type="rayleigh",
                min_frequency_hz=5.0,
                max_frequency_hz=40.0,
                min_velocity_m_per_s=100.0,
                max_velocity_m_per_s=600.0,
                frequency_count=12,
                velocity_count=20,
                normalize=True,
            )
        ]
        for amplitudes in (xt, xt * unit)
    ]
    assert np.isfinite(images[1]).all() and not np.any(images[1][1])
    np.testing.assert_allclose(images[1], images[0], rtol=1e-5, atol=1e-6)


def _three_traces() -> Stream:
    acquisition = LinearAcquisition(
        source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
        receivers=tuple(Coordinate(x_m=5.0 + 2.0 * i, y_m=0.0, z_m=0.0) for i in range(3)),
    )
    return Stream(
        amplitudes=np.random.default_rng(0).standard_normal((3, 400)),
        times_s=np.arange(400) / 200.0,
        sampling_frequency_hz=200.0,
        acquisition=acquisition,
    )


def test_each_traces_image_is_under_its_own_source_and_receiver() -> None:
    stream = _three_traces()

    images = dispersion_ftan(
        stream,
        wave_type="rayleigh",
        min_frequency_hz=5.0,
        max_frequency_hz=40.0,
        min_velocity_m_per_s=100.0,
        max_velocity_m_per_s=600.0,
        frequency_count=12,
        velocity_count=20,
    )

    acquisition = known_acquisition(stream.acquisition)
    assert [image.acquisition for image in images] == [
        acquisition.replace(receivers=(receiver,)) for receiver in acquisition.receivers
    ]


def test_each_frequency_reads_its_envelope_at_every_velocity_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The image is the envelope's value at each velocity's arrival, offset / velocity, 0 outside
    # the record, read once a frequency (no interpolation a cell).
    trace = np.random.default_rng(1).standard_normal(400)
    frequency_count = 12
    interpolate = np.interp
    calls: list[int] = []

    def counted(*arguments: object, **keywords: object) -> np.ndarray:
        calls.append(1)
        return interpolate(*arguments, **keywords)  # pyright: ignore[reportArgumentType, reportCallIssue]

    monkeypatch.setattr(np, "interp", counted)
    frequencies_hz, velocities_m_per_s, energies = ftan(
        trace,
        250.0,
        200.0,
        min_frequency_hz=5.0,
        max_frequency_hz=40.0,
        min_velocity_m_per_s=100.0,
        max_velocity_m_per_s=600.0,
        frequency_count=frequency_count,
        velocity_count=20,
    )
    monkeypatch.undo()

    assert len(calls) <= frequency_count
    times_s = np.arange(400) / 200.0
    spectrum = np.fft.fft(trace)
    spectrum_frequencies_hz = np.fft.fftfreq(400, 1 / 200.0)
    for row, frequency_hz in enumerate(frequencies_hz):
        gaussian = np.exp(
            -10.0 * ((np.abs(spectrum_frequencies_hz) - frequency_hz) / frequency_hz) ** 2
        )
        filtered = np.fft.ifft(spectrum * gaussian).real
        envelope = np.abs(np.asarray(hilbert(filtered)))
        for column, velocity_m_per_s in enumerate(velocities_m_per_s):
            expected = np.interp(250.0 / velocity_m_per_s, times_s, envelope, left=0, right=0)
            assert energies[row, column] == pytest.approx(expected, rel=1e-4, abs=1e-6)
