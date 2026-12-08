"""The cross-correlation beam of a stream's records over a grid of points (torch: sigpipe's
beamforming extra)."""

import numpy as np

try:
    import torch
except ModuleNotFoundError as error:
    raise ModuleNotFoundError(
        f"The beam needs {error.name}, not installed: install sigpipe's beamforming extra "
        "(pip install 'sigpipe[beamforming]', or uv sync --extra beamforming)",
        name=error.name,
    ) from error

from sigpipe.objects.acquisition.acquisition import PlanarAcquisition
from sigpipe.objects.beams.beam import Beam
from sigpipe.objects.coordinate import coordinates_to_tuples
from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.records.stream import Stream


def beamform_cross(
    stream: Stream,
    medium_velocity: float | DispersionCurve,
    min_x: float,
    max_x: float,
    min_y: float,
    max_y: float,
    grid_step: float,
    min_frequency: float | None,
    max_frequency: float | None,
) -> Beam:
    """The cross-correlation beam of `stream`'s records over a grid of points every `grid_step`
    from (`min_x`, `min_y`) to (`max_x`, `max_y`), between `min_frequency` and `max_frequency`
    (the records' and the medium's band when None): each point's power, the waves taken to run
    at `medium_velocity` (one velocity, or a dispersion curve's), from 0 to 1."""
    if not isinstance(stream.acquisition, PlanarAcquisition):
        raise TypeError(
            "beamform_cross requires stream.acquisition to already be a "
            f"PlanarAcquisition, got {type(stream.acquisition).__name__}"
        )

    x_positions = torch.arange(min_x, max_x, grid_step)
    y_positions = torch.arange(min_y, max_y, grid_step)
    grid_x, grid_y = torch.meshgrid(x_positions, y_positions, indexing="ij")
    points = torch.stack([grid_x.ravel(), grid_y.ravel()], dim=1)
    stations = torch.Tensor(coordinates_to_tuples(stream.acquisition.receivers))[:, :2]
    distances = torch.linalg.norm(points[:, None, :] - stations[None, :, :], dim=2)

    amplitudes = torch.from_numpy(stream.amplitudes.copy())
    frequencies = torch.fft.rfftfreq(amplitudes.shape[1], d=1 / stream.sampling_frequency)
    low = max(min_frequency, min(frequencies)) if min_frequency is not None else min(frequencies)
    high = min(max_frequency, max(frequencies)) if max_frequency is not None else max(frequencies)
    if isinstance(medium_velocity, DispersionCurve):
        low = max(low, min(medium_velocity.frequencies))
        high = min(high, max(medium_velocity.frequencies))
    in_band = torch.where((frequencies >= low) & (frequencies <= high))[0]
    band_frequencies = frequencies[in_band]
    angular_frequencies = 2 * torch.pi * band_frequencies

    if isinstance(medium_velocity, DispersionCurve):
        velocities = torch.from_numpy(
            np.interp(band_frequencies, medium_velocity.frequencies, medium_velocity.velocities)
        ).to(band_frequencies.device)
        travel_times = distances[:, :, None] / velocities
        greens_functions = torch.exp(
            -1j * angular_frequencies[None, None, :] * travel_times[:, :, :]
        ).type(torch.complex64)
    else:
        travel_times = distances / medium_velocity
        greens_functions = torch.exp(
            -1j * angular_frequencies[None, None, :] * travel_times[:, :, None]
        ).type(torch.complex64)

    spectra = torch.fft.rfft(amplitudes, dim=1)[:, in_band]
    cross_spectra = spectra[:, None, :] * spectra.conj()[None, :, :]
    stations_index = torch.arange(cross_spectra.shape[0])
    cross_spectra[stations_index, stations_index, :] = torch.zeros(
        angular_frequencies.shape, dtype=torch.complex64
    )

    powers = torch.zeros(points.shape[0], dtype=torch.float32)
    for bin_index in range(len(angular_frequencies)):
        greens = greens_functions[:, :, bin_index]
        steered = torch.matmul(greens.conj(), cross_spectra[:, :, bin_index])
        powers += (steered * greens).sum(dim=1).real

    powers = abs(powers.reshape(len(x_positions), len(y_positions)))
    span = powers.max() - powers.min()
    powers = (powers - powers.min()) / span if span > 0 else torch.zeros_like(powers)

    return Beam(
        powers=powers.cpu().numpy(),
        x_positions=x_positions.cpu().numpy(),
        y_positions=y_positions.cpu().numpy(),
        acquisition=stream.acquisition,
    )
