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
    medium_velocity_m_per_s: float | DispersionCurve,
    min_x_m: float,
    max_x_m: float,
    min_y_m: float,
    max_y_m: float,
    grid_step_m: float,
    min_frequency_hz: float | None,
    max_frequency_hz: float | None,
) -> Beam:
    """The cross-correlation beam of `stream`'s records over a grid of points every `grid_step_m`
    from (`min_x_m`, `min_y_m`) to (`max_x_m`, `max_y_m`), between `min_frequency_hz` and
    `max_frequency_hz` (the records' and the medium's band when None): each point's power, the waves
    taken to run at `medium_velocity_m_per_s` (one velocity, or a dispersion curve's), from 0 to 1."""
    if not isinstance(stream.acquisition, PlanarAcquisition):
        raise TypeError(
            "beamform_cross requires stream.acquisition to already be a "
            f"PlanarAcquisition, got {type(stream.acquisition).__name__}"
        )

    x_positions_m = torch.arange(min_x_m, max_x_m, grid_step_m)
    y_positions_m = torch.arange(min_y_m, max_y_m, grid_step_m)
    grid_x, grid_y = torch.meshgrid(x_positions_m, y_positions_m, indexing="ij")
    points = torch.stack([grid_x.ravel(), grid_y.ravel()], dim=1)
    stations = torch.Tensor(coordinates_to_tuples(stream.acquisition.receivers))[:, :2]
    distances_m = torch.linalg.norm(points[:, None, :] - stations[None, :, :], dim=2)

    amplitudes = torch.from_numpy(stream.amplitudes.copy())
    frequencies_hz = torch.fft.rfftfreq(amplitudes.shape[1], d=1 / stream.sampling_frequency_hz)
    low = (
        max(min_frequency_hz, min(frequencies_hz))
        if min_frequency_hz is not None
        else min(frequencies_hz)
    )
    high = (
        min(max_frequency_hz, max(frequencies_hz))
        if max_frequency_hz is not None
        else max(frequencies_hz)
    )
    if isinstance(medium_velocity_m_per_s, DispersionCurve):
        low = max(low, min(medium_velocity_m_per_s.frequencies_hz))
        high = min(high, max(medium_velocity_m_per_s.frequencies_hz))
    in_band = torch.where((frequencies_hz >= low) & (frequencies_hz <= high))[0]
    band_frequencies_hz = frequencies_hz[in_band]
    angular_frequencies_rad_per_s = 2 * torch.pi * band_frequencies_hz

    if isinstance(medium_velocity_m_per_s, DispersionCurve):
        velocities_m_per_s = torch.from_numpy(
            np.interp(
                band_frequencies_hz,
                medium_velocity_m_per_s.frequencies_hz,
                medium_velocity_m_per_s.velocities_m_per_s,
            )
        ).to(band_frequencies_hz.device)
        travel_times_s = distances_m[:, :, None] / velocities_m_per_s
        greens_functions = torch.exp(
            -1j * angular_frequencies_rad_per_s[None, None, :] * travel_times_s[:, :, :]
        ).type(torch.complex64)
    else:
        travel_times_s = distances_m / medium_velocity_m_per_s
        greens_functions = torch.exp(
            -1j * angular_frequencies_rad_per_s[None, None, :] * travel_times_s[:, :, None]
        ).type(torch.complex64)

    spectra = torch.fft.rfft(amplitudes, dim=1)[:, in_band]
    cross_spectra = spectra[:, None, :] * spectra.conj()[None, :, :]
    stations_index = torch.arange(cross_spectra.shape[0])
    cross_spectra[stations_index, stations_index, :] = torch.zeros(
        angular_frequencies_rad_per_s.shape, dtype=torch.complex64
    )

    powers = torch.zeros(points.shape[0], dtype=torch.float32)
    for bin_index in range(len(angular_frequencies_rad_per_s)):
        greens = greens_functions[:, :, bin_index]
        steered = torch.matmul(greens.conj(), cross_spectra[:, :, bin_index])
        powers += (steered * greens).sum(dim=1).real

    powers = abs(powers.reshape(len(x_positions_m), len(y_positions_m)))
    span = powers.max() - powers.min()
    powers = (powers - powers.min()) / span if span > 0 else torch.zeros_like(powers)

    return Beam(
        powers=powers.cpu().numpy(),
        x_positions_m=x_positions_m.cpu().numpy(),
        y_positions_m=y_positions_m.cpu().numpy(),
        acquisition=stream.acquisition,
    )
