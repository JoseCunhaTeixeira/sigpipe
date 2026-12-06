import numpy as np
import torch

from sigpipe.base.beamforming import Beam
from sigpipe.base.stream import Stream
from sigpipe.objects.acquisition import PlanarAcquisition
from sigpipe.objects.coordinate import coordinates_to_tuples
from sigpipe.objects.dispersion import DispersionCurve


def beamform_cross(
    stream: Stream,
    medium_velocity: float | DispersionCurve,
    xgrid_lims: tuple[float, float],
    ygrid_lims: tuple[float, float],
    grid_spacing: float,
    fmin: float | None,
    fmax: float | None,
) -> Beam:
    if not isinstance(stream.acquisition, PlanarAcquisition):
        raise TypeError(
            "beamform_cross requires stream.acquisition to already be a "
            f"PlanarAcquisition, got {type(stream.acquisition).__name__}"
        )

    xgrid_coords = torch.arange(xgrid_lims[0], xgrid_lims[1], grid_spacing)
    ygrid_coords = torch.arange(ygrid_lims[0], ygrid_lims[1], grid_spacing)

    X, Y = torch.meshgrid(xgrid_coords, ygrid_coords, indexing="ij")
    gridpoints = torch.stack([X.ravel(), Y.ravel()], dim=1)

    stations = torch.Tensor(coordinates_to_tuples(stream.acquisition.receivers))[:, :2]

    distances_to_all_gridpoints = torch.linalg.norm(
        gridpoints[:, None, :] - stations[None, :, :], dim=2
    )

    xt = torch.from_numpy(stream.xt.copy())
    _, nt = xt.shape

    freqs = torch.fft.rfftfreq(nt, d=1 / stream.sampling_freq)
    omegas = 2 * torch.pi * freqs

    fmin = max(fmin, min(freqs)) if fmin is not None else min(freqs)

    fmax = min(fmax, max(freqs)) if fmax is not None else max(freqs)

    if isinstance(medium_velocity, DispersionCurve):
        fmin = max(fmin, min(medium_velocity.frequencies))
        fmax = min(fmax, max(medium_velocity.frequencies))

    freq_idx = torch.where((freqs >= fmin) & (freqs <= fmax))[0]
    freqs_lim = freqs[freq_idx]
    omegas_lim = omegas[freq_idx]

    if isinstance(medium_velocity, DispersionCurve):
        vs = torch.from_numpy(
            np.interp(freqs_lim, medium_velocity.frequencies, medium_velocity.phase_velocities)
        ).to(freqs_lim.device)
        traveltimes = distances_to_all_gridpoints[:, :, None] / vs
        greens_functions = torch.exp(-1j * omegas_lim[None, None, :] * traveltimes[:, :, :]).type(
            torch.complex64
        )
    else:
        traveltimes = distances_to_all_gridpoints / medium_velocity
        greens_functions = torch.exp(
            -1j * omegas_lim[None, None, :] * traveltimes[:, :, None]
        ).type(torch.complex64)

    xf = torch.fft.rfft(xt, dim=1)
    xf_lim = xf[:, freq_idx]

    K = xf_lim[:, None, :] * xf_lim.conj()[None, :, :]
    diag_idxs = torch.arange(K.shape[0])
    K[diag_idxs, diag_idxs, :] = torch.zeros(omegas_lim.shape, dtype=torch.complex64)

    beampowers = torch.zeros(gridpoints.shape[0], dtype=torch.float32)
    for iw in range(len(omegas_lim)):
        g = greens_functions[:, :, iw]
        Kw = K[:, :, iw]
        tmp = torch.matmul(g.conj(), Kw)
        beampowers += (tmp * g).sum(dim=1).real

    bp = beampowers.reshape(len(xgrid_coords), len(ygrid_coords))
    bp = abs(bp)
    bp = (bp - bp.min()) / (bp.max() - bp.min() + 1e-12)

    return Beam(
        xy_map=bp.cpu().numpy().astype(np.float32),
        xs=xgrid_coords.cpu().numpy().astype(np.float32),
        ys=ygrid_coords.cpu().numpy().astype(np.float32),
        acquisition=stream.acquisition,
    )
