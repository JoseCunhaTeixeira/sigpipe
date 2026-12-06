"""A soil column's dispersion curves: its rock physics' profile (forward.rock_physics) over the
elastic column under it (its `substratum`), forward-modelled by sigpipe-core."""

import numpy as np
import sigpipe_core

from sigpipe.algorithms.forward.rock_physics import rock_physics
from sigpipe.algorithms.forward.surf96 import by_period
from sigpipe.objects.acquisition import UNKNOWN_ACQUISITION
from sigpipe.objects.dispersion import DispersionCurve, DispersionCurves
from sigpipe.objects.petro_model import PetroModel
from sigpipe.objects.rock_physics import RockPhysics


def _layer_arrays(
    model: PetroModel, dz: float, constants: RockPhysics
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Flat thickness/Vp/Vs/rho arrays for sigpipe_core.phase_dispersion, in (km, km/s, km/s,
    g/cm3): `model`'s rock physics sampled every `dz`, over its substratum.

    The samples' spacings (`np.diff` of their depths) are one fewer than the samples, so they
    are paired with the first ones' velocities and densities, the very last one dropped, before
    the substratum's layers (shallowest first, its half-space last).

    Without a substratum, the deepest layer is just the last rock-physics sample -- i.e. whatever
    soil happens to be at the bottom of the modeled column acts as the half-space the forward
    model extends to infinity. That's rarely physically intended (real soil columns sit on a
    stiffer substrate), so a column compared against a model that assumes a specific substrate
    -- e.g. Silex, trained with a fixed bedrock under every synthetic sample -- must hold the
    same substratum or the low-frequency end of the curve won't correspond.
    """
    profile = rock_physics(model, depth_step=dz, constants=constants)
    spacings = np.diff(profile.depths)
    layer_count = spacings.size
    compressional_velocities = profile.compressional_velocities[:layer_count]
    shear_velocities = profile.shear_velocities[:layer_count]
    densities = profile.bulk_densities[:layer_count]
    substratum = model.substratum
    if substratum is None:
        layers = (spacings, compressional_velocities, shear_velocities, densities)
    else:
        layers = (
            np.concatenate((spacings, substratum.thicknesses)),
            np.concatenate((compressional_velocities, substratum.compressional_velocities)),
            np.concatenate((shear_velocities, substratum.shear_velocities)),
            np.concatenate((densities, substratum.densities)),
        )

    def per_thousand(values: np.ndarray) -> np.ndarray:
        """m to km and kg/m^3 to g/cm^3, contiguous in float64 as sigpipe_core takes them."""
        return np.ascontiguousarray(values / 1_000, dtype=np.float64)

    thicknesses, vps, vss, rhos = (per_thousand(values) for values in layers)
    return thicknesses, vps, vss, rhos


def fwd_petro_phase(
    model: PetroModel,
    mode: int,
    fs: np.ndarray,
    *,
    dz: float = 0.01,
    constants: RockPhysics = RockPhysics(),
) -> DispersionCurve:
    """`model`'s Rayleigh mode `mode` at `fs` (Hz): its phase velocities (m/s), NaN where the
    mode does not exist."""
    layers = _layer_arrays(model, dz, constants)
    periods = np.ascontiguousarray(1 / fs[::-1], dtype=np.float64)  # Hz to s, increasing
    vr = by_period(periods, *sigpipe_core.phase_dispersion(periods, *layers, mode))
    vr = vr[::-1] * 1_000  # Reverse back and km/s to m/s
    return DispersionCurve(
        frequencies=fs,
        velocities=vr,
        wave_type="rayleigh",
        velocity_type="phase",
        mode=mode,
        acquisition=UNKNOWN_ACQUISITION,
    )


def fwd_petro_resolved(
    model: PetroModel, fs: np.ndarray, *, dz: float, min_dz: float, constants: RockPhysics
) -> DispersionCurve:
    """`model`'s fundamental Rayleigh mode at `fs` (Hz) as Silex's training computes its curves:
    its rock physics sampled every `dz`, or a tenth of it while a frequency is not resolved, down
    to `min_dz`; the finest step's curve NaN where it is not resolved either. Raises
    sigpipe_core's DispersionError where the finest step resolves no frequency."""
    step = dz
    while True:
        finest = step / 10 < min_dz
        try:
            curve = fwd_petro_phase(model, 0, fs, dz=step, constants=constants)
        except sigpipe_core.DispersionError:
            if finest:
                raise
        else:
            if finest or np.isfinite(curve.velocities).all():
                return curve
        step /= 10


def fwd_petro_all_modes(
    model: PetroModel,
    fs: np.ndarray,
    *,
    dz: float = 0.01,
    constants: RockPhysics = RockPhysics(),
) -> DispersionCurves | None:
    """Forward-model every Rayleigh mode (0, 1, 2, ...) the model supports, across
    the full given frequency axis, stopping at the first mode the forward model can't resolve.

    Petro-model counterpart of `forward.surf96.fwd_seismic_all_modes`, using
    the rock physics (`rock_physics`) in place of
    a fixed Vp/Vs ratio to get Vp and density. Returns None if not even the
    fundamental mode can be resolved.
    """
    layers = _layer_arrays(model, dz, constants)
    periods = np.ascontiguousarray((1 / fs[fs > 0])[::-1], dtype=np.float64)  # s, increasing

    curves: list[DispersionCurve] = []
    mode = 0
    while True:
        try:
            found, velocity = sigpipe_core.phase_dispersion(periods, *layers, mode)
        except sigpipe_core.DispersionError:
            break
        if found.shape[0] == 0:
            break
        curves.append(
            DispersionCurve(
                frequencies=1 / found[::-1],
                velocities=velocity[::-1] * 1_000,
                wave_type="rayleigh",
                velocity_type="phase",
                mode=mode,
                acquisition=UNKNOWN_ACQUISITION,
            )
        )
        mode += 1

    return DispersionCurves(curves=tuple(curves)) if curves else None
