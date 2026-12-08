"""A soil column's dispersion curves: its elastic column's (rock_physics), modelled by
the seismic forward (seismic.py)."""

import numpy as np
from numpy.typing import ArrayLike

from sigpipe.algorithms.forward.dispersion.seismic import mode_curve
from sigpipe.algorithms.grounds.rock_physics import elastic_column
from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.grounds.petro_model import PetroModel
from sigpipe.objects.grounds.rock_physics import RockPhysics


def soil_dispersion(
    model: PetroModel,
    frequencies_hz: ArrayLike,
    *,
    depth_step_m: float,
    min_depth_step_m: float,
    constants: RockPhysics,
) -> DispersionCurve | None:
    """Soil column `model`'s fundamental mode of Rayleigh waves, its phase velocities at
    `frequencies_hz` (Hz), as Silex's training computes its curves: its elastic column's
    (`elastic_column`) at `depth_step_m`, or a tenth of it while the mode lacks a frequency, down to
    `min_depth_step_m`; the finest step's curve of the frequencies it holds. None where it holds
    none."""
    step_m = depth_step_m
    while True:
        curve = mode_curve(
            elastic_column(model, depth_step_m=step_m, constants=constants),
            frequencies_hz,
            wave_type="rayleigh",
            velocity_type="phase",
            mode=0,
        )
        resolved = curve is not None and curve.frequencies_hz.size == np.size(frequencies_hz)
        if resolved or step_m / 10 < min_depth_step_m:
            return curve
        step_m /= 10
