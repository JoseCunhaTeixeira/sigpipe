from collections.abc import Callable

import numpy as np

from sigpipe.algorithms.forward.petro import fwd_petro_phase
from sigpipe.algorithms.forward.surf96 import Method, fwd_model_phase, fwd_seismic_phase
from sigpipe.base.inversion import InversionResult
from sigpipe.objects.dispersion import DispersionCurve
from sigpipe.objects.petro_model import PetroModel
from sigpipe.objects.velocity_model import VelocityModel

from .seismic.mcmc import inversion_mcmc


def _inversion_silex(*args: object, **kwargs: object) -> PetroModel:
    # Deferred import: `.petro.silex` requires keras/keras-nlp, an optional
    # dependency (`sigpipe[silex]`). Keeping it out of this module's top level
    # means importing `sigpipe.algorithms`/`sigpipe.transformers` doesn't
    # require keras unless the "silex" method is actually invoked.
    from .petro.silex import inversion_silex

    return inversion_silex(*args, **kwargs)  # type: ignore[arg-type]


DISPERSION_CURVE_INVERSION_METHODS: dict[str, Callable[..., InversionResult | PetroModel]] = {
    "mcmc": inversion_mcmc,
    "silex": _inversion_silex,
}


def _fwd_rayleigh(
    velocity_model: VelocityModel,
    mode: int,
    fs: np.ndarray,
    compressional_to_shear_ratio: float | None,
    method: Method = "count",
) -> DispersionCurve:
    """Mode `mode` of `velocity_model`, its Vp and density from Vs at
    `compressional_to_shear_ratio`, or its own (None)."""
    if compressional_to_shear_ratio is None:
        return fwd_model_phase(velocity_model, mode, fs, method)
    return fwd_seismic_phase(
        velocity_model.thicknesses.tolist(),
        velocity_model.shear_velocities.tolist(),
        mode,
        fs,
        compressional_to_shear_ratio,
        method,
    )


FORWARD_METHODS: dict[type, Callable[..., DispersionCurve]] = {
    PetroModel: fwd_petro_phase,
    VelocityModel: _fwd_rayleigh,
}
