from sigpipe_core import DispersionError

from sigpipe.algorithms.forward.surf96 import fwd_seismic_phase
from sigpipe.base.inversion import InversionResult
from sigpipe.objects.dispersion import DispersionCurves

MODEL_NAMES = ("best", "smooth_best", "median", "smooth_median", "ensemble")


def forward_model_all(
    result: InversionResult,
    observed_curves: DispersionCurves,
    compressional_to_shear_ratio: float,
) -> dict[str, DispersionCurves | None]:
    """Forward-model every named model (best, smooth_best, median, smooth_median,
    ensemble) at each observed curve's own frequencies.

    One dispersion-curve collection per model name. A model is `None` if the forward model
    can't resolve any mode for it at all (e.g. a finely-discretized smoothed
    model occasionally too ill-conditioned for the fundamental-mode root
    finder); individual unresolved modes are otherwise just omitted.
    """
    models = {name: getattr(result, name) for name in MODEL_NAMES}

    forward_modeled: dict[str, DispersionCurves | None] = {}
    for name, model in models.items():
        curves = []
        for observed_curve in observed_curves.curves:
            try:
                curves.append(
                    fwd_seismic_phase(
                        model.thicknesses.tolist(),
                        model.shear_velocities.tolist(),
                        observed_curve.mode,
                        observed_curve.frequencies,
                        compressional_to_shear_ratio,
                    )
                )
            except DispersionError:
                continue
        forward_modeled[name] = DispersionCurves(curves=tuple(curves)) if curves else None

    return forward_modeled
