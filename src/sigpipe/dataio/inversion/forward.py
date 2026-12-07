from sigpipe.algorithms.forward.dispersion import mode_curve
from sigpipe.base.inversion import InversionResult
from sigpipe.objects.dispersion import DispersionCurves

MODEL_NAMES = ("best", "smooth_best", "median", "smooth_median", "ensemble")


def forward_model_all(
    result: InversionResult, observed_curves: DispersionCurves
) -> dict[str, DispersionCurves | None]:
    """Each named model's curves (best, smooth_best, median, smooth_median, ensemble), of its own
    columns: each observed curve's mode, wave and velocity type at its frequencies, where the mode
    exists. None for a model holding none of those modes."""
    modelled: dict[str, DispersionCurves | None] = {}
    for name in MODEL_NAMES:
        model = getattr(result, name)
        curves = [
            curve
            for observed in observed_curves.curves
            if (
                curve := mode_curve(
                    model,
                    observed.frequencies,
                    wave_type=observed.wave_type,
                    velocity_type=observed.velocity_type,
                    mode=observed.mode,
                )
            )
            is not None
        ]
        modelled[name] = DispersionCurves(curves=tuple(curves)) if curves else None
    return modelled
