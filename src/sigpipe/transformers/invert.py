from collections.abc import Sequence

from sigpipe.algorithms.inversion.registry import DISPERSION_CURVE_INVERSION_METHODS
from sigpipe.base.transformer import MethodTransformer
from sigpipe.objects.dispersion import DispersionCurves
from sigpipe.objects.inversion import InversionResult
from sigpipe.objects.petro_model import PetroModel


class Invert(MethodTransformer[DispersionCurves, DispersionCurves | InversionResult | PetroModel]):
    """Each window's curves inverted together, at the middle of their acquisition."""

    METHODS = (DISPERSION_CURVE_INVERSION_METHODS,)
    GIVEN = frozenset({"position"})

    def transform(
        self, data: Sequence[DispersionCurves]
    ) -> list[DispersionCurves] | list[InversionResult | PetroModel]:
        self.validate_sequence(data, DispersionCurves)
        if self.method == "none":
            return list(data)
        algorithm = self.function()
        return [
            algorithm(
                dispersion_curves=curves.curves,
                position=curves.curves[0].acquisition.mid_position,
                **self.params,
            )
            for curves in data
        ]
