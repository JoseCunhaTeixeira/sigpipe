from collections.abc import Sequence

from sigpipe.algorithms.picking.registry import (
    DISPERSION_PICKING_METHODS,
    STREAM_PICKING_METHODS,
)
from sigpipe.base.dispersion_image import DispersionImage
from sigpipe.base.stream import Stream
from sigpipe.base.transformer import MethodTransformer
from sigpipe.objects.dispersion import DispersionCurve, DispersionCurves


class Pick(MethodTransformer[Stream | DispersionImage, Stream | DispersionCurves]):
    """Arrivals picked on streams (each stream with its arrivals), or curves on dispersion
    images (each image's picked curves: an image where none is picked gives none, and so does
    "none")."""

    METHODS = (STREAM_PICKING_METHODS, DISPERSION_PICKING_METHODS)

    def transform(
        self, data: Sequence[Stream | DispersionImage]
    ) -> Sequence[Stream | DispersionCurves]:
        self.validate_sequence(data, Stream, DispersionImage)
        self.validate_homogeneous_sequence(data)
        streams = [one for one in data if isinstance(one, Stream)]
        if streams:
            if self.method == "none":
                return streams
            algorithm = self.function(STREAM_PICKING_METHODS)
            return [algorithm(stream, **self.params) for stream in streams]
        if self.method == "none":
            return []
        algorithm = self.function(DISPERSION_PICKING_METHODS)
        picked = [algorithm(image, **self.params) for image in data]
        return [
            DispersionCurves(curves=(curves,)) if isinstance(curves, DispersionCurve) else curves
            for curves in picked
            if curves is not None
        ]
