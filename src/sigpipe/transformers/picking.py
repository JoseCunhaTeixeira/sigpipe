from collections.abc import Sequence
from typing import cast

from sigpipe.algorithms.picking.registry import (
    DISPERSION_PICKING_METHODS,
    STREAM_PICKING_METHODS,
)
from sigpipe.base.dispersion_image import DispersionImage
from sigpipe.base.stream import Stream
from sigpipe.base.transformer import MethodTransformer


class Pick[T: (Stream, DispersionImage)](MethodTransformer[T, T]):
    """Arrivals picked on streams, or curves on dispersion images."""

    METHODS = (STREAM_PICKING_METHODS, DISPERSION_PICKING_METHODS)

    def transform(self, data: Sequence[T]) -> list[T]:
        self.validate_sequence(data, Stream, DispersionImage)
        if self.method == "none":
            return list(data)
        methods = (
            STREAM_PICKING_METHODS if isinstance(data[0], Stream) else DISPERSION_PICKING_METHODS
        )
        algorithm = self.function(methods)
        return cast(list[T], [algorithm(item, **self.params) for item in data])
