from collections.abc import Sequence
from typing import cast

from sigpipe.algorithms.stacking.registry import (
    DISPERSION_IMAGE_STACKING_METHODS,
    STREAM_STACKING_METHODS,
)
from sigpipe.base.dispersion_image import DispersionImage
from sigpipe.base.stream import Stream
from sigpipe.base.transformer import MethodTransformer


class Stack[T: (Stream, DispersionImage)](MethodTransformer[T, T]):
    """Streams, or dispersion images, stacked into one."""

    METHODS = (STREAM_STACKING_METHODS, DISPERSION_IMAGE_STACKING_METHODS)

    def transform(self, data: Sequence[T]) -> list[T]:
        self.validate_homogeneous_sequence(data)
        if self.method == "none":
            return list(data)
        if isinstance(data[0], Stream):
            return cast(list[T], [self.function(STREAM_STACKING_METHODS)(data, **self.params)])
        if isinstance(data[0], DispersionImage):
            algorithm = self.function(DISPERSION_IMAGE_STACKING_METHODS)
            return cast(list[T], [algorithm(data, **self.params)])
        raise TypeError(f"No stacking handler for {type(data[0]).__name__}")
