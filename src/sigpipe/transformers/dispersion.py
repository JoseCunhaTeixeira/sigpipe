from collections.abc import Sequence

from sigpipe.algorithms.dispersion.registry import DISPERSION_METHODS
from sigpipe.base.dispersion_image import DispersionImage
from sigpipe.base.stream import Stream
from sigpipe.base.transformer import MethodTransformer


class Dispersion(MethodTransformer[Stream, Stream | DispersionImage]):
    """Each stream's dispersion image (one or several)."""

    METHODS = (DISPERSION_METHODS,)

    def transform(self, data: Sequence[Stream]) -> list[Stream] | list[DispersionImage]:
        self.validate_sequence(data, Stream)
        if self.method == "none":
            return list(data)
        algorithm = self.function()
        images: list[DispersionImage] = []
        for stream in data:
            made = algorithm(stream=stream, **self.params)
            if isinstance(made, Sequence):
                images.extend(made)
            else:
                images.append(made)
        return images
