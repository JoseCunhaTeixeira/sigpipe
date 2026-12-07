from collections.abc import Sequence

from sigpipe.algorithms.dispersion.registry import DISPERSION_METHODS
from sigpipe.base.transformer import MethodTransformer
from sigpipe.objects.dispersion import DispersionImage
from sigpipe.objects.stream import Stream


class Dispersion(MethodTransformer[Stream, Stream | DispersionImage]):
    """Each stream's dispersion image by phase velocity ("phase"), or an image by group velocity
    for each of its traces ("group", FTAN)."""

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
