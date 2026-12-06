from collections.abc import Sequence

from sigpipe.algorithms.dispersion.registry import DISPERSION_METHODS
from sigpipe.base.stream import Stream
from sigpipe.base.transformer import MethodTransformer
from sigpipe.objects.dispersion import DispersionImage, GroupDispersionImage


class Dispersion(MethodTransformer[Stream, Stream | DispersionImage | GroupDispersionImage]):
    """Each stream's dispersion image by phase velocity ("phase"), or an image by group velocity
    for each of its traces ("group", FTAN)."""

    METHODS = (DISPERSION_METHODS,)

    def transform(
        self, data: Sequence[Stream]
    ) -> list[Stream] | list[DispersionImage | GroupDispersionImage]:
        self.validate_sequence(data, Stream)
        if self.method == "none":
            return list(data)
        algorithm = self.function()
        images: list[DispersionImage | GroupDispersionImage] = []
        for stream in data:
            made = algorithm(stream=stream, **self.params)
            if isinstance(made, Sequence):
                images.extend(made)
            else:
                images.append(made)
        return images
