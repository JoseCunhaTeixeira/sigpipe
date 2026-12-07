from collections.abc import Sequence

from sigpipe.algorithms.segmentation.registry import SEGMENTATION_METHODS
from sigpipe.base.transformer import MethodTransformer
from sigpipe.objects.stream import Stream


class Slice(MethodTransformer[Stream, Stream]):
    """Each stream cut into segments."""

    METHODS = (SEGMENTATION_METHODS,)
    method: str = "slice"

    def transform(self, data: Sequence[Stream]) -> list[Stream]:
        self.validate_sequence(data, Stream)
        if self.method == "none":
            return list(data)
        algorithm = self.function()
        return [out for stream in data for out in algorithm(stream=stream, **self.params)]
