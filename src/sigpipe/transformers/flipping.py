from collections.abc import Sequence

from sigpipe.algorithms.flipping.registry import FLIPPING_METHODS
from sigpipe.base.transformer import MethodTransformer
from sigpipe.objects.stream import Stream


class Flip(MethodTransformer[Stream, Stream]):
    """Each stream flipped, in space or time."""

    METHODS = (FLIPPING_METHODS,)
    method: str = "flip"

    def transform(self, data: Sequence[Stream]) -> list[Stream]:
        self.validate_sequence(data, Stream)
        if self.method == "none":
            return list(data)
        algorithm = self.function()
        return [algorithm(stream=stream, **self.params) for stream in data]
