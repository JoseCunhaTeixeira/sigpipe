from collections.abc import Sequence

from sigpipe.algorithms.normalization.registry import NORMALIZATION_METHODS
from sigpipe.base.stream import Stream
from sigpipe.base.transformer import MethodTransformer


class Normalize(MethodTransformer[Stream, Stream]):
    """Each stream normalized in time."""

    METHODS = (NORMALIZATION_METHODS,)

    def transform(self, data: Sequence[Stream]) -> list[Stream]:
        self.validate_sequence(data, Stream)
        if self.method == "none":
            return list(data)
        algorithm = self.function()
        return [algorithm(stream=stream, **self.params) for stream in data]
