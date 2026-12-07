from collections.abc import Sequence

from sigpipe.algorithms.padding.registry import PADDING_METHODS
from sigpipe.base.transformer import MethodTransformer
from sigpipe.objects.stream import Stream


class Pad(MethodTransformer[Stream, Stream]):
    """Each stream padded in time."""

    METHODS = (PADDING_METHODS,)
    method: str = "zeros"

    def transform(self, data: Sequence[Stream]) -> list[Stream]:
        self.validate_sequence(data, Stream)
        if self.method == "none":
            return list(data)
        algorithm = self.function()
        return [algorithm(stream=stream, **self.params) for stream in data]
