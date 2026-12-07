from collections.abc import Sequence

from sigpipe.algorithms.filtering.registry import FILTERING_METHODS
from sigpipe.base.transformer import MethodTransformer
from sigpipe.objects.stream import Stream


class Filter(MethodTransformer[Stream, Stream]):
    """Each stream filtered."""

    METHODS = (FILTERING_METHODS,)

    def transform(self, data: Sequence[Stream]) -> list[Stream]:
        self.validate_sequence(data, Stream)
        if self.method == "none":
            return list(data)
        algorithm = self.function()
        return [algorithm(stream=stream, **self.params) for stream in data]
