from collections.abc import Sequence

from sigpipe.algorithms.correlation.registry import CORRELATION_METHODS
from sigpipe.base.transformer import MethodTransformer
from sigpipe.objects.stream import Stream


class Correlate(MethodTransformer[Stream, Stream]):
    """Each stream correlated on a virtual source: the gathers each gives."""

    METHODS = (CORRELATION_METHODS,)

    def transform(self, data: Sequence[Stream]) -> list[Stream]:
        self.validate_sequence(data, Stream)
        if self.method == "none":
            return list(data)
        algorithm = self.function()
        return [out for stream in data for out in algorithm(stream=stream, **self.params)]
