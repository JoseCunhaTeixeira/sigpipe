from collections.abc import Sequence

from sigpipe.algorithms.whitening.registry import WHITENING_METHODS
from sigpipe.base.transformer import MethodTransformer
from sigpipe.objects.stream import Stream


class Whiten(MethodTransformer[Stream, Stream]):
    """Each stream's spectrum whitened."""

    METHODS = (WHITENING_METHODS,)

    def transform(self, data: Sequence[Stream]) -> list[Stream]:
        self.validate_sequence(data, Stream)
        if self.method == "none":
            return list(data)
        algorithm = self.function()
        return [algorithm(stream=stream, **self.params) for stream in data]
