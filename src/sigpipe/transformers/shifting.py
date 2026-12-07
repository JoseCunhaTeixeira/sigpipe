from collections.abc import Sequence

from sigpipe.algorithms.shifting.registry import SHIFTING_METHODS
from sigpipe.base.transformer import MethodTransformer
from sigpipe.objects.stream import Stream


class Shift(MethodTransformer[Stream, Stream]):
    """Each stream's time origin moved."""

    METHODS = (SHIFTING_METHODS,)
    method: str = "shift"

    def transform(self, data: Sequence[Stream]) -> list[Stream]:
        self.validate_sequence(data, Stream)
        if self.method == "none":
            return list(data)
        algorithm = self.function()
        return [algorithm(stream=stream, **self.params) for stream in data]
