from collections.abc import Sequence

from sigpipe.algorithms.registries import MUTING_METHODS
from sigpipe.base.transformer import MethodTransformer
from sigpipe.objects.stream import Stream


class Mute(MethodTransformer[Stream, Stream]):
    """Each stream muted outside a time window or a velocity cone."""

    METHODS = (MUTING_METHODS,)
    method: str = "mute"

    def transform(self, data: Sequence[Stream]) -> list[Stream]:
        self.validate_sequence(data, Stream)
        if self.method == "none":
            return list(data)
        algorithm = self.function()
        return [algorithm(stream=stream, **self.params) for stream in data]
