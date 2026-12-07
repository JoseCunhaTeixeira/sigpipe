from collections.abc import Sequence

from sigpipe.algorithms.residual_phase.registry import RESIDUAL_PHASE_METHODS
from sigpipe.base.transformer import MethodTransformer
from sigpipe.objects.stream import Stream


class ArrivalResidualPhase(MethodTransformer[Stream, Stream]):
    """Each stream's phase residual to its arrivals."""

    METHODS = (RESIDUAL_PHASE_METHODS,)
    method: str = "arrival"

    def transform(self, data: Sequence[Stream]) -> list[Stream]:
        self.validate_sequence(data, Stream)
        if self.method == "none":
            return list(data)
        algorithm = self.function()
        return [algorithm(stream=stream, **self.params) for stream in data]
