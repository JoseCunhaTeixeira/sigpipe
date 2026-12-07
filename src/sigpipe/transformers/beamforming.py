from collections.abc import Sequence

from sigpipe.algorithms.beamforming.registry import BEAMFORMING_METHODS
from sigpipe.base.beamforming import Beam
from sigpipe.base.transformer import MethodTransformer
from sigpipe.objects.stream import Stream


class Beamform(MethodTransformer[Stream, Stream | Beam]):
    """Each stream's beams (one or several)."""

    METHODS = (BEAMFORMING_METHODS,)

    def transform(self, data: Sequence[Stream]) -> list[Stream] | list[Beam]:
        self.validate_sequence(data, Stream)
        if self.method == "none":
            return list(data)
        algorithm = self.function()
        beams: list[Beam] = []
        for stream in data:
            made = algorithm(stream=stream, **self.params)
            if isinstance(made, Sequence):
                beams.extend(made)
            else:
                beams.append(made)
        return beams
