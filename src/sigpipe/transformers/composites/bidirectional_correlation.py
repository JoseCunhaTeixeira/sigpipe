from collections.abc import Sequence
from typing import Literal

from sigpipe.algorithms.processing.flipping import FlipAxis
from sigpipe.base.transformer import Transformer
from sigpipe.objects.stream import Stream
from sigpipe.transformers.composites.virtual_source import seen_from_first_receiver
from sigpipe.transformers.correlation import Correlate
from sigpipe.transformers.flipping import Flip


class BidirectionalCorrelate(Transformer[Stream, Stream]):
    """Each stream of a linear array correlated on its first receiver, then on its last (that
    one flipped, seen from the first receiver): both directions' gathers."""

    method: Literal["none", "cross"]

    def transform(self, data: Sequence[Stream]) -> list[Stream]:
        self.validate_sequence(data, Stream)
        if self.method == "none":
            return list(data)
        left = Correlate(method=self.method, params={"virtual_source_index": 0}).transform(data)
        right = Correlate(method=self.method, params={"virtual_source_index": -1}).transform(data)
        flip = Flip(params={"axis": FlipAxis.SPACE, "flip_acquisition": False})
        return [*left, *(seen_from_first_receiver(f) for f in flip.transform(right))]
