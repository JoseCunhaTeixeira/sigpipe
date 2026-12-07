from collections.abc import Sequence
from typing import Literal

from sigpipe.algorithms.processing.flipping import FlipAxis
from sigpipe.base.transformer import Transformer
from sigpipe.objects.stream import Stream
from sigpipe.transformers.composites.virtual_source import seen_from_first_receiver
from sigpipe.transformers.correlation import Correlate
from sigpipe.transformers.flipping import Flip


class ActiveShotCorrelation(Transformer[Stream, Stream]):
    """Each shot's gather correlated on its receiver nearest the source, seen from the first
    receiver: a shot left of the line on its first receiver, one right of it on its last (then
    flipped). A shot inside the line gives nothing."""

    method: Literal["none", "cross"]

    def transform(self, data: Sequence[Stream]) -> list[Stream]:
        self.validate_sequence(data, Stream)
        if self.method == "none":
            return list(data)
        streams_out: list[Stream] = []
        for stream in data:
            source, receivers = stream.acquisition.source, stream.acquisition.receivers
            if source.x <= receivers[0].x:
                virtual_source_index = 0
            elif source.x >= receivers[-1].x:
                virtual_source_index = -1
            else:
                continue
            correlated = Correlate(
                method=self.method,
                params={"virtual_source_index": virtual_source_index, "part": "causal"},
            ).transform([stream])
            if virtual_source_index == -1:
                flip = Flip(params={"axis": FlipAxis.SPACE, "flip_acquisition": False})
                correlated = [seen_from_first_receiver(f) for f in flip.transform(correlated)]
            streams_out.extend(correlated)
        return streams_out
