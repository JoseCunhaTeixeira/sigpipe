from collections.abc import Sequence

from sigpipe.base.transformer import Transformer
from sigpipe.objects.stream import Arrival, Stream


class GetArrivals(Transformer[Stream, tuple[tuple[Arrival, ...], ...]]):
    """
    Get arrivals from Streams transformer.
    """

    def transform(self, data: Sequence[Stream]) -> list[tuple[tuple[Arrival, ...], ...]]:

        self.validate_sequence(data, Stream)

        return [stream.arrivals for stream in data if stream.arrivals is not None]
