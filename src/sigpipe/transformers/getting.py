from collections.abc import Sequence

from sigpipe.base.arrivals import TraceArrivals
from sigpipe.base.stream import Stream
from sigpipe.base.transformer import Transformer


class GetArrivals(Transformer[Stream, tuple[TraceArrivals, ...]]):
    """
    Get arrivals from Streams transformer.
    """

    def transform(self, data: Sequence[Stream]) -> list[tuple[TraceArrivals, ...]]:

        self.validate_sequence(data, Stream)

        return [stream.arrivals for stream in data if stream.arrivals is not None]
