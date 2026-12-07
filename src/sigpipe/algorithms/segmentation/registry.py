from collections.abc import Callable

from sigpipe.objects.stream import Stream

from .slice import slice_segments

SEGMENTATION_METHODS: dict[str, Callable[..., list[Stream]]] = {
    "slice": slice_segments,
}
