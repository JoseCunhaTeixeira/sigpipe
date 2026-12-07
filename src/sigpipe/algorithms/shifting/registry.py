from collections.abc import Callable

from sigpipe.objects.stream import Stream

from .shifting import shift

SHIFTING_METHODS: dict[str, Callable[..., Stream]] = {
    "shift": shift,
}
