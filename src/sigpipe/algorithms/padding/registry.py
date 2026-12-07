from collections.abc import Callable

from sigpipe.objects.stream import Stream

from .padding import pad

PADDING_METHODS: dict[str, Callable[..., Stream]] = {
    "zeros": pad,
}
