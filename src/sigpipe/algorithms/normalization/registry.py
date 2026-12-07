from collections.abc import Callable

from sigpipe.objects.stream import Stream

from .onebit import normalize_onebit

NORMALIZATION_METHODS: dict[str, Callable[..., Stream]] = {
    "onebit": normalize_onebit,
}
