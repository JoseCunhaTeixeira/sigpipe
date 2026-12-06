from collections.abc import Callable

from sigpipe.algorithms.dispersion.ftan import dispersion_ftan
from sigpipe.algorithms.dispersion.phase_shift import dispersion_phase_shift
from sigpipe.objects.dispersion import DispersionImage, GroupDispersionImage

# "phase" gives a window's image by phase velocity; "group" (FTAN) an image a trace by group
# velocity.
DISPERSION_METHODS: dict[str, Callable[..., DispersionImage | list[GroupDispersionImage]]] = {
    "group": dispersion_ftan,
    "phase": dispersion_phase_shift,
}
