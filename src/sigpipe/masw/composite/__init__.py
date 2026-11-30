"""The composite dispersion image of each window position: the images of the windows of every
length on a ladder centred on it, blended frequency by frequency (blend), made for a whole line
in PAC's layout (run)."""

from .blend import ladder
from .run import (
    COMPOSITE_FILE,
    Composed,
    CompositeRules,
    LineComposite,
    RungBand,
    WindowComposite,
    compose_line,
)

__all__ = [
    "COMPOSITE_FILE",
    "Composed",
    "CompositeRules",
    "LineComposite",
    "RungBand",
    "WindowComposite",
    "compose_line",
    "ladder",
]
