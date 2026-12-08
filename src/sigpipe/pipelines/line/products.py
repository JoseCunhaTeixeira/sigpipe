"""The line's products (sigpipe.objects.products) saved again by whoever changes what they are
made of, and their figures drawn from them; those of a run from before them, by measure_run. What a
run's windows changed since its products were saved, unsaved says."""

import logging
import threading
from collections.abc import Iterable
from pathlib import Path

from sigpipe.dataio.dispersion.picks import pseudo_sections, save_picks_figures
from sigpipe.dataio.inversion.line import (
    inversion_comparisons,
    inversion_section,
    save_comparisons,
    save_section,
)
from sigpipe.dataio.petro_model.line import (
    petro_comparison,
    petro_sections,
    save_petro_comparison,
    save_petro_figures,
)
from sigpipe.dataio.run.products import load_product, save_product, saved_product
from sigpipe.objects.products import (
    InversionComparisons,
    InversionSection,
    LineProduct,
    PetroComparison,
    PetroSections,
    PseudoSections,
)

logger = logging.getLogger(__name__)

# One save of a line at a time in a process, so the last saves what the windows hold when it
# starts; one drawing of its figures at a time, each drawing the products as saved when it starts.
_SAVING = threading.Lock()
_DRAWING = threading.Lock()

PRODUCTS: tuple[type[LineProduct], ...] = (
    PseudoSections,
    InversionSection,
    InversionComparisons,
    PetroSections,
    PetroComparison,
)


def save_line(run_folder: Path, silex_model: str | None = None) -> tuple[type[LineProduct], ...]:
    """Each product of run `run_folder` whose windows changed since it was saved, or never saved,
    made again and saved; the Silex model's comparison with `silex_model`, else the one it was
    saved with, made again for another model too, and not saved without one. The kinds saved."""
    with _SAVING:
        return _save_line(run_folder, silex_model)


def _save_line(run_folder: Path, silex_model: str | None) -> tuple[type[LineProduct], ...]:
    builders = (
        (PseudoSections, pseudo_sections),
        (InversionSection, inversion_section),
        (InversionComparisons, inversion_comparisons),
        (PetroSections, petro_sections),
    )
    made: list[LineProduct] = [
        build(run_folder) for kind, build in builders if load_product(run_folder, kind) is None
    ]
    saved_model = _saved_model(run_folder)
    model = silex_model or saved_model
    if model is not None and (
        model != saved_model or load_product(run_folder, PetroComparison) is None
    ):
        made.append(petro_comparison(run_folder, model))
    for product in made:
        save_product(run_folder, product)
    return tuple(type(product) for product in made)


def save_line_figures(run_folder: Path, kinds: Iterable[type[LineProduct]]) -> None:
    """The figures and files of each of `kinds`, drawn from its product as saved; one whose
    windows changed since left to whoever saves it again, one that fails logged and left out."""
    with _DRAWING:
        for kind in kinds:
            _draw(run_folder, kind)


def _draw(run_folder: Path, kind: type[LineProduct]) -> None:
    try:
        match load_product(run_folder, kind):
            case None:
                return
            case PseudoSections() as product:
                save_picks_figures(run_folder, product)
            case InversionSection() as product:
                save_section(run_folder, product)
            case InversionComparisons() as product:
                save_comparisons(run_folder, product)
            case PetroSections() as product:
                save_petro_figures(run_folder, product)
            case PetroComparison() as product:
                save_petro_comparison(run_folder, product)
            case _:
                raise TypeError(f"No figures of {kind.__name__}")
    except Exception:
        logger.exception("The figures of %s of %s could not be drawn", kind.__name__, run_folder)


def unsaved(run_folder: Path) -> tuple[type[LineProduct], ...]:
    """The products of run `run_folder` whose windows changed since they were saved, or never
    saved: what the Measure job saves (measure_run)."""
    return tuple(kind for kind in PRODUCTS if load_product(run_folder, kind) is None)


def _saved_model(run_folder: Path) -> str | None:
    """The Silex model of run `run_folder`'s comparison as saved, its windows changed since or
    not; None without one."""
    saved = saved_product(run_folder, PetroComparison)
    return None if saved is None else saved.silex_model
