"""The profile's products (sigpipe.applications.profile.products) in a run's folder: each made of
its windows' files (product_inputs: the files and their times), saved at the run's root by whoever
changes what it is made of (save_product, save_profile_products), and read while its windows hold
those files (load_product; saved_product reads it whatever they hold); their figures drawn from
them; those of a run from before them, by measure_run. What a run's windows changed since its
products were saved, unsaved says."""

import logging
import threading
from collections.abc import Iterable
from pathlib import Path

from sigpipe.algorithms.inversion.dispersion.petro.catalog import check_silex_model
from sigpipe.applications.profile.folder import (
    STAGE_FILES,
    ProfileProduct,
    product_inputs,
    window_files,
)
from sigpipe.applications.profile.inversion import (
    InversionComparisons,
    InversionSection,
    inversion_comparisons,
    inversion_section,
    save_comparisons,
    save_section,
)
from sigpipe.applications.profile.petro import (
    PetroComparison,
    PetroSections,
    petro_comparison,
    petro_sections,
    save_petro_comparison,
    save_petro_figures,
)
from sigpipe.applications.profile.picking import (
    PseudoSections,
    pseudo_sections,
    save_picks_figures,
)
from sigpipe.objects.inversion.silex import SilexCard

logger = logging.getLogger(__name__)

# One save of a profile at a time in a process, so the last saves what the windows hold when it
# starts; one drawing of its figures at a time, each drawing the products as saved when it starts.
_SAVING = threading.Lock()
_DRAWING = threading.Lock()

PRODUCTS: tuple[type[ProfileProduct], ...] = (
    PseudoSections,
    InversionSection,
    InversionComparisons,
    PetroSections,
    PetroComparison,
)


def save_product(run_folder: Path, product: ProfileProduct) -> Path:
    """`product` saved at run `run_folder`'s root, whole or not at all."""
    path = run_folder / type(product).FILE
    product.save(path)
    return path


def load_product[P: ProfileProduct](run_folder: Path, kind: type[P]) -> P | None:
    """Run `run_folder`'s `kind` as saved, while its windows hold the files it was made of;
    `kind()` when none is saved and no window holds a file of its STAGE (nothing to show); None
    otherwise: not saved since its windows changed, or not read (saved_product)."""
    if not (run_folder / kind.FILE).exists():
        return None if window_files(run_folder, STAGE_FILES[kind.STAGE]) else kind()
    product = saved_product(run_folder, kind)
    if product is None or product.made_of != product_inputs(run_folder, kind):
        return None
    return product


def saved_product[P: ProfileProduct](run_folder: Path, kind: type[P]) -> P | None:
    """Run `run_folder`'s `kind` as saved, its windows changed since or not; None when none is
    saved, or when saved in a form this sigpipe cannot read (logged), as one not saved."""
    path = run_folder / kind.FILE
    if not path.exists():
        return None
    try:
        return kind.load(path)
    except (OSError, ValueError) as error:
        logger.warning("%s cannot be read, read as not saved: %s", path, error)
        return None


def save_profile_products(
    run_folder: Path, silex_model_folder: Path | None = None
) -> tuple[type[ProfileProduct], ...]:
    """Each product of run `run_folder` whose windows changed since it was saved, or never saved,
    made again and saved; the Silex model's comparison with the model in folder `silex_model_folder`
    (ValueError, nothing saved, when it is refused: check_silex_model), else the one it was saved
    with, made again for another model too, and not saved without one. The kinds saved."""
    card = None if silex_model_folder is None else check_silex_model(silex_model_folder)
    with _SAVING:
        return _save_profile_products(run_folder, card)


def _save_profile_products(
    run_folder: Path, card: SilexCard | None
) -> tuple[type[ProfileProduct], ...]:
    builders = (
        (PseudoSections, pseudo_sections),
        (InversionSection, inversion_section),
        (InversionComparisons, inversion_comparisons),
        (PetroSections, petro_sections),
    )
    made: list[ProfileProduct] = [
        build(run_folder) for kind, build in builders if load_product(run_folder, kind) is None
    ]
    saved = _saved_card(run_folder)
    card = card or saved
    if card is not None and (
        saved is None
        or card.name != saved.name
        or load_product(run_folder, PetroComparison) is None
    ):
        made.append(petro_comparison(run_folder, card))
    for product in made:
        save_product(run_folder, product)
    return tuple(type(product) for product in made)


def save_profile_figures(run_folder: Path, kinds: Iterable[type[ProfileProduct]]) -> None:
    """The figures and files of each of `kinds`, drawn from its product as saved; one whose
    windows changed since left to whoever saves it again, one that fails logged and left out."""
    with _DRAWING:
        for kind in kinds:
            _draw(run_folder, kind)


def _draw(run_folder: Path, kind: type[ProfileProduct]) -> None:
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


def unsaved(run_folder: Path) -> tuple[type[ProfileProduct], ...]:
    """The products of run `run_folder` whose windows changed since they were saved, or never
    saved: what the Measure job saves (measure_run)."""
    return tuple(kind for kind in PRODUCTS if load_product(run_folder, kind) is None)


def _saved_card(run_folder: Path) -> SilexCard | None:
    """The Silex model's card of run `run_folder`'s comparison as saved, its windows changed since
    or not; None without one."""
    saved = saved_product(run_folder, PetroComparison)
    return None if saved is None else saved.card
