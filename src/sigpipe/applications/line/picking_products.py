"""The picked curves along a run's line: each mode's pseudo-section (PseudoSections,
sigpipe.applications.line.products), made of the curves its windows hold now, and its figures, saved at the
run's root."""

from pathlib import Path
from typing import ClassVar

import matplotlib.pyplot as plt
from pydantic import Field, field_validator

from sigpipe.algorithms.dispersion.sections import pseudo_section
from sigpipe.applications.line.folder import (
    LineProduct,
    Stage,
    product_inputs,
    window_folders,
    xmid_of,
)
from sigpipe.applications.line.picking import load_curves
from sigpipe.figures.dispersion import plot_pseudo_section
from sigpipe.figures.style import save_figure
from sigpipe.objects.dispersion.dispersion import mode_name, under_mode_names
from sigpipe.objects.dispersion.sections import PseudoSection


class PseudoSections(LineProduct):
    """Each mode's picked curves along the line (pseudo_section, over every window), under its
    name (mode_name), all of one wave: the modes picked in two windows or more."""

    FILE: ClassVar[str] = "DispersionPicking_PseudoSections_0000.hdf5"
    STAGE: ClassVar[Stage] = "picking"
    INPUTS: ClassVar[tuple[Stage, ...]] = ("picking",)

    sections: dict[str, PseudoSection] = Field(default_factory=dict)

    @field_validator("sections")
    @classmethod
    def _of_one_wave(cls, sections: dict[str, PseudoSection]) -> dict[str, PseudoSection]:
        under_mode_names("A line's pseudo-sections", sections)
        return sections


# The figures of the picked curves' pseudo-sections a run saves at its root, a mode's by
# frequency (<stem>_rayleigh_0.png) and by wavelength (<stem>_rayleigh_0_wavelength.png).
PICKS_FIGURE_STEM = "DispersionPicking_PseudoSection_0000"


def pseudo_sections(run_folder: Path) -> PseudoSections:
    """Run `run_folder`'s pseudo-sections, of the curves its windows hold now."""
    made_of = product_inputs(run_folder, PseudoSections)
    units = window_folders(run_folder)
    positions = [xmid_of(unit) for unit in units]
    picked = [load_curves(run_folder / unit) for unit in units]
    sections: dict[str, PseudoSection] = {}
    for mode in sorted({curve.mode for curves in picked for curve in curves}):
        curves = [next((one for one in curves if one.mode == mode), None) for curves in picked]
        if sum(curve is not None for curve in curves) >= 2:
            section = pseudo_section(positions, curves)
            sections[mode_name(section.wave_type, section.mode)] = section
    return PseudoSections(sections=sections, made_of=made_of)


def save_picks_figures(run_folder: Path, product: PseudoSections) -> tuple[Path, ...]:
    """The figures of `product`'s pseudo-sections (plot_pseudo_section), by frequency and by
    wavelength, at run folder `run_folder`'s root (PICKS_FIGURE_STEM), those from before removed.
    Their paths."""
    for path in run_folder.glob(f"{PICKS_FIGURE_STEM}_*.png"):
        path.unlink(missing_ok=True)
    saved: list[Path] = []
    for name, section in product.sections.items():
        for figure, suffix in zip(plot_pseudo_section(section), ("", "_wavelength"), strict=True):
            path = run_folder / f"{PICKS_FIGURE_STEM}_{name}{suffix}.png"
            save_figure(figure, path)
            plt.close(figure)
            saved.append(path)
    return tuple(saved)
