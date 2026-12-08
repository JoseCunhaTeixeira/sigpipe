"""A window's picked curves, in a run's layout: DispersionCurves_0000.json beside the window's
dispersion image, whose figure is redrawn with them. Whoever picks (by hand, a lasso or a box,
or an automatic picker), a curve replaces the window's curve of the same mode and keeps the
others; every curve of the image's wave and velocity type. Along the line, each mode's
pseudo-section (PseudoSections), a product of the run."""

from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar

import matplotlib.pyplot as plt
from pydantic import Field, field_validator

from sigpipe.algorithms.measures.curve import measure_curve
from sigpipe.algorithms.resolution import longest_reached_wavelength, min_resolvable_wavelength
from sigpipe.dataio.run.history import Stage
from sigpipe.dataio.run.products import LineProduct, product_inputs
from sigpipe.dataio.run.reports import report_path
from sigpipe.objects.dispersion import (
    DispersionCurve,
    DispersionCurves,
    DispersionImage,
    PseudoSection,
    mode_name,
    of_one_kind,
    pseudo_section,
    under_mode_names,
)
from sigpipe.objects.limits import CurveLimits
from sigpipe.objects.profile import ProfileKind
from sigpipe.objects.window import Window
from sigpipe.pipelines.figures.dispersion import plot_dispersion_image
from sigpipe.pipelines.figures.sections import SectionPanel, plot_sections
from sigpipe.pipelines.figures.style import save_figure
from sigpipe.pipelines.line.folder import WINDOW_FILE, window_folders, xmid_of
from sigpipe.pipelines.line.manifest import RunManifest

CURVES_FILE = "DispersionCurves_0000.json"
FIGURE_FILE = "DispersionImage_0000.png"
# The figures of the picked curves' pseudo-sections a run saves at its root, a mode's by
# frequency (<stem>_rayleigh_0.png) and by wavelength (<stem>_rayleigh_0_wavelength.png), as
# Visualization's dispersion tab draws them.
PICKS_FIGURE_STEM = "DispersionPicking_PseudoSection_0000"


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


def load_curves(folder: Path) -> tuple[DispersionCurve, ...]:
    """The curves picked in window folder `folder`, in their modes' order; none when it has none
    (a window of a run from before holds its picks in a CSV, read as none until the run is
    converted)."""
    path = folder / CURVES_FILE
    return DispersionCurves.load(path).curves if path.exists() else ()


def load_mode_0(folder: Path) -> DispersionCurve:
    """The curve of mode 0 picked in window folder `folder`; ValueError when none is."""
    curve = next((one for one in load_curves(folder) if one.mode == 0), None)
    if curve is None:
        raise ValueError(f"No curve of mode 0 picked in {folder.name}")
    return curve


def save_curves(folder: Path, image: DispersionImage, curves: Sequence[DispersionCurve]) -> None:
    """`curves`, a curve a mode, saved as the picks of window folder `folder` (none: the file
    removed), their report beside them (save_curve_report), and the window's figure of `image`
    redrawn with them. ValueError, nothing written, for a curve of another wave or velocity type
    than the image's."""
    of_one_kind("A window's image and its curves", (image, *curves))
    path = folder / CURVES_FILE
    if curves:
        DispersionCurves(curves=tuple(curves)).save(path)
    else:
        path.unlink(missing_ok=True)
    save_curve_report(folder, image, curves)
    figure = plot_dispersion_image(
        image,
        picked_curves=curves,
        # Where the checks' flags start: under min_wavelength the aliasing zone, over
        # max_wavelength beyond the window's reach.
        min_wavelength=min_resolvable_wavelength(image.acquisition),
        max_wavelength=longest_reached_wavelength(image.acquisition),
        normalize=True,
        show_errorbars=True,
    )
    save_figure(figure, folder / FIGURE_FILE)
    plt.close(figure)


def save_curve_report(
    folder: Path, image: DispersionImage, curves: Sequence[DispersionCurve]
) -> None:
    """The mode 0 of `curves`, window folder `folder`'s picks, measured on its image `image`, its
    longest wavelengths against its window's near field: its report beside them; none without
    a mode 0."""
    path = folder / CURVES_FILE
    mode_0 = next((curve for curve in curves if curve.mode == 0), None)
    if mode_0 is None:
        report_path(path).unlink(missing_ok=True)
        return
    measure_curve(image, mode_0, CurveLimits(), near_field(folder)).save(report_path(path))


def near_field(folder: Path) -> float | None:
    """How far window folder `folder`'s nearest shot is from its receivers (nearest_offset),
    what its curve's longest wavelengths are read against; None without its window's file, or
    on a passive line (as its run's record says), whose records hold no shot."""
    window = folder / WINDOW_FILE
    if not window.exists():
        return None
    run = folder.parent / "run.json"
    if run.exists():
        manifest = RunManifest.model_validate_json(run.read_text(encoding="utf-8"))
        if manifest.profile.kind == ProfileKind.PASSIVE:
            return None
    return Window.load(window).nearest_offset


def save_pick(folder: Path, image: DispersionImage, curve: DispersionCurve) -> bool:
    """`curve` saved in window folder `folder` in place of its curve of the same mode, the
    others kept, and the figure redrawn. Returns whether it replaced a curve."""
    saved = load_curves(folder)
    others = [one for one in saved if one.mode != curve.mode]
    save_curves(folder, image, (*others, curve))
    return len(others) < len(saved)


def remove_pick(folder: Path, image: DispersionImage, mode: int) -> tuple[DispersionCurve, ...]:
    """The curve of mode `mode` removed from the picks of window folder `folder`, and the figure
    redrawn. Returns the curves left; raises ValueError when the window has no such curve."""
    saved = load_curves(folder)
    left = tuple(one for one in saved if one.mode != mode)
    if len(left) == len(saved):
        raise ValueError(f"No curve of {mode_name(image.wave_type, mode)} in {folder.name}")
    save_curves(folder, image, left)
    return left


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
    """The figures of `product`'s pseudo-sections, as Visualization's dispersion tab draws them
    (cividis), by frequency and by wavelength (downward), at run folder `run_folder`'s root
    (PICKS_FIGURE_STEM), those from before removed. Their paths."""
    for path in run_folder.glob(f"{PICKS_FIGURE_STEM}_*.png"):
        path.unlink(missing_ok=True)
    saved: list[Path] = []
    for name, section in product.sections.items():
        views = (
            (
                "",
                "Frequency [Hz]",
                False,
                section.frequencies,
                section.phase_velocities_by_frequency,
            ),
            (
                "_wavelength",
                "Wavelength [m]",
                True,
                section.wavelengths,
                section.phase_velocities_by_wavelength,
            ),
        )
        for suffix, axis, downward, ys, values in views:
            panel = SectionPanel(
                positions=section.positions,
                y_values=ys,
                values=values,
                label="Phase velocity [m/s]",
                colormap="cividis",
            )
            figure = plot_sections([panel], axis, downward)
            path = run_folder / f"{PICKS_FIGURE_STEM}_{name}{suffix}.png"
            save_figure(figure, path)
            plt.close(figure)
            saved.append(path)
    return tuple(saved)
