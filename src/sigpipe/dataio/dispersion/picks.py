"""A window's picked curves, in a run's layout: DispersionCurves_0000.csv beside the window's
dispersion image, whose figure is redrawn with them. Whoever picks (by hand, a lasso or a box,
or an automatic picker), a curve replaces the window's curve of the same mode and keeps the
others. Along the line, each mode's pseudo-section (PseudoSections), a product of the run."""

from pathlib import Path
from typing import ClassVar

import matplotlib.pyplot as plt
from pydantic import Field

from sigpipe.algorithms.picking.dispersion.curve import (
    longest_reached_wavelength,
    min_resolvable_wavelength,
)
from sigpipe.algorithms.quality.curve import CurveLimits, measure_curve, pick_of
from sigpipe.base.dispersion_curve import (
    DispersionCurve,
    DispersionCurvesImage,
    Mode,
    PseudoSection,
    pseudo_section,
)
from sigpipe.base.dispersion_image import DispersionImage
from sigpipe.base.profile import ProfileKind
from sigpipe.base.window import MASWWindow, nearest_offset
from sigpipe.dataio.dispersion.loading import load_dispersion_curves
from sigpipe.dataio.dispersion.plotting import plot_dispersion_image
from sigpipe.dataio.dispersion.saving import save_dispersion_curves
from sigpipe.dataio.plot_config import save_figure
from sigpipe.dataio.run.finding import WINDOW_FILE, window_folders, xmid_of
from sigpipe.dataio.run.history import Stage
from sigpipe.dataio.run.models import RunManifest
from sigpipe.dataio.run.products import LineProduct, product_inputs
from sigpipe.dataio.run.reports import report_path, save_report
from sigpipe.dataio.section_plotting import SectionPanel, plot_sections

CURVES_FILE = "DispersionCurves_0000.csv"
FIGURE_FILE = "DispersionImage_0000.png"
# The figures of the picked curves' pseudo-sections a run saves at its root, a mode's by
# frequency (<stem>_<label>.png) and by wavelength (<stem>_<label>_wavelength.png), as
# Visualization's dispersion tab draws them.
PICKS_FIGURE_STEM = "DispersionPicking_PseudoSection_0000"


class PseudoSections(LineProduct):
    """Each mode's picked curves along the line (pseudo_section, over every window), by label:
    the modes picked in two windows or more."""

    FILE: ClassVar[str] = "DispersionPicking_PseudoSections_0000.json"
    STAGE: ClassVar[Stage] = "picking"
    INPUTS: ClassVar[tuple[Stage, ...]] = ("picking",)

    sections: dict[str, PseudoSection] = Field(default_factory=dict)


def load_curves(folder: Path) -> DispersionCurvesImage | None:
    """The curves picked in window folder `folder`; None when it has none."""
    path = folder / CURVES_FILE
    if not path.exists():
        return None
    curves = tuple(load_dispersion_curves([path])[0])
    return DispersionCurvesImage(dispersion_curves=curves) if curves else None


def save_curves(folder: Path, image: DispersionImage, curves: DispersionCurvesImage | None) -> None:
    """`curves` saved as the picks of window folder `folder` (None: the file removed), their
    report beside them, of the curves as saved (save_curve_report: their file keeps six
    decimals), and the window's figure of `image` redrawn with them."""
    path = folder / CURVES_FILE
    if curves:
        save_dispersion_curves(curves, path=path)
    else:
        path.unlink(missing_ok=True)
    save_curve_report(folder, image, load_curves(folder))
    figure = plot_dispersion_image(
        image,
        picked_curves=curves,
        # Where the checks' flags start: under lbmin the aliasing zone, over lbmax beyond the
        # window's reach.
        lbmin=min_resolvable_wavelength(image.acquisition),
        lbmax=longest_reached_wavelength(image.acquisition),
        normalize=True,
        show_errorbars=True,
    )
    save_figure(figure, folder / FIGURE_FILE)
    plt.close(figure)


def save_curve_report(
    folder: Path, image: DispersionImage, curves: DispersionCurvesImage | None
) -> None:
    """The M0 of `curves`, window folder `folder`'s picks, measured on its image `image`, its
    longest wavelengths against its window's near field: its report beside them; none without
    an M0."""
    path = folder / CURVES_FILE
    m0 = next((curve for curve in curves or () if curve.mode.number == 0), None)
    if m0 is None:
        report_path(path).unlink(missing_ok=True)
        return
    save_report(path, measure_curve(image, pick_of(m0, image), CurveLimits(), near_field(folder)))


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
    return nearest_offset(MASWWindow.model_validate_json(window.read_text(encoding="utf-8")))


def save_pick(folder: Path, image: DispersionImage, curve: DispersionCurve) -> bool:
    """`curve` saved in window folder `folder` in place of its curve of the same mode, the
    others kept, and the figure redrawn. Returns whether it replaced a curve."""
    saved = load_curves(folder)
    others = [one for one in saved or () if one.mode != curve.mode]
    save_curves(folder, image, DispersionCurvesImage(dispersion_curves=(*others, curve)))
    return saved is not None and len(others) < len(saved.dispersion_curves)


def remove_pick(folder: Path, image: DispersionImage, mode: Mode) -> DispersionCurvesImage | None:
    """The curve of `mode` removed from the picks of window folder `folder`, and the figure
    redrawn. Returns the curves left; raises ValueError when the window has no such curve."""
    saved = load_curves(folder)
    remaining = tuple(one for one in saved or () if one.mode != mode)
    if saved is None or len(remaining) == len(saved.dispersion_curves):
        raise ValueError(f"No curve labelled '{mode.label}' in {folder.name}")
    left = DispersionCurvesImage(dispersion_curves=remaining) if remaining else None
    save_curves(folder, image, left)
    return left


def pseudo_sections(run_folder: Path) -> PseudoSections:
    """Run `run_folder`'s pseudo-sections, of the curves its windows hold now."""
    made_of = product_inputs(run_folder, PseudoSections)
    units = window_folders(run_folder)
    positions = [xmid_of(unit) for unit in units]
    picked = [load_curves(run_folder / unit) or () for unit in units]
    found = sorted(
        {curve.mode for curves in picked for curve in curves},  # pyright: ignore[reportUnhashable]
        key=lambda one: one.number,
    )
    sections: dict[str, PseudoSection] = {}
    for mode in found:
        curves = [next((one for one in curves if one.mode == mode), None) for curves in picked]
        if sum(curve is not None for curve in curves) >= 2:
            sections[mode.label] = pseudo_section(positions, curves)
    return PseudoSections(sections=sections, made_of=made_of)


def save_picks_figures(run_folder: Path, product: PseudoSections) -> tuple[Path, ...]:
    """The figures of `product`'s pseudo-sections, as Visualization's dispersion tab draws them
    (cividis), by frequency and by wavelength (downward), at run folder `run_folder`'s root
    (PICKS_FIGURE_STEM), those from before removed. Their paths."""
    for path in run_folder.glob(f"{PICKS_FIGURE_STEM}_*.png"):
        path.unlink(missing_ok=True)
    saved: list[Path] = []
    for label, section in product.sections.items():
        views = (
            ("", "Frequency [Hz]", False, section.fs_grid, section.velocities_by_frequency),
            (
                "_wavelength",
                "Wavelength [m]",
                True,
                section.lambdas_grid,
                section.velocities_by_wavelength,
            ),
        )
        for suffix, axis, downward, ys, values in views:
            panel = SectionPanel(
                positions=section.positions,
                ys=ys,
                values=values,
                label="Phase velocity [m/s]",
                cmap="cividis",
            )
            figure = plot_sections([panel], axis, downward)
            path = run_folder / f"{PICKS_FIGURE_STEM}_{label}{suffix}.png"
            save_figure(figure, path)
            plt.close(figure)
            saved.append(path)
    return tuple(saved)
