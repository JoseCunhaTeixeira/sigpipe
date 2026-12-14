"""A window's picked curves, in a run's layout: DispersionCurves_0000.json beside the window's
dispersion image, whose figure is redrawn with them. Whichever picker made it (a box, a lasso or
an automatic one), a curve replaces the window's curve of the same mode and keeps the others;
every curve of the image's wave and velocity type.

A run's mode 0 picked along its whole line together (automatic_picks, as every program picks it):
its windows' images labelled together (algorithms.dispersion.picking.line), the higher modes
labelled only to tell mode 0 apart, each window's mode 0 built from its labels and saved beside the
curves it keeps as they are, the labelling's anchors. A mode's points are resampled over wavelength
piece by piece, nothing drawn across a gap; each point's uncertainty is the Lorentzian of the
window that imaged it.

The picked curves along a run's line: each mode's pseudo-section (PseudoSections, one of the
line's products: products.py), made of the curves its windows hold now, and its figures, saved at the
run's root.
"""

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import ClassVar

import matplotlib.pyplot as plt
from pydantic import Field, field_validator

from sigpipe.algorithms.dispersion.picking.line import label_line, mode_curves, segments_of
from sigpipe.algorithms.dispersion.resolution import (
    longest_reached_wavelength,
    min_resolvable_wavelength,
)
from sigpipe.algorithms.dispersion.sections import pseudo_section
from sigpipe.algorithms.measures.curve import measure_curve
from sigpipe.applications.line.folder import (
    WINDOW_FILE,
    LineProduct,
    Stage,
    load_image,
    product_inputs,
    window_folders,
    xmid_of,
)
from sigpipe.applications.line.manifest import MANIFEST_FILE, RunManifest
from sigpipe.figures.dispersion import (
    plot_dispersion_image,
    plot_pseudo_section,
    plot_pseudo_section_by_wavelength,
)
from sigpipe.figures.style import save_figure
from sigpipe.objects.acquisition.profile import ProfileKind
from sigpipe.objects.acquisition.window import Window
from sigpipe.objects.dispersion.dispersion import (
    DispersionCurve,
    DispersionCurves,
    DispersionImage,
    mode_name,
    of_one_kind,
    under_mode_names,
)
from sigpipe.objects.dispersion.picking import (
    AnchorCurves,
    LineRules,
    Picking,
    Verdict,
    WindowLabels,
    WindowSegments,
)
from sigpipe.objects.dispersion.sections import PseudoSection
from sigpipe.objects.measures.limits import CurveLimits
from sigpipe.objects.measures.report import report_path

CURVES_FILE = "DispersionCurves_0000.json"
FIGURE_FILE = "DispersionImage_0000.png"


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
    picked = DispersionCurves(curves=tuple(curves)) if curves else None
    if picked is not None:
        picked.save(path)
    else:
        path.unlink(missing_ok=True)
    save_curve_report(folder, image, curves)
    figure = plot_dispersion_image(
        image,
        picked_curves=picked,
        # Where the checks' flags start: under min_wavelength_m the aliasing zone, over
        # max_wavelength_m beyond the window's reach.
        min_wavelength_m=min_resolvable_wavelength(image.acquisition),
        max_wavelength_m=longest_reached_wavelength(image.acquisition),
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
    """How far window folder `folder`'s nearest shot is from its receivers (nearest_offset_m),
    what its curve's longest wavelengths are read against; None without its window's file, or
    on a passive line (as its run's record says), whose records hold no shot."""
    window = folder / WINDOW_FILE
    if not window.exists():
        return None
    run = folder.parent / MANIFEST_FILE
    if run.exists() and RunManifest.load(run).profile.kind == ProfileKind.PASSIVE:
        return None
    return Window.load(window).nearest_offset_m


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


def anchor_curves(folder: Path, modes: Collection[int]) -> AnchorCurves:
    """The curves of `modes` in window folder `folder`, by mode number, as the labelling's
    anchors."""
    return {
        curve.mode: (curve.frequencies_hz, curve.velocities_m_per_s)
        for curve in load_curves(folder)
        if curve.mode in modes
    }


def label_run(
    folders: Sequence[Path],
    rules: LineRules,
    anchors: Mapping[str, AnchorCurves] | None = None,
    verdicts: Mapping[str, Sequence[Verdict]] | None = None,
) -> dict[str, WindowLabels]:
    """The labels of the windows in `folders` (in their order along the line), by folder name,
    labelled together: each one's `anchors` (by folder name; none without), and a review's
    `verdicts` on its pieces (by folder name)."""
    windows: list[WindowSegments] = []
    for folder in folders:
        windows.append(
            WindowSegments(
                xmid_m=xmid_of(folder.name),
                segments=tuple(segments_of(load_image(folder), rules)),
                anchors=(anchors or {}).get(folder.name, {}),
                verdicts=tuple((verdicts or {}).get(folder.name, ())),
            )
        )
    labelled = label_line(windows, rules)
    return {folder.name: one for folder, one in zip(folders, labelled, strict=True)}


def automatic_picks(
    folders: Sequence[Path],
    anchors: Mapping[str, AnchorCurves] | None = None,
    windows: Collection[str] | None = None,
    rules: LineRules | None = None,
) -> dict[str, tuple[WindowLabels, list[DispersionCurve]]]:
    """A run's automatic picks, as every program picks them: the windows in `folders` (each
    holding its image, in their order along the line) labelled together by `rules` (None:
    LineRules' defaults), each one's `anchors` (by folder name; none without), and the mode 0
    curve of those named in `windows` (None: every one) made from their labels at Picking's
    wavelength step. The higher modes' labels tell mode 0 apart but are too often on another
    mode to be picked (mode 1 in most windows naming it, on synthetic lines): their curves are
    not made (mode_curves makes them from the labels). Each one's labels and curves (mode 0's,
    or none), by folder name; nothing saved (save_modes saves what a caller keeps)."""
    labels = label_run(folders, rules or LineRules(), anchors)
    wavelength_step_m = Picking().wavelength_step_m
    return {
        folder.name: (
            labels[folder.name],
            [
                curve
                for curve in mode_curves(load_image(folder), labels[folder.name], wavelength_step_m)
                if curve.mode == 0
            ],
        )
        for folder in folders
        if windows is None or folder.name in windows
    }


def save_modes(
    folder: Path, curves: Sequence[DispersionCurve], kept_modes: Collection[int]
) -> list[int]:
    """`curves` saved as window folder `folder`'s curves, in place of those it holds but its
    curves of `kept_modes`, kept as they are (a curve of `curves` of one of those modes left out).
    The modes saved."""
    image = load_image(folder)
    kept = [curve for curve in load_curves(folder) if curve.mode in kept_modes]
    made = [curve for curve in curves if curve.mode not in kept_modes]
    save_curves(folder, image, (*kept, *made))
    return [curve.mode for curve in made]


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
    positions_m = [xmid_of(unit) for unit in units]
    picked = [load_curves(run_folder / unit) for unit in units]
    sections: dict[str, PseudoSection] = {}
    for mode in sorted({curve.mode for curves in picked for curve in curves}):
        curves = [next((one for one in curves if one.mode == mode), None) for curves in picked]
        if sum(curve is not None for curve in curves) >= 2:
            section = pseudo_section(positions_m, curves)
            sections[mode_name(section.wave_type, section.mode)] = section
    return PseudoSections(sections=sections, made_of=made_of)


def save_picks_figures(run_folder: Path, product: PseudoSections) -> tuple[Path, ...]:
    """The figures of `product`'s pseudo-sections, by frequency (plot_pseudo_section) and by
    wavelength (plot_pseudo_section_by_wavelength), at run folder `run_folder`'s root
    (PICKS_FIGURE_STEM), those from before removed. Their paths."""
    for path in run_folder.glob(f"{PICKS_FIGURE_STEM}_*.png"):
        path.unlink(missing_ok=True)
    saved: list[Path] = []
    for name, section in product.sections.items():
        for plot, suffix in (
            (plot_pseudo_section, ""),
            (plot_pseudo_section_by_wavelength, "_wavelength"),
        ):
            figure = plot(section)
            path = run_folder / f"{PICKS_FIGURE_STEM}_{name}{suffix}.png"
            save_figure(figure, path)
            plt.close(figure)
            saved.append(path)
    return tuple(saved)
