"""A window's picked curves, in a run's layout: DispersionCurves_0000.json beside the window's
dispersion image, whose figure is redrawn with them. Whichever picker made it (a box, a lasso or
an automatic one), a curve replaces the window's curve of the same mode and keeps the others;
every curve of the image's wave and velocity type.

A run's modes picked along its whole line together: its windows' images labelled together
(algorithms.dispersion.picking.line), each window's automatic curves built from its labels and saved beside
the curves it keeps as they are, the labelling's anchors. A mode's points are resampled over
wavelength piece by piece, nothing drawn across a gap; each point's uncertainty is the Lorentzian
of the window that imaged it. Along the line, each mode's pseudo-section: picking_products.py."""

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from sigpipe.algorithms.dispersion.picking.line import (
    AnchorCurves,
    Verdict,
    WindowLabels,
    WindowSegments,
    label_line,
    segments_of,
)
from sigpipe.algorithms.dispersion.resolution import (
    longest_reached_wavelength,
    min_resolvable_wavelength,
)
from sigpipe.algorithms.measures.curve import measure_curve
from sigpipe.applications.line.folder import MANIFEST_FILE, WINDOW_FILE, load_image, xmid_of
from sigpipe.applications.line.manifest import RunManifest
from sigpipe.figures.dispersion import plot_dispersion_image
from sigpipe.figures.style import save_figure
from sigpipe.objects.acquisition.profile import ProfileKind
from sigpipe.objects.acquisition.window import Window
from sigpipe.objects.dispersion.dispersion import (
    DispersionCurve,
    DispersionCurves,
    DispersionImage,
    WaveType,
    mode_name,
    of_one_kind,
)
from sigpipe.objects.dispersion.picking import LineRules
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
    run = folder.parent / MANIFEST_FILE
    if run.exists() and RunManifest.load(run).profile.kind == ProfileKind.PASSIVE:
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


def anchor_curves(folder: Path, modes: Collection[int]) -> AnchorCurves:
    """The curves of `modes` in window folder `folder`, by mode number, as the labelling's
    anchors."""
    return {
        curve.mode: (curve.frequencies, curve.velocities)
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
                xmid=xmid_of(folder.name),
                segments=tuple(segments_of(load_image(folder), rules)),
                anchors=(anchors or {}).get(folder.name, {}),
                verdicts=tuple((verdicts or {}).get(folder.name, ())),
            )
        )
    labelled = label_line(windows, rules)
    return {folder.name: one for folder, one in zip(folders, labelled, strict=True)}


def labels_said(labels: WindowLabels, *, wave_type: WaveType) -> dict[str, Any]:
    """What a window's labels say, as a record of its pick keeps them: each mode's band and its
    least margin (how much worse the best labelling giving one of its pieces another mode is), and
    the modes of its anchors."""
    modes: dict[str, Any] = {}
    for segment, label, margin in zip(labels.segments, labels.labels, labels.margins, strict=True):
        if label is None:
            continue
        said = modes.setdefault(
            mode_name(wave_type, label),
            {
                "min_frequency": float(segment.frequencies[0]),
                "max_frequency": float(segment.frequencies[-1]),
            },
        )
        said["min_frequency"] = round(min(said["min_frequency"], float(segment.frequencies[0])), 3)
        said["max_frequency"] = round(max(said["max_frequency"], float(segment.frequencies[-1])), 3)
        if margin is not None:
            said["margin"] = round(min(said.get("margin", margin), margin), 2)
    return {
        "modes": modes,
        "anchors": [mode_name(wave_type, mode) for mode in sorted(labels.anchors)],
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
