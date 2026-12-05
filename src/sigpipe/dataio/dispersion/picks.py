"""A window's picked curves, in a run's layout: DispersionCurves_0000.csv beside the window's
dispersion image, whose figure is redrawn with them. Whoever picks (by hand, a lasso or a box,
or an automatic picker), a curve replaces the window's curve of the same mode and keeps the
others."""

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt

from sigpipe.algorithms.picking.dispersion.curve import (
    longest_reached_wavelength,
    min_resolvable_wavelength,
)
from sigpipe.base.dispersion_curve import (
    DispersionCurve,
    DispersionCurvesImage,
    Mode,
    pseudo_section,
)
from sigpipe.base.dispersion_image import DispersionImage
from sigpipe.dataio.dispersion.loading import load_dispersion_curves
from sigpipe.dataio.dispersion.plotting import plot_dispersion_image
from sigpipe.dataio.dispersion.saving import save_dispersion_curves
from sigpipe.dataio.plot_config import save_figure
from sigpipe.dataio.section_plotting import SectionPanel, plot_sections

CURVES_FILE = "DispersionCurves_0000.csv"
FIGURE_FILE = "DispersionImage_0000.png"
# The picked curves' pseudo-sections a run saves at its root, a mode's by frequency
# (<stem>_<label>.png) and by wavelength (<stem>_<label>_wavelength.png), as Visualization's
# dispersion tab draws them.
PICKS_FIGURE_STEM = "DispersionPicking_PseudoSection_0000"


def load_curves(folder: Path) -> DispersionCurvesImage | None:
    """The curves picked in window folder `folder`; None when it has none."""
    path = folder / CURVES_FILE
    if not path.exists():
        return None
    curves = tuple(load_dispersion_curves([path])[0])
    return DispersionCurvesImage(dispersion_curves=curves) if curves else None


def save_curves(folder: Path, image: DispersionImage, curves: DispersionCurvesImage | None) -> None:
    """`curves` saved as the picks of window folder `folder` (None: the file removed), and the
    window's figure of `image` redrawn with them."""
    path = folder / CURVES_FILE
    if curves:
        save_dispersion_curves(curves, path=path)
    else:
        path.unlink(missing_ok=True)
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


def save_picks_figures(
    run_folder: Path, units: Sequence[str], modes: Sequence[Mode] | None = None
) -> tuple[Path, ...]:
    """The pseudo-section of each mode's curves picked in the window folders of `units` (`modes`,
    by default every mode picked), as Visualization's dispersion tab draws them (cividis), by
    frequency and by wavelength (downward), at run folder `run_folder`'s root (PICKS_FIGURE_STEM);
    a mode picked in fewer than two windows has none (its figures from before removed). The
    figures' paths."""
    positions = [float(unit.removeprefix("xmid_")) for unit in units]
    picked = [load_curves(run_folder / unit) or () for unit in units]
    found = sorted(
        {curve.mode for curves in picked for curve in curves},  # pyright: ignore[reportUnhashable]
        key=lambda one: one.number,
    )
    saved: list[Path] = []
    for mode in modes if modes is not None else found:
        curves = [next((one for one in curves if one.mode == mode), None) for curves in picked]
        stem = f"{PICKS_FIGURE_STEM}_{mode.label}"
        if sum(curve is not None for curve in curves) < 2:
            for suffix in ("", "_wavelength"):
                (run_folder / f"{stem}{suffix}.png").unlink(missing_ok=True)
            continue
        section = pseudo_section(positions, curves)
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
        for suffix, label, downward, ys, values in views:
            panel = SectionPanel(
                positions=section.positions,
                ys=ys,
                values=values,
                label="Phase velocity [m/s]",
                cmap="cividis",
            )
            figure = plot_sections([panel], label, downward)
            path = run_folder / f"{stem}{suffix}.png"
            save_figure(figure, path)
            plt.close(figure)
            saved.append(path)
    return tuple(saved)
