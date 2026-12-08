"""The picked curves along a run's line: each mode's pseudo-section (PseudoSections,
sigpipe.objects.products), made of the curves its windows hold now, and its figures, saved at the
run's root."""

from pathlib import Path

import matplotlib.pyplot as plt

from sigpipe.objects.dispersion import PseudoSection, mode_name, pseudo_section
from sigpipe.objects.products import PseudoSections
from sigpipe.pipelines.figures.sections import SectionPanel, plot_sections
from sigpipe.pipelines.figures.style import save_figure
from sigpipe.pipelines.line.folder import product_inputs, window_folders, xmid_of
from sigpipe.pipelines.line.picking import load_curves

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
    """The figures of `product`'s pseudo-sections (cividis), by frequency and by wavelength
    (downward), at run folder `run_folder`'s root (PICKS_FIGURE_STEM), those from before removed.
    Their paths."""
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
        for suffix, axis, downward, y_values, values in views:
            panel = SectionPanel(
                positions=section.positions,
                y_values=y_values,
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
