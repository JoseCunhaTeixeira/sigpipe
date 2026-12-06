"""The line's petrophysical views and files, from its windows' petrophysical inversions: the
soils and their N values, the rock physics with depth (shear modulus and Vs), and the picked
curves against those the models give back. Builders take a run folder and window folders of it
(`units`); each needs two inverted windows, the least a section has, and returns None with
fewer. What the line shows of them, the run's products: its sections (PetroSections) and the
Silex model's coverage of its curves with their comparison (PetroComparison), each figure drawn
from them."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import ClassVar

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from pydantic import Field

from sigpipe.algorithms.inversion.rayleigh.petro.silex_catalog import (
    RangeGap,
    SilexCard,
    bundled_silex_model_dir,
    list_bundled_silex_models,
    load_silex_card,
    range_gaps,
)
from sigpipe.base.dispersion_curve import DispersionCurve, DispersionCurvesSection
from sigpipe.base.petro_model import PetroGrid, PetroModel, PetroModelsSection, SoilType
from sigpipe.dataio.inversion.line import (
    VIEW_NZ,
    WAVELENGTH_SUFFIX,
    ComparisonGrids,
    along_line,
    grids_of,
    rows_with_data,
    save_comparison_figures,
    smoothed,
    smoothed_categories,
    smoothed_name,
)
from sigpipe.dataio.petro_model.files import (
    QUANTITIES,
    Quantity,
    fundamental_curve,
    load_modeled_curve,
    load_petro_model,
    load_profile,
)
from sigpipe.dataio.plot_config import SOIL_TYPE_COLORS, n_value_colors, save_figure, soil_types_in
from sigpipe.dataio.run.finding import window_folders, window_length
from sigpipe.dataio.run.history import Stage
from sigpipe.dataio.run.products import LineProduct, product_inputs
from sigpipe.dataio.section_plotting import SectionPanel, categories, plot_sections
from sigpipe.objects.model import Array, Model

# The figures of the line a petrophysical run saves, as Visualization shows them: the views not
# smoothed laterally and by frequency; smoothed, "_lateralsmooth" before ".png"; by wavelength,
# "_wavelength".
SECTION_FIGURE = "PetroInversion_Section_0000.png"
SECTION_FILE = "PetroInversion_Section_0000.hdf5"
ROCK_PHYSICS_FIGURE = "PetroInversion_RockPhysicsSection_0000.png"
COMPARISON_STEM = "PetroInversion_PseudoSectionComparison_0000_M0"
# The rock physics' sampling step (petro.forward.rock_physics' default), the grid its sections
# share.
PROFILE_DZ = 0.01
# Smoothed along the line, a section's columns at least: a soil boundary deeper in a window than
# in the next runs straight between them, not in a window's two columns (and the rock physics as
# finely, beside it).
SMOOTHED_COLUMNS = 300


def petro_models(run_folder: Path, units: Sequence[str]) -> PetroModelsSection | None:
    """The petrophysical model of each window folder of `units` that holds one, sorted by
    position."""
    models = [found for unit in units if (found := load_petro_model(run_folder / unit)) is not None]
    if len(models) < 2:
        return None
    return PetroModelsSection(petro_models=tuple(sorted(models, key=lambda one: one.position.x)))


def petro_grid(
    section: PetroModelsSection, lateral_smoothing: bool = False, window_m: float | None = None
) -> PetroGrid:
    """`section` on a grid: one column per window, each from its ground down to its column's
    depth.

    Smoothed along the line (`lateral_smoothing`), as the velocity section is (inversion.section's
    `smoothed`, over a share of a window's length `window_m`): the N values and the water table's
    depth as Vs; the soils as categories (`smoothed_categories`: a boundary runs straight from a
    window to the next, a soil one window alone holds does not spread).
    """
    models: Sequence[PetroModel] = section.petro_models
    tops = [model.position.z for model in models]
    bottoms = [model.position.z - sum(model.thicknesses) for model in models]
    dz = min(min(model.thicknesses) for model in models) / 10
    nz = int(np.floor((max(tops) - min(bottoms)) / dz)) + 1
    elevations = (max(tops) - np.arange(nz, dtype=np.float32) * dz).astype(np.float32)
    stride = max(nz // VIEW_NZ, 1)
    kept = elevations[::stride]
    plain = PetroGrid(
        positions=np.array([model.position.x for model in models], dtype=np.float32),
        elevations=kept,
        soil_grid=np.array([model.sample_soil(kept) for model in models], dtype=object),
        n_grid=np.array([model.sample_N(kept) for model in models], dtype=np.float32),
        water_table_elevations=np.array(
            [model.position.z - model.water_table_depth for model in models], dtype=np.float32
        ),
    )
    if not lateral_smoothing:
        return plain
    xs = plain.positions
    frame = along_line(
        xs, np.array(tops), np.array(tops) - np.array(bottoms), kept, window_m, SMOOTHED_COLUMNS
    )
    # No soil (SoilType.NONE): -1.
    kinds = [soil for soil in SoilType if soil is not SoilType.NONE]
    labels = np.array(
        [
            [kinds.index(soil) if soil is not SoilType.NONE else -1 for soil in column]
            for column in plain.soil_grid
        ]
    )
    step = float(kept[0] - kept[1]) if kept.size > 1 else dz
    smoothed_labels = smoothed_categories(labels, xs, frame.positions, step, frame.empty)
    depths = np.array(tops) - plain.water_table_elevations
    water = frame.ground - smoothed(depths[:, None], xs, frame.positions, frame.window_m)[:, 0]
    n_grid = smoothed(plain.n_grid, xs, frame.positions, frame.window_m, frame.empty)
    # Its bottom smoothed is shallower than the deepest window's: the depths with data alone.
    filled = (np.asarray(smoothed_labels) >= 0) | np.isfinite(n_grid)
    rows = rows_with_data(np.where(filled, 1.0, np.nan))
    return PetroGrid(
        positions=frame.positions,
        elevations=kept[rows],
        soil_grid=np.array(
            [
                [kinds[k] if k >= 0 else SoilType.NONE for k in column[rows]]
                for column in smoothed_labels
            ],
            dtype=object,
        ),
        n_grid=n_grid[:, rows].astype(np.float32),
        water_table_elevations=water.astype(np.float32),
    )


def petro_figure(grid: PetroGrid) -> Figure:
    """The soils over the N values, as Visualization's petrophysical card draws them (the soils'
    own colours, N's categorical ones), the water table on both."""
    kinds = soil_types_in(grid.soil_grid.ravel())
    soils = np.array(
        [
            [kinds.index(SoilType(str(soil))) if str(soil) else np.nan for soil in column]
            for column in grid.soil_grid
        ],
        dtype=float,
    )
    soil_map, soil_norm, soil_ticks = categories(
        [str(kind) for kind in kinds], [SOIL_TYPE_COLORS[kind] for kind in kinds]
    )
    rounded = np.round(grid.n_grid)
    found = sorted({int(n) for n in rounded[np.isfinite(rounded)]})
    colours = n_value_colors(found)
    index = {n: i for i, n in enumerate(found)}
    # Each cell's category; float, empty cells NaN (vectorize would take the first cell's type).
    n_values = np.vectorize(
        lambda n: index.get(int(n), np.nan) if np.isfinite(n) else np.nan,  # pyright: ignore[reportUnknownLambdaType]
        otypes=[float],
    )(rounded)
    n_map, n_norm, n_ticks = categories([f"{n}" for n in found], [colours[n] for n in found])
    water = grid.water_table_elevations
    return plot_sections(
        [
            SectionPanel(
                positions=grid.positions,
                ys=grid.elevations,
                values=soils,
                label="Soil",
                cmap=soil_map,
                norm=soil_norm,
                ticks=soil_ticks,
                water_table=water,
            ),
            SectionPanel(
                positions=grid.positions,
                ys=grid.elevations,
                values=n_values,
                label="N",
                cmap=n_map,
                norm=n_norm,
                ticks=n_ticks,
                water_table=water,
            ),
        ]
    )


def save_petro_sections_file(run_folder: Path, units: Sequence[str]) -> Path | None:
    """The line's soils, N values and water table on the figure's grid, in one HDF5 file in
    `run_folder`, with the velocity section file's x and z."""
    section = petro_models(run_folder, units)
    if section is None:
        return None
    grid = section.to_grid(dz=0.01, dx=None)
    soils = np.array(  # pyright: ignore[reportUnknownVariableType]
        [[str(soil) for soil in row] for row in grid.soil_grid],
        dtype=h5py.string_dtype(),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
    )
    path = run_folder / SECTION_FILE
    with h5py.File(path, "w") as file:
        file.create_dataset("x", data=grid.positions)  # pyright: ignore[reportUnknownMemberType]
        file.create_dataset("z", data=grid.elevations)  # pyright: ignore[reportUnknownMemberType]
        file.create_dataset("soil", data=soils)  # pyright: ignore[reportUnknownMemberType]
        file.create_dataset("N", data=grid.n_grid)  # pyright: ignore[reportUnknownMemberType]
        file.create_dataset("water_table_elevation", data=grid.water_table_elevations)  # pyright: ignore[reportUnknownMemberType]
    return path


class RockPhysicsGrid(Model):
    """A rock-physics quantity along the line, in the section's units: one column per inverted
    window, at most VIEW_NZ elevations."""

    positions: Array
    elevations: Array
    values: Array


def rock_physics_grid(
    run_folder: Path,
    units: Sequence[str],
    quantity: Quantity,
    lateral_smoothing: bool = False,
    window_m: float | None = None,
) -> RockPhysicsGrid | None:
    """Each window's saved profile of `quantity`, interpolated within itself onto the line's
    elevations: shear modulus and Vs vary continuously with depth, within a soil layer too
    (saturation and effective pressure do). Smoothed along the line (`lateral_smoothing`) as the
    velocity section's Vs, over a share of a window's length `window_m`."""
    found = QUANTITIES[quantity]
    entries: list[tuple[float, float, np.ndarray, np.ndarray]] = []  # x, top, elevations, values
    for unit in units:
        model = load_petro_model(run_folder / unit)
        profile = None if model is None else load_profile(run_folder / unit, quantity)
        if model is None or profile is None:
            continue
        entries.append((model.position.x, model.position.z, *profile))
    if len(entries) < 2:
        return None
    entries.sort(key=lambda entry: entry[0])

    top = max(entry[1] for entry in entries)
    bottom = min(float(entry[2][-1]) for entry in entries)
    nz = int(np.floor((top - bottom) / PROFILE_DZ)) + 1
    elevations = (top - np.arange(nz, dtype=np.float32) * PROFILE_DZ).astype(np.float32)
    values = np.full((len(entries), nz), np.nan, dtype=np.float32)
    for i, (_x, _top, profile_elevations, profile_values) in enumerate(entries):
        # Saved deepest last; np.interp takes its points in ascending order.
        ascending = profile_elevations[::-1]
        inside = (elevations >= ascending[0]) & (elevations <= ascending[-1])
        values[i, inside] = np.interp(
            elevations[inside], ascending, profile_values[::-1] * found.scale
        )
    stride = max(nz // VIEW_NZ, 1)
    plain = RockPhysicsGrid(
        positions=np.array([entry[0] for entry in entries], dtype=np.float32),
        elevations=elevations[::stride],
        values=values[:, ::stride],
    )
    if not lateral_smoothing:
        return plain
    tops = np.array([entry[1] for entry in entries])
    reach = tops - np.array([float(entry[2][-1]) for entry in entries])
    frame = along_line(plain.positions, tops, reach, plain.elevations, window_m, SMOOTHED_COLUMNS)
    values = smoothed(plain.values, plain.positions, frame.positions, frame.window_m, frame.empty)
    # Its bottom smoothed is shallower than the deepest window's: the depths with data alone.
    rows = rows_with_data(values)
    return RockPhysicsGrid(
        positions=frame.positions,
        elevations=plain.elevations[rows],
        values=values[:, rows].astype(np.float32),
    )


def rock_physics_figure(grids: Mapping[Quantity, RockPhysicsGrid]) -> Figure:
    """`grids` stacked, as Visualization's card draws them: each quantity's label and colours."""
    return plot_sections(
        [
            SectionPanel(
                positions=grid.positions,
                ys=grid.elevations,
                values=grid.values,
                label=QUANTITIES[quantity].label,
                cmap=QUANTITIES[quantity].cmap,
            )
            for quantity, grid in grids.items()
        ]
    )


def _save_rock_physics_file(run_folder: Path, quantity: Quantity, grid: RockPhysicsGrid) -> None:
    """`grid` of `quantity` in its HDF5 file in `run_folder`."""
    found = QUANTITIES[quantity]
    with h5py.File(run_folder / found.section_file, "w") as file:
        file.create_dataset("x", data=grid.positions)  # pyright: ignore[reportUnknownMemberType]
        file.create_dataset("z", data=grid.elevations)  # pyright: ignore[reportUnknownMemberType]
        file.create_dataset(found.dataset, data=grid.values)  # pyright: ignore[reportUnknownMemberType]


class PetroSections(LineProduct):
    """The line's soils and N values (petro_grid) and each rock-physics quantity two windows hold
    (rock_physics_grid), as the windows' columns and smoothed along the line over a share of a
    window's length; none with fewer than two soil columns."""

    FILE: ClassVar[str] = "PetroInversion_Sections_0000.json"
    STAGE: ClassVar[Stage] = "petro_inversion"
    INPUTS: ClassVar[tuple[Stage, ...]] = ("petro_inversion",)

    soils: PetroGrid | None = None
    soils_smoothed: PetroGrid | None = None
    rock_physics: dict[Quantity, RockPhysicsGrid] = Field(default_factory=dict)
    rock_physics_smoothed: dict[Quantity, RockPhysicsGrid] = Field(default_factory=dict)


def petro_sections(run_folder: Path) -> PetroSections:
    """Run `run_folder`'s sections, of the soil columns its windows hold now, smoothed over its
    window length."""
    made_of = product_inputs(run_folder, PetroSections)
    units = window_folders(run_folder)
    window_m = window_length(run_folder)
    section = petro_models(run_folder, units)
    plain: dict[Quantity, RockPhysicsGrid] = {
        quantity: grid
        for quantity in QUANTITIES
        if (grid := rock_physics_grid(run_folder, units, quantity, False, window_m)) is not None
    }
    smoothed_grids: dict[Quantity, RockPhysicsGrid] = {
        quantity: grid
        for quantity in plain
        if (grid := rock_physics_grid(run_folder, units, quantity, True, window_m)) is not None
    }
    return PetroSections(
        soils=None if section is None else petro_grid(section, False, window_m),
        soils_smoothed=None if section is None else petro_grid(section, True, window_m),
        rock_physics=plain,
        rock_physics_smoothed=smoothed_grids,
        made_of=made_of,
    )


def save_petro_figures(run_folder: Path, product: PetroSections) -> None:
    """The figures of `product` as Visualization shows them, at run folder `run_folder`'s root:
    the soils and N values with the water table (petro_figure, SECTION_FIGURE) and the rock
    physics stacked (rock_physics_figure, ROCK_PHYSICS_FIGURE), as the windows' columns and
    smoothed along the line (smoothed_name); each quantity's grid in its HDF5 file, and the
    soils at the windows' own depths in theirs (save_petro_sections_file). Those from before
    removed."""
    soils = {SECTION_FIGURE: product.soils, smoothed_name(SECTION_FIGURE): product.soils_smoothed}
    rock_physics = {
        ROCK_PHYSICS_FIGURE: product.rock_physics,
        smoothed_name(ROCK_PHYSICS_FIGURE): product.rock_physics_smoothed,
    }
    files = (SECTION_FILE, *(found.section_file for found in QUANTITIES.values()))
    for name in (*soils, *rock_physics, *files):
        (run_folder / name).unlink(missing_ok=True)
    figures = [
        *((name, petro_figure(grid)) for name, grid in soils.items() if grid is not None),
        *((name, rock_physics_figure(grids)) for name, grids in rock_physics.items() if grids),
    ]
    for name, figure in figures:
        save_figure(figure, run_folder / name)
        plt.close(figure)
    for quantity, grid in product.rock_physics.items():
        _save_rock_physics_file(run_folder, quantity, grid)
    save_petro_sections_file(run_folder, window_folders(run_folder))


def comparison_grids(run_folder: Path, units: Sequence[str]) -> ComparisonGrids | None:
    """The fundamental modes picked along the line against the curves the models give back,
    over the window folders holding both."""
    observed: list[DispersionCurve] = []
    predicted: list[DispersionCurve] = []
    for unit in units:
        try:
            picked = fundamental_curve(run_folder / unit)
        except ValueError:
            continue
        modeled = load_modeled_curve(run_folder / unit)
        if modeled is None:
            continue
        observed.append(picked)
        # The forward model knows no position: the pick's, so that both sort alike.
        predicted.append(modeled.replace(acquisition=picked.acquisition))
    if len(observed) < 2:
        return None
    return grids_of(
        DispersionCurvesSection(dispersion_curves=tuple(observed)),
        DispersionCurvesSection(dispersion_curves=tuple(predicted)),
    )


class PetroComparison(LineProduct):
    """The Silex model the windows' soil columns were inverted with, what it was trained on
    (`card`; None when sigpipe bundles it no longer), how each window's picked fundamental mode
    falls outside its range (range_gaps, by window; none when it covers it), and those modes
    against the curves the soil columns give back (comparison_grids; None with fewer than
    two)."""

    FILE: ClassVar[str] = "PetroInversion_Comparison_0000.json"
    STAGE: ClassVar[Stage] = "petro_inversion"
    INPUTS: ClassVar[tuple[Stage, ...]] = ("picking", "petro_inversion")

    silex_model: str | None = None
    card: SilexCard | None = None
    coverage: dict[str, tuple[RangeGap, ...]] = Field(default_factory=dict)
    comparison: ComparisonGrids | None = None


def petro_comparison(run_folder: Path, silex_model: str) -> PetroComparison:
    """Run `run_folder`'s comparison with Silex model `silex_model`, of the curves and soil
    columns its windows hold now: each window's coverage though it holds no soil column (its
    inversion refused, say)."""
    made_of = product_inputs(run_folder, PetroComparison)
    units = window_folders(run_folder)
    card = (
        load_silex_card(bundled_silex_model_dir(silex_model))
        if silex_model in list_bundled_silex_models()
        else None
    )
    coverage: dict[str, tuple[RangeGap, ...]] = {}
    if card is not None:
        for unit in units:
            try:
                curve = fundamental_curve(run_folder / unit)
            except ValueError:
                continue
            coverage[unit] = range_gaps(card, curve)
    return PetroComparison(
        silex_model=silex_model,
        card=card,
        coverage=coverage,
        comparison=comparison_grids(run_folder, units),
        made_of=made_of,
    )


def save_petro_comparison(run_folder: Path, product: PetroComparison) -> None:
    """The figures of `product`'s comparison, as Visualization shows them (the seismic
    comparison's save_comparison_figures), by frequency and by wavelength, at run folder
    `run_folder`'s root (COMPARISON_STEM); those from before removed."""
    for suffix in ("", WAVELENGTH_SUFFIX):
        (run_folder / f"{COMPARISON_STEM}{suffix}.png").unlink(missing_ok=True)
    if product.comparison is not None:
        save_comparison_figures(product.comparison, run_folder / COMPARISON_STEM)
