"""The line's petrophysical views, from its windows' petrophysical inversions: the soils and
their coordination numbers, the rock physics with depth (shear modulus and shear velocity), and the picked
curves against those the models give back. Builders take a run folder and window folders of it
(`units`); each needs two inverted windows, the least a section has, and returns None with
fewer. What the line shows of them, the run's products: its sections (PetroSections) and the
Silex model's coverage of its curves with their comparison (PetroComparison), each figure drawn
from them."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import ClassVar

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from pydantic import Field

from sigpipe.algorithms.inversion.petro.silex_catalog import (
    RangeGap,
    SilexCard,
    bundled_silex_model_dir,
    list_bundled_silex_models,
    load_silex_card,
    range_gaps,
)
from sigpipe.dataio.inversion.line import (
    VIEW_ELEVATION_COUNT,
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
    load_rock_physics,
)
from sigpipe.dataio.plot_config import coordination_number_colors, save_figure, soil_colors
from sigpipe.dataio.run.finding import window_folders, window_length
from sigpipe.dataio.run.history import Stage
from sigpipe.dataio.run.products import LineProduct, product_inputs
from sigpipe.dataio.section_plotting import SectionPanel, categories, plot_sections
from sigpipe.objects.dispersion import DispersionCurve, DispersionSection
from sigpipe.objects.model import Array, Model
from sigpipe.objects.petro_model import PetroGrid, PetroModel, PetroSection, SoilType

# The figures of the line a petrophysical run saves, as Visualization shows them: the views not
# smoothed laterally and by frequency; smoothed, "_lateralsmooth" before ".png"; by wavelength,
# "_wavelength".
SECTION_FIGURE = "PetroInversion_Section_0000.png"
ROCK_PHYSICS_FIGURE = "PetroInversion_RockPhysicsSection_0000.png"
COMPARISON_STEM = "PetroInversion_PseudoSectionComparison_0000_M0"
# The grid the rock physics' sections share (m): each window's profile, sampled at its Silex
# model's step, interpolated onto it.
PROFILE_DEPTH_STEP = 0.01
# Smoothed along the line, a section's columns at least: a soil boundary deeper in a window than
# in the next runs straight between them, not in a window's two columns (and the rock physics as
# finely, beside it).
SMOOTHED_COLUMNS = 300


def petro_models(run_folder: Path, units: Sequence[str]) -> PetroSection | None:
    """The petrophysical model of each window folder of `units` that holds one, sorted by
    position."""
    models = [found for unit in units if (found := load_petro_model(run_folder / unit)) is not None]
    if len(models) < 2:
        return None
    return PetroSection(models=tuple(models))


def petro_grid(
    section: PetroSection, lateral_smoothing: bool = False, window_m: float | None = None
) -> PetroGrid:
    """`section` on a grid: one column per window, each from its ground down to its column's
    depth.

    Smoothed along the line (`lateral_smoothing`), as the velocity section is (inversion.section's
    `smoothed`, over a share of a window's length `window_m`): the coordination numbers and the
    water table's depth as the shear velocities; the soils as categories (`smoothed_categories`:
    a boundary runs straight from a window to the next, a soil one window alone holds does not
    spread).
    """
    models: Sequence[PetroModel] = section.models
    ground_elevations = [model.position.z for model in models]
    floor_elevations = [model.position.z - sum(model.thicknesses.tolist()) for model in models]
    depth_step = min(float(np.min(model.thicknesses)) for model in models) / 10
    max_elevation, min_elevation = max(ground_elevations), min(floor_elevations)
    elevation_count = int(np.floor((max_elevation - min_elevation) / depth_step)) + 1
    elevations = (max_elevation - np.arange(elevation_count, dtype=np.float32) * depth_step).astype(
        np.float32
    )
    stride = max(elevation_count // VIEW_ELEVATION_COUNT, 1)
    kept = elevations[::stride]
    plain = PetroGrid(
        positions=np.array([model.position.x for model in models], dtype=np.float32),
        elevations=kept,
        soil_names=np.array([model.sample_soil_names(kept) for model in models]),
        coordination_numbers=np.array(
            [model.sample_coordination_numbers(kept) for model in models], dtype=np.float32
        ),
        water_table_elevations=np.array(
            [model.position.z - model.water_table_depth for model in models], dtype=np.float32
        ),
    )
    if not lateral_smoothing:
        return plain
    window_positions = plain.positions
    frame = along_line(
        window_positions,
        np.array(ground_elevations),
        np.array(ground_elevations) - np.array(floor_elevations),
        kept,
        window_m,
        SMOOTHED_COLUMNS,
    )
    # Each soil by its code, no soil ("") -1: the types', then those of their own properties.
    types = [soil.value for soil in SoilType if soil is not SoilType.NONE]
    kinds = types + sorted(set(plain.soil_names.ravel().tolist()) - {"", *types})
    labels = np.array(
        [
            [kinds.index(soil) if soil else -1 for soil in column]
            for column in plain.soil_names.tolist()
        ]
    )
    kept_depth_step = float(kept[0] - kept[1]) if kept.size > 1 else depth_step
    smoothed_labels = smoothed_categories(
        labels, window_positions, frame.positions, kept_depth_step, frame.empty
    )
    water_table_depths = np.array(ground_elevations) - plain.water_table_elevations
    water_table_elevations = (
        frame.ground_elevations
        - smoothed(water_table_depths[:, None], window_positions, frame.positions, frame.window_m)[
            :, 0
        ]
    )
    coordination_numbers = smoothed(
        plain.coordination_numbers, window_positions, frame.positions, frame.window_m, frame.empty
    )
    # Its bottom smoothed is shallower than the deepest window's: the depths with data alone.
    filled = (np.asarray(smoothed_labels) >= 0) | np.isfinite(coordination_numbers)
    rows = rows_with_data(np.where(filled, 1.0, np.nan))
    return PetroGrid(
        positions=frame.positions,
        elevations=kept[rows],
        soil_names=np.array(
            [
                [kinds[code] if code >= 0 else "" for code in column[rows]]
                for column in smoothed_labels
            ]
        ),
        coordination_numbers=coordination_numbers[:, rows].astype(np.float32),
        water_table_elevations=water_table_elevations.astype(np.float32),
    )


def petro_figure(grid: PetroGrid) -> Figure:
    """The soils over the coordination numbers, as Visualization's petrophysical card draws them
    (the soils' own colours, N's categorical ones), the water table on both."""
    soil_colours = soil_colors(grid.soil_names.ravel().tolist())
    kinds = list(soil_colours)
    soils = np.array(
        [
            [kinds.index(soil) if soil else np.nan for soil in column]
            for column in grid.soil_names.tolist()
        ],
        dtype=float,
    )
    soil_map, soil_norm, soil_ticks = categories(kinds, list(soil_colours.values()))
    rounded = np.round(grid.coordination_numbers)
    found = sorted({int(number) for number in rounded[np.isfinite(rounded)]})
    number_colours = coordination_number_colors(found)
    index = {number: i for i, number in enumerate(found)}
    # Each cell's category; float, empty cells NaN (vectorize would take the first cell's type).
    number_codes = np.vectorize(
        lambda number: index.get(int(number), np.nan) if np.isfinite(number) else np.nan,  # pyright: ignore[reportUnknownLambdaType]
        otypes=[float],
    )(rounded)
    number_map, number_norm, number_ticks = categories(
        [f"{number}" for number in found], [number_colours[number] for number in found]
    )
    water_table_elevations = grid.water_table_elevations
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
                water_table_elevations=water_table_elevations,
            ),
            SectionPanel(
                positions=grid.positions,
                ys=grid.elevations,
                values=number_codes,
                label="N",
                cmap=number_map,
                norm=number_norm,
                ticks=number_ticks,
                water_table_elevations=water_table_elevations,
            ),
        ]
    )


class RockPhysicsGrid(Model):
    """A rock-physics quantity along the line, in the section's units: one column per inverted
    window, at most VIEW_ELEVATION_COUNT elevations."""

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
    """Each window's saved rock physics' `quantity`, interpolated within itself onto the line's
    elevations (each sample's, its column's ground less its depth): the shear modulus and the
    shear velocity vary continuously with depth, within a soil layer too (saturation and
    effective pressure do). Smoothed along the line (`lateral_smoothing`) as the velocity
    section's shear velocities, over a share of a window's length `window_m`."""
    found = QUANTITIES[quantity]
    # Each window's position, ground elevation, and its samples' elevations and values.
    entries: list[tuple[float, float, np.ndarray, np.ndarray]] = []
    for unit in units:
        model = load_petro_model(run_folder / unit)
        profile = None if model is None else load_rock_physics(run_folder / unit)
        if model is None or profile is None:
            continue
        ground_elevation = model.position.z
        entries.append(
            (
                model.position.x,
                ground_elevation,
                ground_elevation - profile.depths,
                getattr(profile, found.field),
            )
        )
    if len(entries) < 2:
        return None
    entries.sort(key=lambda entry: entry[0])

    max_elevation = max(entry[1] for entry in entries)
    min_elevation = min(float(entry[2][-1]) for entry in entries)
    elevation_count = int(np.floor((max_elevation - min_elevation) / PROFILE_DEPTH_STEP)) + 1
    elevations = (
        max_elevation - np.arange(elevation_count, dtype=np.float32) * PROFILE_DEPTH_STEP
    ).astype(np.float32)
    values = np.full((len(entries), elevation_count), np.nan, dtype=np.float32)
    for i, (_position, _ground, profile_elevations, profile_values) in enumerate(entries):
        # Saved deepest last; np.interp takes its points in ascending order.
        ascending = profile_elevations[::-1]
        inside = (elevations >= ascending[0]) & (elevations <= ascending[-1])
        values[i, inside] = np.interp(
            elevations[inside], ascending, profile_values[::-1] * found.scale
        )
    stride = max(elevation_count // VIEW_ELEVATION_COUNT, 1)
    plain = RockPhysicsGrid(
        positions=np.array([entry[0] for entry in entries], dtype=np.float32),
        elevations=elevations[::stride],
        values=values[:, ::stride],
    )
    if not lateral_smoothing:
        return plain
    ground_elevations = np.array([entry[1] for entry in entries])
    max_depths = ground_elevations - np.array([float(entry[2][-1]) for entry in entries])
    frame = along_line(
        plain.positions, ground_elevations, max_depths, plain.elevations, window_m, SMOOTHED_COLUMNS
    )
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


class PetroSections(LineProduct):
    """The line's soils and coordination numbers (petro_grid) and each rock-physics quantity two windows hold
    (rock_physics_grid), as the windows' columns and smoothed along the line over a share of a
    window's length; none with fewer than two soil columns."""

    FILE: ClassVar[str] = "PetroInversion_Sections_0000.hdf5"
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
    the soils and coordination numbers with the water table (petro_figure, SECTION_FIGURE) and
    the rock physics stacked (rock_physics_figure, ROCK_PHYSICS_FIGURE), as the windows' columns
    and smoothed along the line (smoothed_name). Those from before removed."""
    soils = {SECTION_FIGURE: product.soils, smoothed_name(SECTION_FIGURE): product.soils_smoothed}
    rock_physics = {
        ROCK_PHYSICS_FIGURE: product.rock_physics,
        smoothed_name(ROCK_PHYSICS_FIGURE): product.rock_physics_smoothed,
    }
    for name in (*soils, *rock_physics):
        (run_folder / name).unlink(missing_ok=True)
    figures = [
        *((name, petro_figure(grid)) for name, grid in soils.items() if grid is not None),
        *((name, rock_physics_figure(grids)) for name, grids in rock_physics.items() if grids),
    ]
    for name, figure in figures:
        save_figure(figure, run_folder / name)
        plt.close(figure)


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
        DispersionSection(curves=tuple(observed)),
        DispersionSection(curves=tuple(predicted)),
    )


class PetroComparison(LineProduct):
    """The Silex model the windows' soil columns were inverted with, what it was trained on
    (`card`; None when sigpipe bundles it no longer), how each window's picked fundamental mode
    falls outside its range (range_gaps, by window; none when it covers it), and those modes
    against the curves the soil columns give back (comparison_grids; None with fewer than
    two)."""

    FILE: ClassVar[str] = "PetroInversion_Comparison_0000.hdf5"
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
