"""The profile's petrophysical section from its windows' soil columns: the soils and their
coordination numbers with the water table on a grid (`petro_grid`), and a quantity of their rock
physics with depth, the shear modulus or the shear velocity (`rock_physics_grid`), each smoothed
along the profile or not."""

from collections.abc import Sequence

import numpy as np

from sigpipe.algorithms.grounds.sections.smoothing import (
    elevation_stride,
    smoothed,
    smoothed_categories,
)
from sigpipe.algorithms.grounds.sections.velocity import (
    along_profile,
    rows_with_data,
)
from sigpipe.objects.grounds.petro_model import (
    NO_SOIL,
    PetroGrid,
    PetroModel,
    PetroSection,
    SoilType,
    coordination_number_classes,
)
from sigpipe.objects.grounds.rock_physics import SOIL_DEPTH_STEP_M, RockPhysicsColumn
from sigpipe.objects.grounds.sections import RockPhysicsGrid, RockPhysicsQuantity
from sigpipe.objects.grounds.velocity_model import steps_at

# Smoothed along the profile, a section's columns at least: a soil boundary deeper in a window than
# in the next runs straight between them, not in a window's two columns (and the rock physics as
# finely, beside it).
MIN_SMOOTHED_COLUMN_COUNT = 300
# The field of a RockPhysicsColumn (SI units) each quantity of a section is read from.
ROCK_PHYSICS_FIELDS: dict[RockPhysicsQuantity, str] = {
    "shear_modulus_pa": "frame_shear_moduli_pa",
    "shear_velocity_m_per_s": "shear_velocities_m_per_s",
}


def petro_grid(
    section: PetroSection,
    lateral_smoothing: bool = False,
    window_length_m: float | None = None,
    elevation_count: int | None = None,
    max_position_count: int | None = None,
) -> PetroGrid:
    """`section` on a grid: one column per window, each from its ground down to its column's
    depth, on about `elevation_count` elevations (None: every tenth of its thinnest layer).

    Smoothed along the profile (`lateral_smoothing`), as the velocity section is
    (sections.velocity's `velocity_grid`, over a fraction of a window's length `window_length_m`):
    the water table's depth as the shear velocities; the soils, and the coordination numbers by
    their classes (coordination_number_classes, as the figures draw them), as categories
    (`smoothed_categories`: a boundary runs straight from a window to the next, a class one window
    alone holds does not spread, none shows that no window holds).
    """
    models: Sequence[PetroModel] = section.models
    ground_elevations_m = [model.position.z_m for model in models]
    floor_elevations_m = [
        model.position.z_m - sum(model.thicknesses_m.tolist()) for model in models
    ]
    depth_step_m = min(float(np.min(model.thicknesses_m)) for model in models) / 10
    max_elevation_m, min_elevation_m = max(ground_elevations_m), min(floor_elevations_m)
    row_count = int(steps_at(max_elevation_m - min_elevation_m, depth_step_m)) + 1
    elevations_m = max_elevation_m - np.arange(row_count) * depth_step_m
    kept_m = elevations_m[:: elevation_stride(row_count, elevation_count)]
    plain = PetroGrid(
        positions_m=np.array([model.position.x_m for model in models]),
        elevations_m=kept_m,
        soil_names=np.array([model.sample_soil_names(kept_m) for model in models]),
        coordination_numbers=np.array(
            [model.sample_coordination_numbers(kept_m) for model in models], dtype=np.float32
        ),
        water_table_elevations_m=np.array(
            [model.position.z_m - model.water_table_depth_m for model in models]
        ),
    )
    if not lateral_smoothing:
        return plain
    window_positions_m = plain.positions_m
    frame = along_profile(
        window_positions_m,
        np.array(ground_elevations_m),
        np.array(ground_elevations_m) - np.array(floor_elevations_m),
        kept_m,
        window_length_m,
        MIN_SMOOTHED_COLUMN_COUNT,
        max_position_count,
    )
    # Each soil by its code, no soil (NO_SOIL) -1: the types', then those of their own properties.
    types = [soil.value for soil in SoilType]
    kinds = types + sorted(set(plain.soil_names.ravel().tolist()) - {NO_SOIL, *types})
    labels = np.array(
        [
            [-1 if soil == NO_SOIL else kinds.index(soil) for soil in column]
            for column in plain.soil_names.tolist()
        ]
    )
    kept_depth_step_m = float(kept_m[0] - kept_m[1]) if kept_m.size > 1 else depth_step_m
    smoothed_labels = smoothed_categories(
        labels, window_positions_m, frame.positions_m, kept_depth_step_m, frame.empty
    )
    water_table_depths_m = np.array(ground_elevations_m) - plain.water_table_elevations_m
    water_table_elevations_m = (
        frame.ground_elevations_m
        - smoothed(
            water_table_depths_m[:, None],
            window_positions_m,
            frame.positions_m,
            frame.window_length_m,
        )[:, 0]
    )
    # N by its classes, whole numbers from 1 (a grain's contacts): their own codes, -1 none.
    classes = coordination_number_classes(plain.coordination_numbers)
    codes = np.where(np.isfinite(classes), classes, -1).astype(int)
    smoothed_codes = smoothed_categories(
        codes, window_positions_m, frame.positions_m, kept_depth_step_m, frame.empty
    )
    coordination_numbers = np.where(smoothed_codes >= 0, smoothed_codes, np.nan)
    # Its bottom smoothed is shallower than the deepest window's: the depths with data alone.
    filled = (np.asarray(smoothed_labels) >= 0) | np.isfinite(coordination_numbers)
    rows = rows_with_data(np.where(filled, 1.0, np.nan))
    return PetroGrid(
        positions_m=frame.positions_m,
        elevations_m=kept_m[rows],
        soil_names=np.array(
            [
                [kinds[code] if code >= 0 else "" for code in column[rows]]
                for column in smoothed_labels
            ]
        ),
        coordination_numbers=coordination_numbers[:, rows],
        water_table_elevations_m=water_table_elevations_m,
    )


def rock_physics_grid(
    models: Sequence[PetroModel],
    rock_physics_columns: Sequence[RockPhysicsColumn],
    quantity: RockPhysicsQuantity,
    lateral_smoothing: bool = False,
    window_length_m: float | None = None,
    elevation_count: int | None = None,
    max_position_count: int | None = None,
) -> RockPhysicsGrid | None:
    """The `quantity` of each window's rock physics (`rock_physics_columns`, one per soil column of
    `models`, which place them along the profile), in its SI unit, interpolated within itself onto
    the profile's elevations (each sample's, its column's ground less its depth): the shear modulus
    and the shear velocity vary continuously with depth, within a soil layer too (saturation and
    effective pressure do). Smoothed along the profile (`lateral_smoothing`) as the velocity
    section's shear velocities, over a fraction of a window's length `window_length_m`; on about
    `elevation_count` elevations (None: every SOIL_DEPTH_STEP_M) and `max_position_count` columns
    at most (None: no most); None with fewer than two windows."""
    # Each window's position, ground elevation, and its samples' elevations and values.
    entries: list[tuple[float, float, np.ndarray, np.ndarray]] = []
    for model, physics in zip(models, rock_physics_columns, strict=True):
        ground_elevation_m = model.position.z_m
        entries.append(
            (
                model.position.x_m,
                ground_elevation_m,
                ground_elevation_m - physics.depths_m,
                getattr(physics, ROCK_PHYSICS_FIELDS[quantity]),
            )
        )
    if len(entries) < 2:
        return None
    entries.sort(key=lambda entry: entry[0])

    max_elevation_m = max(entry[1] for entry in entries)
    min_elevation_m = min(float(entry[2][-1]) for entry in entries)
    row_count = int(steps_at(max_elevation_m - min_elevation_m, SOIL_DEPTH_STEP_M)) + 1
    elevations_m = max_elevation_m - np.arange(row_count) * SOIL_DEPTH_STEP_M
    values = np.full((len(entries), row_count), np.nan, dtype=np.float32)
    for i, (_position_m, _ground, column_elevations_m, column_values) in enumerate(entries):
        # Saved deepest last; np.interp takes its points in ascending order.
        ascending_m = column_elevations_m[::-1]
        inside = (elevations_m >= ascending_m[0]) & (elevations_m <= ascending_m[-1])
        values[i, inside] = np.interp(elevations_m[inside], ascending_m, column_values[::-1])
    stride = elevation_stride(row_count, elevation_count)
    plain = RockPhysicsGrid(
        positions_m=np.array([entry[0] for entry in entries]),
        elevations_m=elevations_m[::stride],
        values=values[:, ::stride],
        quantity=quantity,
    )
    if not lateral_smoothing:
        return plain
    ground_elevations_m = np.array([entry[1] for entry in entries])
    max_depths_m = ground_elevations_m - np.array([float(entry[2][-1]) for entry in entries])
    frame = along_profile(
        plain.positions_m,
        ground_elevations_m,
        max_depths_m,
        plain.elevations_m,
        window_length_m,
        MIN_SMOOTHED_COLUMN_COUNT,
        max_position_count,
    )
    values = smoothed(
        plain.values, plain.positions_m, frame.positions_m, frame.window_length_m, frame.empty
    )
    # Its bottom smoothed is shallower than the deepest window's: the depths with data alone.
    rows = rows_with_data(values)
    return plain.replace(
        positions_m=frame.positions_m, elevations_m=plain.elevations_m[rows], values=values[:, rows]
    )
