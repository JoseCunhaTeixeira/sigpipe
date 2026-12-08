"""The line's petrophysical section from its windows' soil columns: the soils and their
coordination numbers with the water table on a grid (`petro_grid`), and a quantity of their rock
physics with depth, the shear modulus or the shear velocity (`rock_physics_grid`), each smoothed
along the line or not."""

from collections.abc import Sequence

import numpy as np

from sigpipe.algorithms.grounds.sections.smoothing import smoothed, smoothed_categories
from sigpipe.algorithms.grounds.sections.velocity import (
    VIEW_ELEVATION_COUNT,
    along_line,
    rows_with_data,
)
from sigpipe.objects.grounds.petro_model import PetroGrid, PetroModel, PetroSection, SoilType
from sigpipe.objects.grounds.rock_physics import RockPhysicsProfile
from sigpipe.objects.grounds.sections import RockPhysicsGrid, RockPhysicsQuantity

# The grid the rock physics' sections share (m): each window's profile, sampled at its Silex
# model's step, interpolated onto it.
PROFILE_DEPTH_STEP_M = 0.01
# Smoothed along the line, a section's columns at least: a soil boundary deeper in a window than
# in the next runs straight between them, not in a window's two columns (and the rock physics as
# finely, beside it).
MIN_SMOOTHED_COLUMN_COUNT = 300
# The field of a rock physics profile (SI units) each quantity of a section is read from.
ROCK_PHYSICS_FIELDS: dict[RockPhysicsQuantity, str] = {
    "shear_modulus_pa": "frame_shear_moduli_pa",
    "shear_velocity_m_per_s": "shear_velocities_m_per_s",
}


def petro_grid(
    section: PetroSection, lateral_smoothing: bool = False, window_length_m: float | None = None
) -> PetroGrid:
    """`section` on a grid: one column per window, each from its ground down to its column's
    depth.

    Smoothed along the line (`lateral_smoothing`), as the velocity section is (sections.velocity's
    `velocity_grid`, over a fraction of a window's length `window_length_m`): the coordination
    numbers and the water table's depth as the shear velocities; the soils as categories
    (`smoothed_categories`: a boundary runs straight from a window to the next, a soil one window
    alone holds does not spread).
    """
    models: Sequence[PetroModel] = section.models
    ground_elevations_m = [model.position.z_m for model in models]
    floor_elevations_m = [
        model.position.z_m - sum(model.thicknesses_m.tolist()) for model in models
    ]
    depth_step_m = min(float(np.min(model.thicknesses_m)) for model in models) / 10
    max_elevation_m, min_elevation_m = max(ground_elevations_m), min(floor_elevations_m)
    elevation_count = int(np.floor((max_elevation_m - min_elevation_m) / depth_step_m)) + 1
    elevations_m = max_elevation_m - np.arange(elevation_count) * depth_step_m
    stride = max(elevation_count // VIEW_ELEVATION_COUNT, 1)
    kept_m = elevations_m[::stride]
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
    frame = along_line(
        window_positions_m,
        np.array(ground_elevations_m),
        np.array(ground_elevations_m) - np.array(floor_elevations_m),
        kept_m,
        window_length_m,
        MIN_SMOOTHED_COLUMN_COUNT,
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
    coordination_numbers = smoothed(
        plain.coordination_numbers,
        window_positions_m,
        frame.positions_m,
        frame.window_length_m,
        frame.empty,
    )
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
    profiles: Sequence[RockPhysicsProfile],
    quantity: RockPhysicsQuantity,
    lateral_smoothing: bool = False,
    window_length_m: float | None = None,
) -> RockPhysicsGrid | None:
    """The `quantity` of each window's rock physics (`profiles`, one per soil column of `models`,
    which place them along the line), in its SI unit, interpolated within itself onto the line's
    elevations (each sample's, its column's ground less its depth): the shear modulus and the
    shear velocity vary continuously with depth, within a soil layer too (saturation and
    effective pressure do). Smoothed along the line (`lateral_smoothing`) as the velocity
    section's shear velocities, over a fraction of a window's length `window_length_m`; None with
    fewer than two windows."""
    # Each window's position, ground elevation, and its samples' elevations and values.
    entries: list[tuple[float, float, np.ndarray, np.ndarray]] = []
    for model, profile in zip(models, profiles, strict=True):
        ground_elevation_m = model.position.z_m
        entries.append(
            (
                model.position.x_m,
                ground_elevation_m,
                ground_elevation_m - profile.depths_m,
                getattr(profile, ROCK_PHYSICS_FIELDS[quantity]),
            )
        )
    if len(entries) < 2:
        return None
    entries.sort(key=lambda entry: entry[0])

    max_elevation_m = max(entry[1] for entry in entries)
    min_elevation_m = min(float(entry[2][-1]) for entry in entries)
    elevation_count = int(np.floor((max_elevation_m - min_elevation_m) / PROFILE_DEPTH_STEP_M)) + 1
    elevations_m = max_elevation_m - np.arange(elevation_count) * PROFILE_DEPTH_STEP_M
    values = np.full((len(entries), elevation_count), np.nan, dtype=np.float32)
    for i, (_position_m, _ground, profile_elevations_m, profile_values) in enumerate(entries):
        # Saved deepest last; np.interp takes its points in ascending order.
        ascending_m = profile_elevations_m[::-1]
        inside = (elevations_m >= ascending_m[0]) & (elevations_m <= ascending_m[-1])
        values[i, inside] = np.interp(elevations_m[inside], ascending_m, profile_values[::-1])
    stride = max(elevation_count // VIEW_ELEVATION_COUNT, 1)
    plain = RockPhysicsGrid(
        positions_m=np.array([entry[0] for entry in entries]),
        elevations_m=elevations_m[::stride],
        values=values[:, ::stride],
    )
    if not lateral_smoothing:
        return plain
    ground_elevations_m = np.array([entry[1] for entry in entries])
    max_depths_m = ground_elevations_m - np.array([float(entry[2][-1]) for entry in entries])
    frame = along_line(
        plain.positions_m,
        ground_elevations_m,
        max_depths_m,
        plain.elevations_m,
        window_length_m,
        MIN_SMOOTHED_COLUMN_COUNT,
    )
    values = smoothed(
        plain.values, plain.positions_m, frame.positions_m, frame.window_length_m, frame.empty
    )
    # Its bottom smoothed is shallower than the deepest window's: the depths with data alone.
    rows = rows_with_data(values)
    return RockPhysicsGrid(
        positions_m=frame.positions_m,
        elevations_m=plain.elevations_m[rows],
        values=values[:, rows],
    )
