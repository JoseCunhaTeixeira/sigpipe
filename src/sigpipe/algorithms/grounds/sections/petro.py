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
from sigpipe.objects.grounds.sections import RockPhysicsGrid

# The grid the rock physics' sections share (m): each window's profile, sampled at its Silex
# model's step, interpolated onto it.
PROFILE_DEPTH_STEP = 0.01
# Smoothed along the line, a section's columns at least: a soil boundary deeper in a window than
# in the next runs straight between them, not in a window's two columns (and the rock physics as
# finely, beside it).
MIN_SMOOTHED_COLUMN_COUNT = 300


def petro_grid(
    section: PetroSection, lateral_smoothing: bool = False, window_length: float | None = None
) -> PetroGrid:
    """`section` on a grid: one column per window, each from its ground down to its column's
    depth.

    Smoothed along the line (`lateral_smoothing`), as the velocity section is (sections.velocity's
    `velocity_grid`, over a share of a window's length `window_length`): the coordination numbers
    and the water table's depth as the shear velocities; the soils as categories
    (`smoothed_categories`: a boundary runs straight from a window to the next, a soil one window
    alone holds does not spread).
    """
    models: Sequence[PetroModel] = section.models
    ground_elevations = [model.position.z for model in models]
    floor_elevations = [model.position.z - sum(model.thicknesses.tolist()) for model in models]
    depth_step = min(float(np.min(model.thicknesses)) for model in models) / 10
    max_elevation, min_elevation = max(ground_elevations), min(floor_elevations)
    elevation_count = int(np.floor((max_elevation - min_elevation) / depth_step)) + 1
    elevations = max_elevation - np.arange(elevation_count) * depth_step
    stride = max(elevation_count // VIEW_ELEVATION_COUNT, 1)
    kept = elevations[::stride]
    plain = PetroGrid(
        positions=np.array([model.position.x for model in models]),
        elevations=kept,
        soil_names=np.array([model.sample_soil_names(kept) for model in models]),
        coordination_numbers=np.array(
            [model.sample_coordination_numbers(kept) for model in models], dtype=np.float32
        ),
        water_table_elevations=np.array(
            [model.position.z - model.water_table_depth for model in models]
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
        window_length,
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
    kept_depth_step = float(kept[0] - kept[1]) if kept.size > 1 else depth_step
    smoothed_labels = smoothed_categories(
        labels, window_positions, frame.positions, kept_depth_step, frame.empty
    )
    water_table_depths = np.array(ground_elevations) - plain.water_table_elevations
    water_table_elevations = (
        frame.ground_elevations
        - smoothed(
            water_table_depths[:, None], window_positions, frame.positions, frame.window_length
        )[:, 0]
    )
    coordination_numbers = smoothed(
        plain.coordination_numbers,
        window_positions,
        frame.positions,
        frame.window_length,
        frame.empty,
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
        coordination_numbers=coordination_numbers[:, rows],
        water_table_elevations=water_table_elevations,
    )


def rock_physics_grid(
    models: Sequence[PetroModel],
    profiles: Sequence[RockPhysicsProfile],
    field: str,
    scale: float,
    lateral_smoothing: bool = False,
    window_length: float | None = None,
) -> RockPhysicsGrid | None:
    """The `field` of each window's rock physics (`profiles`, one per soil column of `models`,
    which place them along the line) times `scale` (from SI units to the section's), interpolated
    within itself onto the line's elevations (each sample's, its column's ground less its depth):
    the shear modulus and the shear velocity vary continuously with depth, within a soil layer
    too (saturation and effective pressure do). Smoothed along the line (`lateral_smoothing`) as
    the velocity section's shear velocities, over a share of a window's length `window_length`;
    None with fewer than two windows."""
    # Each window's position, ground elevation, and its samples' elevations and values.
    entries: list[tuple[float, float, np.ndarray, np.ndarray]] = []
    for model, profile in zip(models, profiles, strict=True):
        ground_elevation = model.position.z
        entries.append(
            (
                model.position.x,
                ground_elevation,
                ground_elevation - profile.depths,
                getattr(profile, field),
            )
        )
    if len(entries) < 2:
        return None
    entries.sort(key=lambda entry: entry[0])

    max_elevation = max(entry[1] for entry in entries)
    min_elevation = min(float(entry[2][-1]) for entry in entries)
    elevation_count = int(np.floor((max_elevation - min_elevation) / PROFILE_DEPTH_STEP)) + 1
    elevations = max_elevation - np.arange(elevation_count) * PROFILE_DEPTH_STEP
    values = np.full((len(entries), elevation_count), np.nan, dtype=np.float32)
    for i, (_position, _ground, profile_elevations, profile_values) in enumerate(entries):
        # Saved deepest last; np.interp takes its points in ascending order.
        ascending = profile_elevations[::-1]
        inside = (elevations >= ascending[0]) & (elevations <= ascending[-1])
        values[i, inside] = np.interp(elevations[inside], ascending, profile_values[::-1] * scale)
    stride = max(elevation_count // VIEW_ELEVATION_COUNT, 1)
    plain = RockPhysicsGrid(
        positions=np.array([entry[0] for entry in entries]),
        elevations=elevations[::stride],
        values=values[:, ::stride],
    )
    if not lateral_smoothing:
        return plain
    ground_elevations = np.array([entry[1] for entry in entries])
    max_depths = ground_elevations - np.array([float(entry[2][-1]) for entry in entries])
    frame = along_line(
        plain.positions,
        ground_elevations,
        max_depths,
        plain.elevations,
        window_length,
        MIN_SMOOTHED_COLUMN_COUNT,
    )
    values = smoothed(
        plain.values, plain.positions, frame.positions, frame.window_length, frame.empty
    )
    # Its bottom smoothed is shallower than the deepest window's: the depths with data alone.
    rows = rows_with_data(values)
    return RockPhysicsGrid(
        positions=frame.positions,
        elevations=plain.elevations[rows],
        values=values[:, rows],
    )
