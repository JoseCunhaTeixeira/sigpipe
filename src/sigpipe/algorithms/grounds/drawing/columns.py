"""Each column of a drawing (sigpipe.objects.grounds.drawing's Drawing) exact, as a column of
layers (VelocityModel), and the soils' values at any point.

- Down a column at x (past a side, the end column), from the surface: the first shape holding each
  depth (between its outline's crossings of the vertical there, inside the model's frame), else the
  layer between the interfaces' depths there (a layer pinched out where they meet holds none), else
  the background; under the model's bottom, what lies under the shapes there.
- An elastic stretch of the column is one layer of its values; the last, the half-space, as thick
  as the model draws it. A background's stretch is the background's column's layers there, its
  first reaching up to the stretch's top where the background's ground lies lower.
- The soils of a column: its stack from the surface down to its deepest soil (to the model's bottom
  where that is the last), soils alone: soils lie on top, elastic below, and anything elastic (a
  layer, a shape, the background) over a soil is refused, as the rock physics weighs a soil by
  the soils over it; carried down to the water table where it lies deeper (the elastic under the
  soils stays dry, the table setting how wet the soils over it are); through sigpipe's rock
  physics (rock_physics: van Genuchten's saturation, Hertz-Mindlin's frame, Biot-Gassmann's
  velocities) sampled every SOIL_DEPTH_STEP_M, the water table's depth under the surface there. A
  soil's stretch is cut every sample step down (interfaces.sample_step_m), each cut its rock physics
  at its middle; a soil half-space ends in a layer 0 thick, its rock physics at the model's bottom.
- The columns stand SOIL_COLUMNS_PER_CELL to a cell across, from the span's start to its end: a
  soil's value at a point is its nearest column's, or the nearest's within two columns that holds
  a soil."""

import math
from collections.abc import Sequence
from functools import lru_cache

import numpy as np

from sigpipe.algorithms.grounds.drawing.interfaces import (
    drawn_depths_m,
    drawn_points_m,
    interface_depths_m,
    outline_crossings_m,
    sample_step_m,
    surface_depths_m,
)
from sigpipe.algorithms.grounds.rock_physics import rock_physics
from sigpipe.objects.coordinate import POSITION_MARGIN_M, Coordinate
from sigpipe.objects.grounds.drawing import Drawing, Material
from sigpipe.objects.grounds.petro_model import PetroModel, Soil
from sigpipe.objects.grounds.rock_physics import SOIL_DEPTH_STEP_M
from sigpipe.objects.grounds.velocity_model import (
    PROPERTY_MARGIN_FRACTION,
    Elastic,
    VelocityModel,
    cell_count,
    steps_at,
)

# A soil's columns stand this many to a cell across.
SOIL_COLUMNS_PER_CELL = 4
# The owner of what the background holds.
BACKGROUND = -1


def owner_materials(drawing: Drawing) -> list[Material]:
    """The materials of the drawing's shapes, then of its layers: each by its owner's index."""
    return [item.material for item in (*drawing.shapes, *drawing.layers)]


def first_owners(drawing: Drawing) -> np.ndarray:
    """For each owner of the drawing (owner_materials' index), the first whose material is its own
    (_alike): the parts of one material share it."""
    values = [material.model_dump(mode="json") for material in owner_materials(drawing)]
    return np.array(
        [next(i for i, other in enumerate(values) if _alike(other, own)) for own in values],
        dtype=np.int64,
    )


def _alike(first: object, second: object) -> bool:
    """Whether two materials' values (model_dump's) are one material's: their numbers apart by
    less than PROPERTY_MARGIN_FRACTION of them (float noise), the rest equal."""
    if isinstance(first, dict) and isinstance(second, dict):
        return first.keys() == second.keys() and all(
            _alike(first[key], second[key]) for key in first
        )
    if isinstance(first, float | int) and isinstance(second, float | int):
        return math.isclose(first, second, rel_tol=PROPERTY_MARGIN_FRACTION, abs_tol=0.0)
    return first == second


def column_positions_m(drawing: Drawing) -> np.ndarray:
    """Where the drawing's columns stand (m along the profile): from the span's start, a cell's
    1 / SOIL_COLUMNS_PER_CELL apart, and at its end."""
    (start_m, end_m), step_m = drawing.span_m, drawing.cell_m[0] / SOIL_COLUMNS_PER_CELL
    positions_m = start_m + step_m * np.arange(int(steps_at(end_m - start_m, step_m)) + 1)
    if end_m - positions_m[-1] > POSITION_MARGIN_M:
        positions_m = np.append(positions_m, end_m)
    return positions_m


def drawn_columns(
    drawing: Drawing, positions_m: np.ndarray, backgrounds: Sequence[VelocityModel | None]
) -> tuple[VelocityModel, ...]:
    """The columns of `drawing` under `positions_m` (m along the profile), each exact (the module
    says how) and standing on the surface there, all read at once; `backgrounds` holds the
    background's column at each (None: the drawing has none). ValueError for a background without
    densities."""
    at_m = np.clip(positions_m, *drawing.span_m)
    surfaces_m, tables_m = surface_depths_m(drawing, at_m), _table_depths_m(drawing, at_m)
    return tuple(
        _column(drawing, position_m, at, tops_m, owners, surface_m, table_m, background)
        for position_m, at, (tops_m, owners), surface_m, table_m, background in zip(
            positions_m.tolist(), at_m.tolist(), _stretches(drawing, at_m), surfaces_m.tolist(),
            tables_m.tolist(), backgrounds, strict=True,
        )
    )  # fmt: skip


def drawn_column(
    drawing: Drawing, position_m: float, background: VelocityModel | None
) -> VelocityModel:
    """The column of `drawing` under `position_m` (m along the profile): drawn_columns' for one, its
    background's column there `background`."""
    (column,) = drawn_columns(drawing, np.array([position_m]), [background])
    return column


def water_table_needed(drawing: Drawing) -> str | None:
    """What `drawing`'s soils wait for to hold their velocities, said for its user: the water
    table, the soils named; None where it has one or holds no soil."""
    soils = [
        item.name for item in (*drawing.layers, *drawing.shapes) if isinstance(item.material, Soil)
    ]
    if drawing.water_table is not None or not soils:
        return None
    return (
        f"The drawing has no water table, but soils ({', '.join(soils)}) get their velocities "
        "from it. Draw a water table."
    )


def _table_depths_m(drawing: Drawing, positions_m: np.ndarray) -> np.ndarray:
    """The water table's depth (m down) at `positions_m` (m along the profile): NaN where the
    drawing has none."""
    if drawing.water_table is None:
        return np.full(positions_m.shape, np.nan)
    return drawn_depths_m(drawing.water_table, positions_m)


def _column(
    drawing: Drawing,
    position_m: float,
    at_m: float,
    tops_m: np.ndarray,
    owners: np.ndarray,
    surface_m: float,
    table_m: float,
    background: VelocityModel | None,
) -> VelocityModel:
    """The column of `drawing` under `position_m` (m along the profile; `at_m`, within the span),
    whose stretches are `tops_m`, `owners`, its surface `surface_m` and the water table `table_m`
    (m down) there: drawn_columns'."""
    soil_column = _soil_column(drawing, tops_m, owners, at_m, surface_m, table_m)
    materials = owner_materials(drawing)
    bottoms_m = np.append(tops_m[1:], np.inf)
    layers: list[np.ndarray] = []  # each (4, its layers): thicknesses, Vs, Vp, densities
    owner_indices: list[int] = owners.tolist()
    for top_m, bottom_m, owner in zip(tops_m.tolist(), bottoms_m.tolist(), owner_indices, strict=True):  # fmt: skip
        if owner == BACKGROUND:
            assert background is not None  # owned by the background where there is one
            layers.append(_background_layers(background, top_m, bottom_m, drawing.depth_m))
            continue
        match materials[owner]:
            case Soil():
                assert soil_column is not None  # a column holding a soil has one
                layers.append(_soil_layers(drawing, soil_column, top_m, bottom_m, surface_m))
            case Elastic() as elastic:
                last = np.isinf(bottom_m)
                thickness_m = max(drawing.depth_m - top_m, 0.0) if last else bottom_m - top_m
                values = [
                    thickness_m,
                    elastic.shear_velocity_m_per_s,
                    elastic.compressional_velocity_m_per_s,
                    elastic.density_kg_per_m3,
                ]
                layers.append(np.array(values)[:, None])
    thicknesses_m, shear_velocities_m_per_s, compressional_velocities_m_per_s, densities_kg_per_m3 = (
        np.hstack(layers)
    )  # fmt: skip
    return VelocityModel(
        thicknesses_m=thicknesses_m,
        shear_velocities_m_per_s=shear_velocities_m_per_s,
        compressional_velocities_m_per_s=compressional_velocities_m_per_s,
        densities_kg_per_m3=densities_kg_per_m3,
        position=Coordinate(x_m=position_m, y_m=0.0, z_m=0.0 - surface_m),
    )


def soil_values(drawing: Drawing, positions_m: np.ndarray, depths_m: np.ndarray) -> np.ndarray:
    """The soils' shear and compressional velocities (m/s) and densities (kg/m³) at the points at
    `positions_m` (m along the profile) and `depths_m` (m down): (3, points), each its nearest
    column's soil values at its depth (or the nearest's within two columns whose column holds a
    soil); NaN where none does. ValueError while the drawing has no water table
    (water_table_needed)."""
    positions_m, depths_m = np.asarray(positions_m, float), np.asarray(depths_m, float)
    columns_m = column_positions_m(drawing)
    start_m, step_m = drawing.span_m[0], drawing.cell_m[0] / SOIL_COLUMNS_PER_CELL
    nearest = np.rint((positions_m - start_m) / step_m).astype(np.int64)
    found = np.full((3, positions_m.size), np.nan)
    for shift in (0, 1, -1, 2, -2):
        missing = np.flatnonzero(np.isnan(found[0]))
        if not missing.size:
            break
        used, column_of = np.unique(
            np.clip(nearest[missing] + shift, 0, columns_m.size - 1), return_inverse=True
        )
        surfaces_m = surface_depths_m(drawing, columns_m[used])
        tables_m = _table_depths_m(drawing, columns_m[used])
        for column, (tops_m, owners) in enumerate(_stretches(drawing, columns_m[used])):
            surface_m = float(surfaces_m[column])
            soil_column = _soil_column(drawing, tops_m, owners, float(columns_m[used[column]]),
                                    surface_m, float(tables_m[column]))  # fmt: skip
            if soil_column is None:
                continue
            these = missing[column_of.ravel() == column]
            column_depths_m, values = soil_column
            for row in range(3):
                found[row, these] = np.interp(
                    depths_m[these] - surface_m, column_depths_m, values[row]
                )
    return found


def _stretches(drawing: Drawing, positions_m: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Down each column at `positions_m` (m along the profile, in the span), from its surface: the
    tops (m down) of its stretches, the last without end, and each one's owner (a shape's index,
    the number of shapes plus a layer's, BACKGROUND): the module says how."""
    shape_count = len(drawing.shapes)
    surfaces_m = surface_depths_m(drawing, positions_m)
    interfaces_m = interface_depths_m(drawing, positions_m)
    crossings_m = [
        outline_crossings_m(drawn_points_m(shape, drawing), drawing, positions_m)
        for shape in drawing.shapes
    ]
    found: list[tuple[np.ndarray, np.ndarray]] = []
    for column, surface_m in enumerate(surfaces_m.tolist()):
        if drawing.background is not None:
            tops_m, owners = np.array([surface_m]), np.array([BACKGROUND])
        else:
            tops_m = np.concatenate(([surface_m], interfaces_m[:, column]))
            owners = shape_count + np.arange(tops_m.size)
            kept = np.append(np.diff(tops_m) > POSITION_MARGIN_M, True)  # none pinched out
            tops_m, owners = tops_m[kept], owners[kept]
        for index in reversed(range(shape_count)):  # the first shape painted last, on top
            row = crossings_m[index][column]
            for top_m, bottom_m in row[np.isfinite(row)].reshape(-1, 2).tolist():
                tops_m, owners = _painted(tops_m, owners, max(top_m, surface_m),
                                          min(bottom_m, drawing.depth_m), index)  # fmt: skip
        found.append((tops_m, owners))
    return found


def _painted(
    tops_m: np.ndarray, owners: np.ndarray, top_m: float, bottom_m: float, owner: int
) -> tuple[np.ndarray, np.ndarray]:
    """The stretches `tops_m`, `owners` with `owner` from `top_m` to `bottom_m` (m down), what lay
    under its bottom going on there; as they were where it is POSITION_MARGIN_M thick or less."""
    if bottom_m - top_m <= POSITION_MARGIN_M:
        return tops_m, owners
    under = owners[np.searchsorted(tops_m, bottom_m, side="right") - 1]
    before, after = tops_m < top_m, tops_m > bottom_m
    tops_m = np.concatenate((tops_m[before], [top_m, bottom_m], tops_m[after]))
    owners = np.concatenate((owners[before], [owner, under], owners[after]))
    kept = np.append(np.diff(tops_m) > POSITION_MARGIN_M, True)
    return tops_m[kept], owners[kept]


def _background_layers(
    background: VelocityModel, top_m: float, bottom_m: float, model_depth_m: float
) -> np.ndarray:
    """The layers of `background` (a column, its ground at its elevation) from `top_m` to
    `bottom_m` (m down from elevation 0; inf: on down, its last as deep as the model draws it),
    its first reaching up to `top_m`: (4, layers) their thicknesses (m), Vs, Vp (m/s) and
    densities (kg/m³). ValueError without densities."""
    if background.densities_kg_per_m3 is None:
        raise ValueError("The background has no densities. The columns need them.")
    interfaces_m = 0.0 - background.position.z_m + background.depths_m[:-1]
    starts_m = np.maximum(np.concatenate(([-np.inf], interfaces_m)), top_m)
    ends_m = np.minimum(np.append(interfaces_m, np.inf), bottom_m)
    kept = ends_m - starts_m > POSITION_MARGIN_M
    starts_m, ends_m = starts_m[kept], ends_m[kept]
    thicknesses_m = np.where(np.isinf(ends_m), np.maximum(model_depth_m - starts_m, 0.0), ends_m - starts_m)  # fmt: skip
    return np.vstack(
        (
            thicknesses_m,
            background.shear_velocities_m_per_s[kept],
            background.compressional_velocities_m_per_s[kept],
            background.densities_kg_per_m3[kept],
        )
    )


def _soil_layers(
    drawing: Drawing,
    soil_column: tuple[np.ndarray, np.ndarray],
    top_m: float,
    bottom_m: float,
    surface_m: float,
) -> np.ndarray:
    """A soil's stretch from `top_m` to `bottom_m` (m down; inf: the half-space) cut every sample
    step, each cut `soil_column` (its depths under the surface `surface_m`, its values) at its
    middle, and the half-space's last layer 0 thick, its values at the model's bottom: (4, layers)
    as _background_layers'."""
    end_m = min(bottom_m, drawing.depth_m)
    count = cell_count(end_m - top_m, sample_step_m(drawing)) if end_m - top_m > POSITION_MARGIN_M else 0  # fmt: skip
    thicknesses_m = np.full(count, (end_m - top_m) / max(count, 1))
    middles_m = top_m + thicknesses_m * (np.arange(count) + 0.5)
    if np.isinf(bottom_m):
        thicknesses_m, middles_m = np.append(thicknesses_m, 0.0), np.append(middles_m, drawing.depth_m)  # fmt: skip
    column_depths_m, values = soil_column
    return np.vstack(
        [
            thicknesses_m,
            *(np.interp(middles_m - surface_m, column_depths_m, row) for row in values),
        ]
    )


def _soil_column(
    drawing: Drawing,
    tops_m: np.ndarray,
    owners: np.ndarray,
    position_m: float,
    surface_m: float,
    table_m: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """The rock physics of the soils of the column at `position_m` (m along the profile, in the
    span) whose stretches are `tops_m`, `owners`, its surface `surface_m` and the water table
    `table_m` (m down) (the module says how): its depths (m under the surface) and its shear and
    compressional velocities and density (3, depths); None where no soil is in it. ValueError where
    anything elastic lies over a soil, or the drawing has no water table (water_table_needed)."""
    soils_by_owner = {
        owner: material
        for owner, material in enumerate(owner_materials(drawing))
        if isinstance(material, Soil)
    }
    soils = [soils_by_owner.get(owner) for owner in owners.tolist()]
    held = [stretch for stretch, soil in enumerate(soils) if soil is not None]
    if not held:
        return None
    if (needed := water_table_needed(drawing)) is not None:
        raise ValueError(needed)
    # Down to the deepest soil's bottom: the model's bottom (a cell under its top at least) for the last.
    bottoms_m = [*tops_m[1:].tolist(), max(drawing.depth_m, float(tops_m[-1]) + drawing.cell_m[1])]
    stack: list[Soil] = []
    thicknesses_m: list[float] = []
    for stretch in range(held[-1] + 1):
        soil = soils[stretch]
        if soil is None:
            under = int(owners[next(below for below in held if below > stretch)])
            raise ValueError(
                f"At x = {position_m:g} m, {_named(drawing, int(owners[stretch]))} lies over the "
                f"soil {_named(drawing, under)}. Soils must lie on top, elastic below."
            )
        thickness_m = bottoms_m[stretch] - float(tops_m[stretch])
        if stack and _alike(stack[-1].model_dump(mode="json"), soil.model_dump(mode="json")):
            thicknesses_m[-1] += thickness_m
        else:
            stack.append(soil)
            thicknesses_m.append(thickness_m)
    under_m = table_m - surface_m  # the table's depth under the surface
    if under_m > sum(thicknesses_m):  # carried down past the table
        thicknesses_m[-1] += under_m - sum(thicknesses_m) + drawing.cell_m[1]
    return _stack_rock_physics(tuple(stack), tuple(thicknesses_m), under_m)


def _named(drawing: Drawing, owner: int) -> str:
    """What `owner` (a shape's index, the number of shapes plus a layer's, BACKGROUND) is called in
    a sentence: its name, quoted, or the background."""
    if owner == BACKGROUND:
        return "the background"
    return repr([item.name for item in (*drawing.shapes, *drawing.layers)][owner])


@lru_cache(maxsize=4_096)
def _stack_rock_physics(
    soils: tuple[Soil, ...], thicknesses_m: tuple[float, ...], water_table_depth_m: float
) -> tuple[np.ndarray, np.ndarray]:
    """The rock physics of a column of `soils` `thicknesses_m` thick from its surface
    down, its water table `water_table_depth_m` under it: its depths (m) and its shear and
    compressional velocities (m/s) and density (kg/m³) there (3, depths)."""
    column = PetroModel(
        # Its rock physics the same wherever it stands: at the origin, its surface at elevation 0.
        position=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
        thicknesses_m=np.array(thicknesses_m),
        soils=tuple(soil.soil for soil in soils),
        coordination_numbers=np.array([soil.coordination_number for soil in soils]),
        non_slipping_fractions=np.array([soil.non_slipping_fraction for soil in soils]),
        water_table_depth_m=water_table_depth_m,
    )
    physics = rock_physics(column, depth_step_m=SOIL_DEPTH_STEP_M)
    return physics.depths_m, np.stack(
        (
            physics.shear_velocities_m_per_s,
            physics.compressional_velocities_m_per_s,
            physics.bulk_densities_kg_per_m3,
        )
    )
