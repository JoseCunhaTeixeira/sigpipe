"""The seismic ground: an elastic material (Elastic), a column of elastic layers under a position
(VelocityModel), columns along a line (VelocitySection) and a section on a grid (VelocityGrid);
in m, m/s and kg/m³. Each of the three is a ground the forward models read (objects.grounds.ground's
Ground): its column under any position along a line."""

import math
from typing import Annotated, ClassVar, Literal, Self

import numpy as np
from pydantic import field_validator, model_validator

from sigpipe.objects.coordinate import Coordinate, position_order
from sigpipe.objects.model import (
    Float32Array,
    Float64Array,
    Model,
    Positive,
    array_schema,
    check_shapes,
)

# A depth this close to a boundary (m: a column's ground, a layer's bottom, a step's of a grid) is
# on it: the sums' rounding (0.1 + 0.2 is 0.30000000000000004) decides no side.
BOUNDARY_TOLERANCE_M = 1e-9
# Two velocities or densities apart by less than this fraction of them are one material: float32's
# rounding (a grid's cells, 6e-8 of a value), never a step between two layers or regions.
PROPERTY_MARGIN_FRACTION = 1e-6
# The thickness (m) a column gives its half-space, which the modes ignore: a grid's columns and the
# samplers' models (the core's own HALF_SPACE_M, kept equal to it).
HALF_SPACE_THICKNESS_M = 1_000.0
# A grid's sample this close (m) to a column's ground or floor is on it.
CELL_TOLERANCE_M = 1e-3


def layers_at(bottoms_m: np.ndarray, depths_m: np.ndarray) -> np.ndarray:
    """Each of `depths_m`' layer (m under the ground), by the layers' `bottoms_m` (m, increasing): a
    depth on a bottom belongs to the layer below, past the last bottom to the layers' count."""
    return np.searchsorted(bottoms_m, np.asarray(depths_m) + BOUNDARY_TOLERANCE_M, side="right")


def steps_at(depths_m: np.ndarray | float, step_m: float) -> np.ndarray:
    """Each of `depths_m`' step (m: a depth, or a length along a line), steps `step_m` (m) apart
    from 0: the whole steps above it, a depth on a step's top in that step (as layers_at's on a
    layer's)."""
    return np.floor((np.asarray(depths_m) + BOUNDARY_TOLERANCE_M) / step_m).astype(np.int64)


def cell_count(depth_m: float, step_m: float) -> int:
    """The cells `step_m` (m) thick from 0 down to `depth_m` (m): the last one holding it, a depth
    on a cell's bottom its last."""
    return math.ceil((depth_m - BOUNDARY_TOLERANCE_M) / step_m)


class Elastic(Model):
    """An elastic material: its shear and compressional velocities (m/s) and density (kg/m³),
    finite, the compressional velocity above the shear velocity·√2 (a positive Poisson's
    ratio)."""

    kind: Literal["elastic"] = "elastic"
    shear_velocity_m_per_s: Positive
    compressional_velocity_m_per_s: Positive
    density_kg_per_m3: Positive

    @model_validator(mode="after")
    def _poisson(self) -> Self:
        if not self.compressional_velocity_m_per_s > self.shear_velocity_m_per_s * math.sqrt(2):
            raise ValueError(
                "compressional_velocity_m_per_s must be above shear_velocity_m_per_s * sqrt(2), "
                "got "
                f"{self.compressional_velocity_m_per_s:g} and {self.shear_velocity_m_per_s:g} m/s"
            )
        return self


class VelocityModel(Model):
    """A column of elastic layers under `position` (its ground; z its elevation), the top layer
    first: each one's thickness (m), shear and compressional velocities (m/s) and, when known,
    its density (kg/m³) and its shear velocity's spread (m/s); None when not known, never made
    up (a dispersion curve tells the densities' ratios at most). Its last layer is the half-space:
    its thickness is how deep it is drawn, 0 when it is not; every other
    layer's is above 0."""

    kind: Literal["column"] = "column"
    thicknesses_m: Float64Array
    shear_velocities_m_per_s: Float64Array
    compressional_velocities_m_per_s: Float64Array
    densities_kg_per_m3: Float64Array | None = None
    shear_velocity_stds_m_per_s: Float64Array | None = None
    position: Coordinate

    @model_validator(mode="after")
    def _layers(self) -> Self:
        columns = {
            "thicknesses_m": self.thicknesses_m,
            "shear_velocities_m_per_s": self.shear_velocities_m_per_s,
            "compressional_velocities_m_per_s": self.compressional_velocities_m_per_s,
        }
        for name, values in (
            ("densities_kg_per_m3", self.densities_kg_per_m3),
            ("shear_velocity_stds_m_per_s", self.shear_velocity_stds_m_per_s),
        ):
            if values is not None:
                columns[name] = values
        if any(values.ndim != 1 for values in columns.values()) or (
            len({values.size for values in columns.values()}) != 1
        ):
            sizes = ", ".join(f"{name} {values.shape}" for name, values in columns.items())
            raise ValueError(f"one value a layer in each column, got {sizes}")
        if self.thicknesses_m.size == 0:
            raise ValueError("a column holds one layer at least")
        if not (np.all(self.thicknesses_m[:-1] > 0) and self.thicknesses_m[-1] >= 0):
            raise ValueError(
                "thicknesses_m must be above 0, the half-space's 0 or more, "
                f"got {self.thicknesses_m.tolist()}"
            )
        for name in (
            "shear_velocities_m_per_s",
            "compressional_velocities_m_per_s",
            "densities_kg_per_m3",
        ):
            if name in columns and not np.all(columns[name] > 0):
                raise ValueError(f"{name} must be above 0, got {columns[name].tolist()}")
        if self.shear_velocity_stds_m_per_s is not None and not np.all(
            self.shear_velocity_stds_m_per_s >= 0
        ):
            raise ValueError(
                f"shear_velocity_stds_m_per_s must be 0 or more, got "
                f"{self.shear_velocity_stds_m_per_s.tolist()}"
            )
        return self

    @property
    def layer_count(self) -> int:
        return self.thicknesses_m.size

    @property
    def depths_m(self) -> np.ndarray:
        """Each layer's bottom, its depth (m) under the ground."""
        return np.cumsum(self.thicknesses_m)

    @property
    def top_depths_m(self) -> np.ndarray:
        """Each layer's top, its depth (m) under the ground: the first at 0, each other where the
        layer above ends."""
        return np.concatenate(([0.0], self.depths_m[:-1]))

    def column(self, position_m: float) -> VelocityModel:
        """As a ground, one column everywhere: this one, under `position_m` (m along a line), its
        elevation and spread kept."""
        return self.replace(position=self.position.replace(x_m=position_m))

    @property
    def span_m(self) -> None:
        """As a ground, it changes nowhere."""
        return None

    def _sample(self, elevations_m: np.ndarray, values: np.ndarray) -> np.ndarray:
        """`values`, one a layer, at `elevations_m`: NaN above the ground only, the half-space's
        below every other layer, however deep."""
        depths_m = self.position.z_m - np.asarray(elevations_m)
        layers = np.minimum(layers_at(self.depths_m, depths_m), values.size - 1)
        sampled = np.full(depths_m.shape, np.nan)
        under = depths_m >= -BOUNDARY_TOLERANCE_M
        sampled[under] = values[layers[under]]
        return sampled

    def sample_shear_velocities(self, elevations_m: np.ndarray) -> np.ndarray:
        return self._sample(elevations_m, self.shear_velocities_m_per_s)

    def sample_compressional_velocities(self, elevations_m: np.ndarray) -> np.ndarray:
        return self._sample(elevations_m, self.compressional_velocities_m_per_s)

    def sample_densities(self, elevations_m: np.ndarray) -> np.ndarray:
        """The densities at `elevations_m`; ValueError when the column holds none."""
        if self.densities_kg_per_m3 is None:
            raise ValueError("the column holds no densities: they are not known")
        return self._sample(elevations_m, self.densities_kg_per_m3)

    def sample_shear_velocity_stds(self, elevations_m: np.ndarray) -> np.ndarray:
        """The shear velocities' spread at `elevations_m`; ValueError when the column holds none."""
        if self.shear_velocity_stds_m_per_s is None:
            raise ValueError("the column holds no spread of its shear velocities")
        return self._sample(elevations_m, self.shear_velocity_stds_m_per_s)


def cells_outside(
    elevations_m: np.ndarray, ground_elevations_m: np.ndarray, floor_elevations_m: np.ndarray
) -> np.ndarray:
    """By column (one a ground and floor elevation) and elevation, the cells above the column's
    ground or below its floor."""
    elevations_m = elevations_m[None, :]
    return (elevations_m > ground_elevations_m[:, None] + CELL_TOLERANCE_M) | (
        elevations_m < floor_elevations_m[:, None] - CELL_TOLERANCE_M
    )


# A velocity grid's arrays by position and elevation.
CELL_FIELDS = (
    "shear_velocities_m_per_s",
    "shear_velocity_stds_m_per_s",
    "compressional_velocities_m_per_s",
    "densities_kg_per_m3",
)


class VelocityGrid(Model):
    """A velocity section on a grid: shear velocities (and their spread, the compressional
    velocities and densities, when sampled) by position and elevation, and each column's ground
    and floor elevations (the floor where its model ends)."""

    HDF5: ClassVar[bool] = True

    kind: Literal["grid"] = "grid"
    positions_m: Float64Array
    elevations_m: Float64Array
    # (positions, elevations), NaN outside its columns, as the three below
    shear_velocities_m_per_s: Annotated[Float32Array, array_schema(2, nullable=True)]
    ground_elevations_m: Float64Array  # per column
    floor_elevations_m: Float64Array  # per column
    shear_velocity_stds_m_per_s: Annotated[Float32Array, array_schema(2, nullable=True)] | None = (
        None
    )
    compressional_velocities_m_per_s: (
        Annotated[Float32Array, array_schema(2, nullable=True)] | None
    ) = None
    densities_kg_per_m3: Annotated[Float32Array, array_schema(2, nullable=True)] | None = None

    @model_validator(mode="after")
    def _on_its_axes(self) -> Self:
        cells = (self.positions_m.size, self.elevations_m.size)
        check_shapes(self, cells, CELL_FIELDS, "positions and elevations")
        check_shapes(self, cells[:1], ("ground_elevations_m", "floor_elevations_m"), "positions")
        return self

    def outside(self) -> np.ndarray:
        """The cells above a column's ground or below its floor (cells_outside)."""
        return cells_outside(self.elevations_m, self.ground_elevations_m, self.floor_elevations_m)

    def column(self, position_m: float) -> VelocityModel:
        """As a ground: under `position_m` (m along the line), a column standing on the grid's
        ground there (straight between its columns', its ends' beyond them), the nearest grid
        column's cells under it down to its floor, each sample the value of the cell below it (as a
        column is sampled), the first reaching up to the ground, its neighbours of equal values one
        layer, the last the half-space (HALF_SPACE_THICKNESS_M thick), its densities the grid's when
        it holds them, none when not. ValueError for a grid without compressional velocities (an
        inverted section's), whose elevations do not fall by one step, or whose nearest column
        holds no cell."""
        if self.compressional_velocities_m_per_s is None:
            raise ValueError(
                "A ground's grid needs compressional velocities as well as shear velocities"
            )
        elevation_steps_m = -np.diff(self.elevations_m)
        if (
            self.elevations_m.size < 2
            or np.any(np.abs(elevation_steps_m - elevation_steps_m[0]) > CELL_TOLERANCE_M)
            or not elevation_steps_m[0] > 0
        ):
            raise ValueError("The grid's elevations must fall by one step from its top down")
        i = int(np.argmin(np.abs(self.positions_m - position_m)))  # the nearest, the first of a tie
        order = np.argsort(self.positions_m, kind="stable")
        ground_elevation_m = float(
            np.interp(position_m, self.positions_m[order], self.ground_elevations_m[order])
        )
        below_ground = self.elevations_m <= ground_elevation_m + CELL_TOLERANCE_M
        inside = ~self.outside()[i] & np.isfinite(self.shear_velocities_m_per_s[i]) & below_ground
        sampled = [self.shear_velocities_m_per_s[i], self.compressional_velocities_m_per_s[i]]
        if self.densities_kg_per_m3 is not None:
            sampled.append(self.densities_kg_per_m3[i])
        if self.shear_velocity_stds_m_per_s is not None:
            sampled.append(self.shear_velocity_stds_m_per_s[i])
        cells = np.stack(sampled)[:, inside].astype(float)
        if cells.shape[1] == 0:
            raise ValueError(f"The grid's column at {float(self.positions_m[i]):g} m holds no cell")
        depth_step_m = float(self.elevations_m[0] - self.elevations_m[1])
        # Neighbours within PROPERTY_MARGIN_FRACTION of each other are one material.
        unlike = ~np.isclose(cells[:, 1:], cells[:, :-1], rtol=PROPERTY_MARGIN_FRACTION, atol=0.0)
        starts = np.flatnonzero(np.r_[True, unlike.any(axis=0)])
        runs = np.diff(np.r_[starts, cells.shape[1]])
        layers = cells[:, starts]
        thicknesses_m = (runs * depth_step_m).tolist()
        if layers.shape[1] == 1:  # one value all the way down: its top cell a layer over its
            thicknesses_m = [depth_step_m, HALF_SPACE_THICKNESS_M]  # half-space
            layers = np.repeat(layers, 2, axis=1)
        thicknesses_m[0] += ground_elevation_m - float(
            self.elevations_m[inside][0]
        )  # up to the ground
        thicknesses_m[-1] = HALF_SPACE_THICKNESS_M
        return VelocityModel(
            thicknesses_m=np.array(thicknesses_m),
            shear_velocities_m_per_s=layers[0],
            compressional_velocities_m_per_s=layers[1],
            densities_kg_per_m3=layers[2] if self.densities_kg_per_m3 is not None else None,
            shear_velocity_stds_m_per_s=layers[-1]
            if self.shear_velocity_stds_m_per_s is not None
            else None,
            position=Coordinate(x_m=position_m, y_m=0.0, z_m=ground_elevation_m),
        )

    @property
    def span_m(self) -> tuple[float, float]:
        """As a ground, the grid's positions: beyond them, its end columns."""
        return float(self.positions_m.min()), float(self.positions_m.max())


class VelocitySection(Model):
    """Columns along a line (VelocityModel), one at least, sorted by their position's x, each x
    once."""

    kind: Literal["section"] = "section"
    models: tuple[VelocityModel, ...]

    @field_validator("models", mode="after")
    @classmethod
    def _by_position(cls, models: tuple[VelocityModel, ...]) -> tuple[VelocityModel, ...]:
        if not models:
            raise ValueError("a section holds one model at least")
        positions_m = [model.position.x_m for model in models]
        return tuple(models[index] for index in position_order(positions_m, "A section's models"))

    @property
    def positions_m(self) -> np.ndarray:
        return np.array([model.position.x_m for model in self.models])

    @property
    def ground_elevations_m(self) -> np.ndarray:
        return np.array([model.position.z_m for model in self.models])

    def column(self, position_m: float) -> VelocityModel:
        """As a ground: under `position_m` (m along the line), the nearest model's layers (the first
        of a tie), placed there (its elevation and spread kept)."""
        nearest = self.models[int(np.argmin(np.abs(self.positions_m - position_m)))]
        return nearest.column(position_m)

    @property
    def span_m(self) -> tuple[float, float]:
        """As a ground, the models' positions: beyond them, its end models."""
        return float(self.positions_m.min()), float(self.positions_m.max())
