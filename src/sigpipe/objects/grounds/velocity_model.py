"""The seismic ground: an elastic material (Elastic), a column of elastic layers under a position
(VelocityModel), columns along a line (VelocitySection) and a section on a grid (VelocityGrid);
in m, m/s and kg/m³. Each of the three is a ground the forward models read (objects.grounds.ground's
Ground): its column under any position along a line."""

import math
from typing import ClassVar, Literal, Self

import numpy as np
from pydantic import Field, field_validator, model_validator

from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.model import Array, Float32Array, Float64Array, Model

# A depth this close to a column's boundary (m: its ground, a layer's bottom) is on it: the sums'
# rounding (0.1 + 0.2 is 0.30000000000000004) decides no side.
BOUNDARY_TOLERANCE_M = 1e-9
# Water's compressional velocity (m/s): below a water table a layer's is at least this, its shear
# velocity as it is.
WATER_COMPRESSIONAL_VELOCITY = 1_500.0
# The thickness (m) a grid's column gives its half-space, which the modes ignore: the 1_000 m of
# sigpipe's own forward model.
HALF_SPACE_THICKNESS = 1_000.0
# A grid's sample this close (m) to a column's ground or floor is on it.
_CELL_TOLERANCE = 1e-3


def layers_at(bottoms: np.ndarray, depths: np.ndarray) -> np.ndarray:
    """Each of `depths`' layer (m under the ground), by the layers' `bottoms` (m, increasing): a
    depth on a bottom belongs to the layer below, past the last bottom to the layers' count."""
    return np.searchsorted(bottoms, np.asarray(depths) + BOUNDARY_TOLERANCE_M, side="right")


class Elastic(Model):
    """An elastic material: its shear and compressional velocities (m/s) and density (kg/m³),
    finite, the compressional velocity above the shear velocity·√2 (a positive Poisson's
    ratio)."""

    kind: Literal["elastic"] = "elastic"
    shear_velocity: float = Field(gt=0, allow_inf_nan=False)
    compressional_velocity: float = Field(gt=0, allow_inf_nan=False)
    density: float = Field(gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _poisson(self) -> Self:
        if not self.compressional_velocity > self.shear_velocity * math.sqrt(2):
            raise ValueError(
                "compressional_velocity must be above shear_velocity * sqrt(2), got "
                f"{self.compressional_velocity:g} and {self.shear_velocity:g} m/s"
            )
        return self


class VelocityModel(Model):
    """A column of elastic layers under `position` (its ground; z its elevation), the top layer
    first: each one's thickness (m), shear and compressional velocities (m/s) and, when known,
    its density (kg/m³) and its shear velocity's spread (m/s); None when not known, never made
    up (a dispersion curve tells the densities' ratios at most). Its last layer is the half-space:
    its thickness is how deep it is drawn, 0 when it is not (as GPDC writes it); every other
    layer's is above 0."""

    thicknesses: Float64Array
    shear_velocities: Float64Array
    compressional_velocities: Float64Array
    densities: Float64Array | None = None
    shear_velocity_stds: Float64Array | None = None
    position: Coordinate

    @model_validator(mode="after")
    def _layers(self) -> Self:
        columns = {
            "thicknesses": self.thicknesses,
            "shear_velocities": self.shear_velocities,
            "compressional_velocities": self.compressional_velocities,
        }
        for name, values in (
            ("densities", self.densities),
            ("shear_velocity_stds", self.shear_velocity_stds),
        ):
            if values is not None:
                columns[name] = values
        if any(values.ndim != 1 for values in columns.values()) or (
            len({values.size for values in columns.values()}) != 1
        ):
            sizes = ", ".join(f"{name} {values.shape}" for name, values in columns.items())
            raise ValueError(f"one value a layer in each column, got {sizes}")
        if self.thicknesses.size == 0:
            raise ValueError("a column holds one layer at least")
        if not (np.all(self.thicknesses[:-1] > 0) and self.thicknesses[-1] >= 0):
            raise ValueError(
                "thicknesses must be above 0, the half-space's 0 or more, "
                f"got {self.thicknesses.tolist()}"
            )
        for name in ("shear_velocities", "compressional_velocities", "densities"):
            if name in columns and not np.all(columns[name] > 0):
                raise ValueError(f"{name} must be above 0, got {columns[name].tolist()}")
        if self.shear_velocity_stds is not None and not np.all(self.shear_velocity_stds >= 0):
            raise ValueError(
                f"shear_velocity_stds must be 0 or more, got {self.shear_velocity_stds.tolist()}"
            )
        return self

    @property
    def layer_count(self) -> int:
        return self.thicknesses.size

    @property
    def depths(self) -> np.ndarray:
        """Each layer's bottom, its depth (m) under the ground."""
        return np.cumsum(self.thicknesses)

    def column(self, position: float) -> VelocityModel:
        """As a ground, one column everywhere: this one, under `position` (m along a line), its
        elevation and spread kept."""
        return self.replace(position=self.position.replace(x=position))

    @property
    def span(self) -> None:
        """As a ground, it changes nowhere."""
        return None

    @property
    def slowest_shear_velocity(self) -> float:
        return float(self.shear_velocities.min())

    def with_water_table(self, water_table_depth: float) -> VelocityModel:
        """This column with its water table `water_table_depth` (m) under its ground: the layer the
        table crosses split there, its compressional velocity at least WATER_COMPRESSIONAL_VELOCITY
        from there down, its shear velocity, density and spread as they are (or not known)."""
        if not water_table_depth >= 0:
            raise ValueError(f"The water table's depth must be >= 0, got {water_table_depth}")
        spreads = self.shear_velocity_stds
        densities = self.densities
        rows: list[tuple[float, float, float, float, float]] = []
        top_depth = 0.0
        for i in range(self.layer_count):
            thickness = float(self.thicknesses[i])
            shear_velocity = float(self.shear_velocities[i])
            compressional_velocity = float(self.compressional_velocities[i])
            density = math.nan if densities is None else float(densities[i])
            spread = 0.0 if spreads is None else float(spreads[i])
            is_half_space = i == self.layer_count - 1
            bottom_depth = math.inf if is_half_space else top_depth + thickness
            wet = max(compressional_velocity, WATER_COMPRESSIONAL_VELOCITY)
            if bottom_depth <= water_table_depth + BOUNDARY_TOLERANCE_M:  # above the table
                rows.append((thickness, shear_velocity, compressional_velocity, density, spread))
            elif top_depth >= water_table_depth - BOUNDARY_TOLERANCE_M:  # below it
                rows.append((thickness, shear_velocity, wet, density, spread))
            else:  # the table crosses it: split there (the half-space's lower part keeps its own)
                above = water_table_depth - top_depth
                rows.append((above, shear_velocity, compressional_velocity, density, spread))
                below = thickness if is_half_space else bottom_depth - water_table_depth
                rows.append((below, shear_velocity, wet, density, spread))
            top_depth = bottom_depth
        thicknesses, shear_velocities, compressional_velocities, wet_densities, stds = map(
            np.array, zip(*rows, strict=True)
        )
        return VelocityModel(
            thicknesses=thicknesses,
            shear_velocities=shear_velocities,
            compressional_velocities=compressional_velocities,
            densities=None if densities is None else wet_densities,
            shear_velocity_stds=None if spreads is None else stds,
            position=self.position,
        )

    def _sample(self, elevations: np.ndarray, values: np.ndarray) -> np.ndarray:
        """`values`, one a layer, at `elevations`: NaN above the ground only, the half-space's
        below every other layer, however deep."""
        depths = self.position.z - np.asarray(elevations)
        layers = np.minimum(layers_at(self.depths, depths), values.size - 1)
        sampled = np.full(depths.shape, np.nan)
        under = depths >= -BOUNDARY_TOLERANCE_M
        sampled[under] = values[layers[under]]
        return sampled

    def sample_shear_velocities(self, elevations: np.ndarray) -> np.ndarray:
        return self._sample(elevations, self.shear_velocities)

    def sample_compressional_velocities(self, elevations: np.ndarray) -> np.ndarray:
        return self._sample(elevations, self.compressional_velocities)

    def sample_densities(self, elevations: np.ndarray) -> np.ndarray:
        """The densities at `elevations`; ValueError when the column holds none."""
        if self.densities is None:
            raise ValueError("the column holds no densities: they are not known")
        return self._sample(elevations, self.densities)

    def sample_shear_velocity_stds(self, elevations: np.ndarray) -> np.ndarray:
        """The shear velocities' spread at `elevations`; ValueError when the column holds none."""
        if self.shear_velocity_stds is None:
            raise ValueError("the column holds no spread of its shear velocities")
        return self._sample(elevations, self.shear_velocity_stds)


class VelocityGrid(Model):
    """A velocity section on a grid: shear velocities (and their spread, the compressional
    velocities and densities, when sampled) by position and elevation, and each column's ground
    and floor elevations (the floor where its model ends)."""

    HDF5: ClassVar[bool] = True

    positions: Array
    elevations: Array
    shear_velocities: Float32Array  # (positions, elevations)
    ground_elevations: Array  # per column
    floor_elevations: Array  # per column
    shear_velocity_stds: Float32Array | None = None
    compressional_velocities: Float32Array | None = None
    densities: Float32Array | None = None

    def outside(self) -> np.ndarray:
        """The cells above a column's ground or below its floor."""
        elevations = self.elevations[None, :]
        return (elevations > self.ground_elevations[:, None] + _CELL_TOLERANCE) | (
            elevations < self.floor_elevations[:, None] - _CELL_TOLERANCE
        )

    def column(self, position: float) -> VelocityModel:
        """As a ground: under `position` (m along the line), a column standing on the grid's ground
        there (straight between its columns', its ends' beyond them), the nearest grid column's
        cells under it down to its floor, each sample the value of the cell below it (as a column
        is sampled), the first reaching up to the ground, its neighbours of equal values one
        layer, the last the half-space (HALF_SPACE_THICKNESS thick), its densities the grid's when
        it holds them, none when not. ValueError for a grid without compressional velocities (an
        inverted section's), whose elevations do not fall by one step, or whose nearest column
        holds no cell."""
        if self.compressional_velocities is None:
            raise ValueError(
                "A ground's grid needs compressional velocities as well as shear velocities"
            )
        steps = -np.diff(self.elevations)
        if self.elevations.size < 2 or not np.allclose(steps, steps[0]) or not steps[0] > 0:
            raise ValueError("The grid's elevations must fall by one step from its top down")
        i = int(np.argmin(np.abs(self.positions - position)))  # the nearest, the first of a tie
        order = np.argsort(self.positions, kind="stable")
        ground_elevation = float(
            np.interp(position, self.positions[order], self.ground_elevations[order])
        )
        below_ground = self.elevations <= ground_elevation + _CELL_TOLERANCE
        inside = ~self.outside()[i] & np.isfinite(self.shear_velocities[i]) & below_ground
        sampled = [self.shear_velocities[i], self.compressional_velocities[i]]
        if self.densities is not None:
            sampled.append(self.densities[i])
        cells = np.stack(sampled)[:, inside].astype(float)
        if cells.shape[1] == 0:
            raise ValueError(f"The grid's column at {float(self.positions[i]):g} m holds no cell")
        depth_step = float(self.elevations[0] - self.elevations[1])
        starts = np.flatnonzero(np.r_[True, (np.diff(cells, axis=1) != 0).any(axis=0)])
        runs = np.diff(np.r_[starts, cells.shape[1]])
        layers = cells[:, starts]
        thicknesses = (runs * depth_step).tolist()
        if layers.shape[1] == 1:  # one value all the way down: its top cell a layer over its
            thicknesses = [depth_step, HALF_SPACE_THICKNESS]  # half-space
            layers = np.repeat(layers, 2, axis=1)
        thicknesses[0] += ground_elevation - float(self.elevations[inside][0])  # up to the ground
        thicknesses[-1] = HALF_SPACE_THICKNESS
        return VelocityModel(
            thicknesses=np.array(thicknesses),
            shear_velocities=layers[0],
            compressional_velocities=layers[1],
            densities=layers[2] if self.densities is not None else None,
            shear_velocity_stds=np.zeros(len(thicknesses)),
            position=Coordinate(x=position, y=0.0, z=ground_elevation),
        )

    @property
    def span(self) -> tuple[float, float]:
        """As a ground, the grid's positions: beyond them, its end columns."""
        return float(self.positions.min()), float(self.positions.max())

    @property
    def slowest_shear_velocity(self) -> float:
        """Its cells' slowest shear velocity, between each column's ground and floor."""
        inside = ~self.outside() & np.isfinite(self.shear_velocities)
        return float(self.shear_velocities[inside].min())


class VelocitySection(Model):
    """Columns along a line (VelocityModel), one at least, sorted by their position's x, each x
    once."""

    models: tuple[VelocityModel, ...]

    @field_validator("models", mode="after")
    @classmethod
    def _by_position(cls, models: tuple[VelocityModel, ...]) -> tuple[VelocityModel, ...]:
        if not models:
            raise ValueError("a section holds one model at least")
        positions = [model.position.x for model in models]
        if len(set(positions)) != len(positions):
            raise ValueError(f"a section holds one model a position, got positions x {positions}")
        return tuple(sorted(models, key=lambda model: model.position.x))

    @property
    def positions(self) -> np.ndarray:
        return np.array([model.position.x for model in self.models])

    @property
    def ground_elevations(self) -> np.ndarray:
        return np.array([model.position.z for model in self.models])

    def column(self, position: float) -> VelocityModel:
        """As a ground: under `position` (m along the line), the nearest model's layers (the first
        of a tie), placed there (its elevation and spread kept)."""
        nearest = self.models[int(np.argmin(np.abs(self.positions - position)))]
        return nearest.column(position)

    @property
    def span(self) -> tuple[float, float]:
        """As a ground, the models' positions: beyond them, its end models."""
        return float(self.positions.min()), float(self.positions.max())

    @property
    def slowest_shear_velocity(self) -> float:
        return min(model.slowest_shear_velocity for model in self.models)
