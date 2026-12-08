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
WATER_COMPRESSIONAL_VELOCITY_M_PER_S = 1_500.0
# The thickness (m) a grid's column gives its half-space, which the modes ignore: the 1_000 m of
# sigpipe's own forward model.
HALF_SPACE_THICKNESS_M = 1_000.0
# A grid's sample this close (m) to a column's ground or floor is on it.
_CELL_TOLERANCE_M = 1e-3


def layers_at(bottoms_m: np.ndarray, depths_m: np.ndarray) -> np.ndarray:
    """Each of `depths_m`' layer (m under the ground), by the layers' `bottoms_m` (m, increasing): a
    depth on a bottom belongs to the layer below, past the last bottom to the layers' count."""
    return np.searchsorted(bottoms_m, np.asarray(depths_m) + BOUNDARY_TOLERANCE_M, side="right")


class Elastic(Model):
    """An elastic material: its shear and compressional velocities (m/s) and density (kg/m³),
    finite, the compressional velocity above the shear velocity·√2 (a positive Poisson's
    ratio)."""

    kind: Literal["elastic"] = "elastic"
    shear_velocity_m_per_s: float = Field(gt=0, allow_inf_nan=False)
    compressional_velocity_m_per_s: float = Field(gt=0, allow_inf_nan=False)
    density_kg_per_m3: float = Field(gt=0, allow_inf_nan=False)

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
    its thickness is how deep it is drawn, 0 when it is not (as GPDC writes it); every other
    layer's is above 0."""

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

    def column(self, position_m: float) -> VelocityModel:
        """As a ground, one column everywhere: this one, under `position_m` (m along a line), its
        elevation and spread kept."""
        return self.replace(position=self.position.replace(x_m=position_m))

    @property
    def span_m(self) -> None:
        """As a ground, it changes nowhere."""
        return None

    @property
    def slowest_shear_velocity_m_per_s(self) -> float:
        return float(self.shear_velocities_m_per_s.min())

    def with_water_table(self, water_table_depth_m: float) -> VelocityModel:
        """This column with its water table `water_table_depth_m` (m) under its ground: the layer
        the table crosses split there, its compressional velocity at least
        WATER_COMPRESSIONAL_VELOCITY_M_PER_S from there down, its shear velocity, density and spread
        as they are (or not known)."""
        if not water_table_depth_m >= 0:
            raise ValueError(f"The water table's depth must be >= 0, got {water_table_depth_m}")
        spreads = self.shear_velocity_stds_m_per_s
        densities_kg_per_m3 = self.densities_kg_per_m3
        rows: list[tuple[float, float, float, float, float]] = []
        top_depth_m = 0.0
        for i in range(self.layer_count):
            thickness_m = float(self.thicknesses_m[i])
            shear_velocity_m_per_s = float(self.shear_velocities_m_per_s[i])
            compressional_velocity_m_per_s = float(self.compressional_velocities_m_per_s[i])
            density_kg_per_m3 = (
                math.nan if densities_kg_per_m3 is None else float(densities_kg_per_m3[i])
            )
            spread = 0.0 if spreads is None else float(spreads[i])
            is_half_space = i == self.layer_count - 1
            bottom_depth_m = math.inf if is_half_space else top_depth_m + thickness_m
            wet = max(compressional_velocity_m_per_s, WATER_COMPRESSIONAL_VELOCITY_M_PER_S)
            if bottom_depth_m <= water_table_depth_m + BOUNDARY_TOLERANCE_M:  # above the table
                rows.append(
                    (
                        thickness_m,
                        shear_velocity_m_per_s,
                        compressional_velocity_m_per_s,
                        density_kg_per_m3,
                        spread,
                    )
                )
            elif top_depth_m >= water_table_depth_m - BOUNDARY_TOLERANCE_M:  # below it
                rows.append((thickness_m, shear_velocity_m_per_s, wet, density_kg_per_m3, spread))
            else:  # the table crosses it: split there (the half-space's lower part keeps its own)
                above = water_table_depth_m - top_depth_m
                rows.append(
                    (
                        above,
                        shear_velocity_m_per_s,
                        compressional_velocity_m_per_s,
                        density_kg_per_m3,
                        spread,
                    )
                )
                below = thickness_m if is_half_space else bottom_depth_m - water_table_depth_m
                rows.append((below, shear_velocity_m_per_s, wet, density_kg_per_m3, spread))
            top_depth_m = bottom_depth_m
        (
            thicknesses_m,
            shear_velocities_m_per_s,
            compressional_velocities_m_per_s,
            wet_densities_kg_per_m3,
            stds,
        ) = map(np.array, zip(*rows, strict=True))
        return VelocityModel(
            thicknesses_m=thicknesses_m,
            shear_velocities_m_per_s=shear_velocities_m_per_s,
            compressional_velocities_m_per_s=compressional_velocities_m_per_s,
            densities_kg_per_m3=None if densities_kg_per_m3 is None else wet_densities_kg_per_m3,
            shear_velocity_stds_m_per_s=None if spreads is None else stds,
            position=self.position,
        )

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


class VelocityGrid(Model):
    """A velocity section on a grid: shear velocities (and their spread, the compressional
    velocities and densities, when sampled) by position and elevation, and each column's ground
    and floor elevations (the floor where its model ends)."""

    HDF5: ClassVar[bool] = True

    positions_m: Array
    elevations_m: Array
    shear_velocities_m_per_s: Float32Array  # (positions, elevations)
    ground_elevations_m: Array  # per column
    floor_elevations_m: Array  # per column
    shear_velocity_stds_m_per_s: Float32Array | None = None
    compressional_velocities_m_per_s: Float32Array | None = None
    densities_kg_per_m3: Float32Array | None = None

    def outside(self) -> np.ndarray:
        """The cells above a column's ground or below its floor."""
        elevations_m = self.elevations_m[None, :]
        return (elevations_m > self.ground_elevations_m[:, None] + _CELL_TOLERANCE_M) | (
            elevations_m < self.floor_elevations_m[:, None] - _CELL_TOLERANCE_M
        )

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
            or not np.allclose(elevation_steps_m, elevation_steps_m[0])
            or not elevation_steps_m[0] > 0
        ):
            raise ValueError("The grid's elevations must fall by one step from its top down")
        i = int(np.argmin(np.abs(self.positions_m - position_m)))  # the nearest, the first of a tie
        order = np.argsort(self.positions_m, kind="stable")
        ground_elevation_m = float(
            np.interp(position_m, self.positions_m[order], self.ground_elevations_m[order])
        )
        below_ground = self.elevations_m <= ground_elevation_m + _CELL_TOLERANCE_M
        inside = ~self.outside()[i] & np.isfinite(self.shear_velocities_m_per_s[i]) & below_ground
        sampled = [self.shear_velocities_m_per_s[i], self.compressional_velocities_m_per_s[i]]
        if self.densities_kg_per_m3 is not None:
            sampled.append(self.densities_kg_per_m3[i])
        cells = np.stack(sampled)[:, inside].astype(float)
        if cells.shape[1] == 0:
            raise ValueError(f"The grid's column at {float(self.positions_m[i]):g} m holds no cell")
        depth_step_m = float(self.elevations_m[0] - self.elevations_m[1])
        starts = np.flatnonzero(np.r_[True, (np.diff(cells, axis=1) != 0).any(axis=0)])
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
            shear_velocity_stds_m_per_s=np.zeros(len(thicknesses_m)),
            position=Coordinate(x_m=position_m, y_m=0.0, z_m=ground_elevation_m),
        )

    @property
    def span_m(self) -> tuple[float, float]:
        """As a ground, the grid's positions: beyond them, its end columns."""
        return float(self.positions_m.min()), float(self.positions_m.max())

    @property
    def slowest_shear_velocity_m_per_s(self) -> float:
        """Its cells' slowest shear velocity, between each column's ground and floor."""
        inside = ~self.outside() & np.isfinite(self.shear_velocities_m_per_s)
        return float(self.shear_velocities_m_per_s[inside].min())


class VelocitySection(Model):
    """Columns along a line (VelocityModel), one at least, sorted by their position's x, each x
    once."""

    models: tuple[VelocityModel, ...]

    @field_validator("models", mode="after")
    @classmethod
    def _by_position(cls, models: tuple[VelocityModel, ...]) -> tuple[VelocityModel, ...]:
        if not models:
            raise ValueError("a section holds one model at least")
        positions_m = [model.position.x_m for model in models]
        if len(set(positions_m)) != len(positions_m):
            raise ValueError(f"a section holds one model a position, got positions x {positions_m}")
        return tuple(sorted(models, key=lambda model: model.position.x_m))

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

    @property
    def slowest_shear_velocity_m_per_s(self) -> float:
        return min(model.slowest_shear_velocity_m_per_s for model in self.models)
