"""The seismic ground: an elastic material (Elastic), a column of elastic layers under a position
(VelocityModel), columns along a line (VelocitySection) and a section on a grid (VelocityGrid);
in m, m/s and kg/m³."""

import math
from typing import ClassVar, Literal, Self

import numpy as np
from pydantic import Field, field_validator, model_validator
from scipy.interpolate import PchipInterpolator

from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.model import Array, Float64Array, Model


class Elastic(Model):
    """An elastic material: its Vs and Vp (m/s) and density (kg/m³), finite, Vp above Vs·√2 (a
    positive Poisson's ratio)."""

    kind: Literal["elastic"] = "elastic"
    vs: float = Field(gt=0, allow_inf_nan=False)
    vp: float = Field(gt=0, allow_inf_nan=False)
    rho: float = Field(gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _poisson(self) -> Self:
        if not self.vp > self.vs * math.sqrt(2):
            raise ValueError(
                f"vp must be above vs * sqrt(2), got vp {self.vp:g} and vs {self.vs:g} m/s"
            )
        return self


class VelocityModel(Model):
    """A column of elastic layers under `position` (its ground; z its elevation), the top layer
    first: each one's thickness (m), Vs and Vp (m/s), density (kg/m³) and, when known, its Vs's
    spread (`vs_std`, m/s). Its last layer is the half-space: its thickness is how deep it is
    drawn, 0 when it is not (as GPDC writes it); every other layer's is above 0."""

    thickness: Float64Array
    vs: Float64Array
    vp: Float64Array
    rho: Float64Array
    vs_std: Float64Array | None = None
    position: Coordinate = Coordinate(x=0.0, y=0.0, z=0.0)

    @model_validator(mode="after")
    def _layers(self) -> Self:
        columns = {"thickness": self.thickness, "vs": self.vs, "vp": self.vp, "rho": self.rho}
        if self.vs_std is not None:
            columns["vs_std"] = self.vs_std
        if any(values.ndim != 1 for values in columns.values()) or (
            len({values.size for values in columns.values()}) != 1
        ):
            sizes = ", ".join(f"{name} {values.shape}" for name, values in columns.items())
            raise ValueError(f"one value a layer in each column, got {sizes}")
        if self.thickness.size == 0:
            raise ValueError("a column holds one layer at least")
        if not (np.all(self.thickness[:-1] > 0) and self.thickness[-1] >= 0):
            raise ValueError(
                "thickness must be above 0, the half-space's 0 or more, "
                f"got {self.thickness.tolist()}"
            )
        for name in ("vs", "vp", "rho"):
            if not np.all(columns[name] > 0):
                raise ValueError(f"{name} must be above 0, got {columns[name].tolist()}")
        if self.vs_std is not None and not np.all(self.vs_std >= 0):
            raise ValueError(f"vs_std must be 0 or more, got {self.vs_std.tolist()}")
        return self

    @property
    def n_layers(self) -> int:
        return self.thickness.size

    @property
    def depths(self) -> np.ndarray:
        """Each layer's bottom, its depth (m) under the ground."""
        return np.cumsum(self.thickness)

    def _sample(self, elevations: np.ndarray, values: np.ndarray) -> np.ndarray:
        """`values`, one a layer, at `elevations` (float32): NaN above the ground only, the
        half-space's below every other layer, however deep."""
        elevations = np.asarray(elevations, dtype=np.float32)
        depths = self.position.z - elevations
        bottoms = np.cumsum(np.asarray(self.thickness, dtype=np.float32))
        index = np.minimum(np.searchsorted(bottoms, depths, side="right"), values.size - 1)
        sampled = np.full(elevations.shape, np.nan, dtype=np.float32)
        under = depths >= 0
        sampled[under] = np.asarray(values, dtype=np.float32)[index[under]]
        return sampled

    def sample_vs(self, elevations: np.ndarray) -> np.ndarray:
        return self._sample(elevations, self.vs)

    def sample_vp(self, elevations: np.ndarray) -> np.ndarray:
        return self._sample(elevations, self.vp)

    def sample_rho(self, elevations: np.ndarray) -> np.ndarray:
        return self._sample(elevations, self.rho)

    def sample_vs_std(self, elevations: np.ndarray) -> np.ndarray:
        """Vs's spread at `elevations`; ValueError when the column holds no spread."""
        if self.vs_std is None:
            raise ValueError("the column holds no spread of its Vs")
        return self._sample(elevations, self.vs_std)

    def _transition_depths(self) -> np.ndarray:
        """Depths of layer centers and layer-boundary midpoints, from the surface down."""
        depths = [0.0]
        for i, thickness in enumerate(self.thickness.tolist()):
            depths.append(depths[-1] + thickness / 2)
            if i == self.n_layers - 1:
                break
            depths.append(depths[-1] + thickness / 2)
        return np.array(depths, dtype=np.float64)

    def _transition_values(self, values: np.ndarray) -> np.ndarray:
        """Values at layer centers, with boundaries softened to the average of adjacent layers."""
        listed = values.tolist()
        profile = [listed[0]]
        for i in range(self.n_layers):
            profile.append(listed[i])
            if i == self.n_layers - 1:
                break
            profile.append((listed[i] + listed[i + 1]) / 2)
        return np.array(profile, dtype=np.float64)

    def smoothed(self, dz: float, depth_max: float) -> VelocityModel:
        """
        Resample the blocky layered model onto a continuous, uniform-dz depth profile.

        Layer boundaries are softened by averaging adjacent layers, then the
        profile is extended flat down to depth_max and interpolated with a
        shape-preserving PCHIP spline (stays within the local data range --
        unlike a natural cubic spline, it can't ring/overshoot past nearby
        control points on sharp, tightly-spaced layer contrasts). The half-space
        must be drawn (a thickness above 0): its middle is one of the profile's points.
        """
        if self.thickness[-1] == 0:
            raise ValueError("a column is smoothed with its half-space drawn (a thickness above 0)")
        depths = self._transition_depths()
        columns = {"vs": self.vs, "vp": self.vp, "rho": self.rho, "vs_std": self.vs_std}
        profiles = {
            name: self._transition_values(values)
            for name, values in columns.items()
            if values is not None
        }

        if depths[-1] < depth_max:
            extra_depths = np.arange(depths[-1] + dz, depth_max, dz)
            extra_depths = np.append(extra_depths, depth_max)
            depths = np.concatenate((depths, extra_depths))
            pad = np.ones_like(extra_depths)
            profiles = {key: np.concatenate((p, pad * p[-1])) for key, p in profiles.items()}

        smooth_depths = np.arange(depths[0], depths[-1], dz)
        smoothed = {key: PchipInterpolator(depths, p)(smooth_depths) for key, p in profiles.items()}
        return VelocityModel(
            thickness=np.full(smooth_depths.shape[0], dz),
            position=self.position,
            **smoothed,
        )


class VelocityGrid(Model):
    """A velocity section on a grid: Vs (and its spread, Vp and density, when sampled) by
    position and elevation, and each column's ground and floor (the elevation its model ends
    at)."""

    HDF5: ClassVar[bool] = True

    positions: Array
    elevations: Array
    vs: Array  # (positions, elevations)
    ground: Array  # per column
    floor: Array  # per column
    vs_std: Array | None = None
    vp: Array | None = None
    rho: Array | None = None

    def outside(self) -> np.ndarray:
        """The cells above a column's ground or below its floor."""
        z = self.elevations[None, :]
        return (z > self.ground[:, None] + 1e-3) | (z < self.floor[:, None] - 1e-3)


class VelocitySection(Model):
    """Columns along a line (VelocityModel), one at least, sorted by their position's x, each x
    once."""

    models: tuple[VelocityModel, ...]

    @field_validator("models", mode="after")
    @classmethod
    def _by_x(cls, models: tuple[VelocityModel, ...]) -> tuple[VelocityModel, ...]:
        if not models:
            raise ValueError("a section holds one model at least")
        xs = [model.position.x for model in models]
        if len(set(xs)) != len(xs):
            raise ValueError(f"a section holds one model a position, got positions x {xs}")
        return tuple(sorted(models, key=lambda model: model.position.x))

    @property
    def xs(self) -> np.ndarray:
        return np.array([model.position.x for model in self.models], dtype=np.float32)

    @property
    def topography(self) -> np.ndarray:
        return np.array([model.position.z for model in self.models], dtype=np.float32)

    def to_grid(self, dz: float | None = None, dx: float | None = None) -> VelocityGrid:
        """The section on a grid `dz` m by `dx` m (by default a hundredth of the thinnest layer
        drawn and of the closest models' spacing), from the highest ground to the deepest floor:
        each column its nearest model's values; a spread where every model holds one."""
        profile_xs = self.xs
        if dx is None:
            if len(profile_xs) < 2:
                raise ValueError("dx must be given when there is only one profile")
            dx = float(np.min(np.diff(profile_xs))) / 100

        min_thickness = min(
            float(np.min(model.thickness[model.thickness > 0])) for model in self.models
        )
        if dz is None:
            dz = min_thickness / 100
        if dz > min_thickness:
            raise ValueError(
                f"dz ({dz}) must be smaller than the minimum layer thickness ({min_thickness})"
            )

        tops = [model.position.z for model in self.models]
        bases = [
            model.position.z - float(np.sum(np.asarray(model.thickness, dtype=np.float32)))
            for model in self.models
        ]
        top = max(tops)
        bottom = min(bases)
        nz = int(np.floor((top - bottom) / dz)) + 1
        zs = (top - np.arange(nz, dtype=np.float32) * dz).astype(np.float32)
        nx = int(np.floor((profile_xs.max() - profile_xs.min()) / dx)) + 1
        xs = (profile_xs.min() + np.arange(nx, dtype=np.float32) * dx).astype(np.float32)
        nearest = np.abs(xs[:, None] - profile_xs[None, :]).argmin(axis=1)

        def sampled(name: str) -> np.ndarray:
            columns = [getattr(model, f"sample_{name}")(zs) for model in self.models]
            return np.array(columns, dtype=np.float32)[nearest]

        spread = all(model.vs_std is not None for model in self.models)
        return VelocityGrid(
            positions=xs,
            elevations=zs,
            vs=sampled("vs"),
            ground=np.asarray(tops, dtype=np.float32)[nearest],
            floor=np.asarray(bases, dtype=np.float32)[nearest],
            vs_std=sampled("vs_std") if spread else None,
            vp=sampled("vp"),
            rho=sampled("rho"),
        )
