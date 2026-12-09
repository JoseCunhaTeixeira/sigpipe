"""A section drawn by hand along a line (Shapes): its regions, each of one material (elastic: its
shear and compressional velocities and density; or a soil, of a type or of its own properties),
over a background ground, under its surface and its water table. How they are painted on a grid
and sampled: sigpipe.algorithms.grounds.drawing.

- x is along the line and depth down from the section's top (m), level.
- A curve across the section (a layer's base, the surface, the water table) is the line through
  its points in order of x, straight or smooth (the monotone cubic through them, PCHIP, which
  never passes beyond its points' depths), flat past its ends.
- A layer holds the ground from the section's top down to its base; a sample on its base is
  below it.
- A body holds the inside of its outline: through its points in order and closed, straight or
  smooth (the closed centripetal Catmull-Rom curve through them); or a circle's, an ellipse's or
  a rectangle's, turned by its angle (clockwise as drawn, depth down).
- The water table is the soils' only: it lies under the surface, and a soil needs one. An elastic
  material is dry, whatever its depth: its values are those drawn."""

from itertools import pairwise
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from sigpipe.objects.grounds.ground import AnyGround, GridFile, SectionFile
from sigpipe.objects.grounds.petro_model import Soil
from sigpipe.objects.grounds.velocity_model import Elastic, VelocityGrid, VelocityModel
from sigpipe.objects.model import Finite, Model, NonNegative, Positive

# A point of a region: x along the line and depth (m).
type Point = tuple[float, float]
# A curve's or an outline's points, as drawn: (x, depth) each, in m.
type Points = tuple[tuple[Finite, NonNegative], ...]

type Material = Annotated[Elastic | Soil, Field(discriminator="kind")]


class Region(Model):
    """What every region of a drawn section has: its `name` and its `material`."""

    name: str = Field(min_length=1)
    material: Material


class Layer(Region):
    """A layer down to its base through its `points_m` (x, depth; one at least, x increasing),
    straight or `smooth`."""

    kind: Literal["layer"] = "layer"
    points_m: Points
    smooth: bool = False

    @model_validator(mode="after")
    def _a_base(self) -> Self:
        _along_the_line(self.points_m, "A layer")
        return self


class SectionCurve(Model):
    """A curve across the section through its `points_m` (x, depth; one at least, x increasing),
    straight or `smooth`: its surface."""

    points_m: Points
    smooth: bool = False

    @model_validator(mode="after")
    def _a_curve(self) -> Self:
        _along_the_line(self.points_m, "A curve")
        return self


class WaterTable(SectionCurve):
    """The water table, a curve across the section: the soils' saturation is read from it."""


class Body(Region):
    """A body inside the outline through its `points_m` (x, depth; three at least, each other
    than the one before it), straight or `smooth`."""

    kind: Literal["body"] = "body"
    points_m: Points
    smooth: bool = False

    @model_validator(mode="after")
    def _an_outline(self) -> Self:
        if len(self.points_m) < 3:
            raise ValueError(f"A body needs 3 points at least, got {len(self.points_m)}")
        if any(a == b for a, b in pairwise((*self.points_m, self.points_m[0]))):
            raise ValueError(
                f"A body's outline must not pass a point twice in a row: {self.points_m}"
            )
        return self


class Circle(Region):
    """A circle around its `center_m` (x, depth), `radius_m` m."""

    kind: Literal["circle"] = "circle"
    center_m: tuple[Finite, Finite]
    radius_m: Positive


class Ellipse(Region):
    """An ellipse around its `center_m` (x, depth), its `radii_m` across and down before it is
    turned by `angle_degrees`."""

    kind: Literal["ellipse"] = "ellipse"
    center_m: tuple[Finite, Finite]
    radii_m: tuple[Positive, Positive]
    angle_degrees: Finite = 0.0


class Rectangle(Region):
    """A rectangle around its `center_m` (x, depth), its `size_m` across and down before it is
    turned by `angle_degrees`."""

    kind: Literal["rectangle"] = "rectangle"
    center_m: tuple[Finite, Finite]
    size_m: tuple[Positive, Positive]
    angle_degrees: Finite = 0.0


type AnyRegion = Annotated[Layer | Body | Circle | Ellipse | Rectangle, Field(discriminator="kind")]


class Shapes(Model):
    """A drawn section: over `span_m` (m along the line, its start and end) and `depth_m` deep,
    on a grid of `cell_m` (m across and down); its `regions`, the first on top, over its
    `background` (a grid's or a section's file, its path relative to the drawing's folder; None:
    none); its `surface` (None: the section's top), a cell above its bottom at least, and its
    `water_table` (None: none)."""

    span_m: tuple[Finite, Finite]
    depth_m: Positive
    cell_m: tuple[Positive, Positive]
    background: Annotated[GridFile | SectionFile, Field(discriminator="kind")] | None = None
    regions: tuple[AnyRegion, ...] = ()
    surface: SectionCurve | None = None
    water_table: WaterTable | None = None

    @model_validator(mode="after")
    def _a_grid(self) -> Self:
        (start_m, end_m), (across_m, down_m) = self.span_m, self.cell_m
        if not end_m - start_m >= across_m:
            raise ValueError(
                f"span_m must be (start, end), a cell across at least, got {self.span_m}"
            )
        if not self.depth_m >= 2 * down_m:
            raise ValueError(
                f"depth_m must hold two cells down at least, got {self.depth_m:g} m for cells "
                f"{down_m:g} m down"
            )
        if self.surface is not None:
            deepest_m = max(depth_m for _, depth_m in self.surface.points_m)
            if not deepest_m <= self.depth_m - down_m:
                raise ValueError(
                    f"The surface must lie a cell above the section's bottom at least, got a "
                    f"point {deepest_m:g} m down in a section {self.depth_m:g} m deep"
                )
        return self

    @model_validator(mode="after")
    def _a_water_table(self) -> Self:
        soils = [region.name for region in self.regions if isinstance(region.material, Soil)]
        if self.water_table is None and soils:
            raise ValueError(
                f"Soils take their velocities from the water table: draw one ({', '.join(soils)} "
                f"{'is a soil' if len(soils) == 1 else 'are soils'})"
            )
        if self.water_table is not None and not soils:
            raise ValueError(
                "The water table is the soils' only: no region is a soil, so nothing reads it; "
                "leave it out, or make a region a soil"
            )
        return self


class DrawingFile(Model):
    """A ground drawn by hand, its file (Shapes, saved as its JSON): `path`, relative to whatever
    names the file (a line's description) or absolute."""

    kind: Literal["drawing"] = "drawing"
    path: Path

    def read(self) -> Shapes:
        """The drawing the file holds."""
        return Shapes.load(self.path)


class DrawnGround(Model):
    """A drawing as a ground: its `shapes`, which a full-wave mesh follows (its regions, its
    surface and its water table), and the `grid` they paint (sigpipe.algorithms.grounds.drawing's
    cells_grid), which a column, the span and the slowest shear velocity are read from and a mesh
    reads where no region holds."""

    shapes: Shapes
    grid: VelocityGrid

    def column(self, position_m: float) -> VelocityModel:
        """As a ground: the painted grid's column under `position_m` (m along the line)."""
        return self.grid.column(position_m)

    @property
    def span_m(self) -> tuple[float, float]:
        """As a ground, the painted grid's positions: beyond them, its end columns."""
        return self.grid.span_m

    @property
    def slowest_shear_velocity_m_per_s(self) -> float:
        return self.grid.slowest_shear_velocity_m_per_s


# Any ground a forward model takes: a ground of one of AnyGround's kinds, or a drawing.
type ModelledGround = AnyGround | DrawnGround


def _along_the_line(points_m: Points, what: str) -> None:
    """ValueError unless `points_m` (of `what`) are one at least, x increasing."""
    if not points_m:
        raise ValueError(f"{what} needs 1 point at least, got none")
    if any(b[0] <= a[0] for a, b in pairwise(points_m)):
        raise ValueError(f"{what}'s points must go along the line, x increasing, got {points_m}")


class GridPicture(Model):
    """A drawing's grid as a display draws it: its shear velocities (m/s) a PNG (`png`, a data
    URL), a pixel a cell, the surface on top, grey from `min_shear_velocity_m_per_s` (black) to
    `max_shear_velocity_m_per_s` (white) and transparent where a cell is empty (None: every one
    is), over `start_m` to `end_m` (m along the line) and down to `depth_m` (m)."""

    png: str
    start_m: float
    end_m: float
    depth_m: float
    min_shear_velocity_m_per_s: float | None
    max_shear_velocity_m_per_s: float | None
