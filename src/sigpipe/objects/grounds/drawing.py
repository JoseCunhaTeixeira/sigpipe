"""A section drawn by hand along a line (Drawing): its interfaces, the layers between them and the
shapes over them, each layer and shape of one material (elastic: its shear and compressional
velocities and density; or a soil, of a type or of its own properties), or its shapes over a
background ground; under its surface and its water table. How it is read (each column exact, a
picture of cells, the pieces one sees, a mesh's regions): sigpipe.algorithms.grounds.drawing.

- x is along the line and depth down from the model's top (m), level. The model is the frame
  `span_m` across and `depth_m` deep.
- An interface across the section (between two layers, the surface, the water table) is the line
  through its points in order of x, straight or smooth (the monotone cubic through them, PCHIP,
  which never passes beyond its points' depths), flat past its ends: of one point, flat, smooth or
  not.
- The interfaces, top first, make the layers: the first layer lies under the surface, each next
  one under the interface before it, the last, the half-space, under the last interface and on
  past the model's bottom. An interface never lies above the one over it, nor above the surface:
  where it is drawn higher, it lies on that one, and the layer between pinches out. A sample on
  an interface is below it.
- A shape holds the inside of its outline: through its points in order and closed, straight or
  smooth (the closed centripetal Catmull-Rom spline through them); or a circle's, an ellipse's or
  a rectangle's, turned by its angle (clockwise as drawn, depth down). The shapes lie over the
  layers, the first on top, and count inside the model's frame only.
- The ground is the model's: past its sides, its end columns; under its bottom, the half-space
  (over a background, the background's ground).
- Soils lie on top, elastic below: down every column, nothing elastic (a layer, a shape, the
  background) lies over a soil, as the soils' rock physics weighs a soil by the soils over it
  (refused where the columns are read).
- The water table is the soils' only: it lies under the surface, and a soil needs one. An elastic
  material is dry, whatever its depth: its values are those drawn. Under the soils, the table
  still sets how wet the soils over it are."""

import math
from itertools import pairwise
from pathlib import Path
from typing import Annotated, ClassVar, Literal, Self

from pydantic import Field, model_validator

from sigpipe.objects.coordinate import POSITION_MARGIN_M
from sigpipe.objects.grounds.ground import GridFile, LineGround, SectionFile
from sigpipe.objects.grounds.petro_model import Soil
from sigpipe.objects.grounds.velocity_model import (
    Elastic,
    VelocityGrid,
    VelocityModel,
    VelocitySection,
)
from sigpipe.objects.model import Finite, Model, NonNegative, Positive

# A point of a region: x along the line and depth (m).
type Point = tuple[float, float]
# An interface's or an outline's points, as drawn: (x, depth) each, in m.
type Points = tuple[tuple[Finite, NonNegative], ...]

type Material = Annotated[Elastic | Soil, Field(discriminator="kind")]

# A drawing's cells unless told (m across and down): its picture's, a soil's samples' (a tenth of a
# cell down, a quarter across) and its margins' (a cell above its bottom), fine enough that none
# shows; the mesh follows its interfaces whatever they are.
DRAWING_CELL_M = (0.1, 0.1)


class Layer(Model):
    """A layer of the drawing, between two of its interfaces (the first under the surface, the
    last the half-space): its `name` and its `material`."""

    name: str = Field(min_length=1)
    material: Material


class Shape(Model):
    """What every shape has: its `name` and its `material`."""

    name: str = Field(min_length=1)
    material: Material


class Interface(Model):
    """An interface across the section through its `points_m` (x, depth; one at least, x
    increasing), straight or `smooth`: between two layers, or the surface."""

    points_m: Points
    smooth: bool = False

    @model_validator(mode="after")
    def _an_interface(self) -> Self:
        _along_the_line(self.points_m, "An interface")
        return self


class WaterTable(Interface):
    """The water table, an interface across the section: the soils' saturation is read from it."""


class Outline(Shape):
    """A shape inside the outline through its `points_m` (x, depth; three at least, each other
    than the one before it), straight or `smooth`."""

    kind: Literal["outline"] = "outline"
    points_m: Points
    smooth: bool = False

    @model_validator(mode="after")
    def _an_outline(self) -> Self:
        if len(self.points_m) < 3:
            raise ValueError(f"An outline needs 3 points at least, got {len(self.points_m)}")
        if any(
            math.dist(point, following) <= POSITION_MARGIN_M
            for point, following in pairwise((*self.points_m, self.points_m[0]))
        ):
            raise ValueError(f"An outline must not pass a point twice in a row: {self.points_m}")
        return self


class Circle(Shape):
    """A circle around its `center_m` (x, depth), `radius_m` m."""

    kind: Literal["circle"] = "circle"
    center_m: tuple[Finite, Finite]
    radius_m: Positive


class Ellipse(Shape):
    """An ellipse around its `center_m` (x, depth), its `radii_m` across and down before it is
    turned by `angle_degrees`."""

    kind: Literal["ellipse"] = "ellipse"
    center_m: tuple[Finite, Finite]
    radii_m: tuple[Positive, Positive]
    angle_degrees: Finite = 0.0


class Rectangle(Shape):
    """A rectangle around its `center_m` (x, depth), its `size_m` across and down before it is
    turned by `angle_degrees`."""

    kind: Literal["rectangle"] = "rectangle"
    center_m: tuple[Finite, Finite]
    size_m: tuple[Positive, Positive]
    angle_degrees: Finite = 0.0


type AnyShape = Annotated[Outline | Circle | Ellipse | Rectangle, Field(discriminator="kind")]


class Drawing(Model):
    """A drawn section: the model over `span_m` (m along the line, its start and end) and
    `depth_m` deep, its picture on cells of `cell_m` (m across and down; DRAWING_CELL_M unless
    told); its `surface` (None: the model's top), a cell above its bottom at least; its
    `interfaces`, top first, each in the model (over its span, a cell above its bottom at least),
    and its `layers`, one more than its interfaces, the last the half-space; or, in place of
    interfaces and layers, a `background` (a grid's or a section's file, its path relative to the
    drawing's folder); its `shapes` over them, the first on top; and its `water_table` (None:
    none). Each layer and shape has a name of its own."""

    span_m: tuple[Finite, Finite]
    depth_m: Positive
    cell_m: tuple[Positive, Positive] = DRAWING_CELL_M
    surface: Interface | None = None
    interfaces: tuple[Interface, ...] = ()
    layers: tuple[Layer, ...] = ()
    shapes: tuple[AnyShape, ...] = ()
    water_table: WaterTable | None = None
    background: Annotated[GridFile | SectionFile, Field(discriminator="kind")] | None = None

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
            self._inside(self.surface, "The surface")
        for number, interface in enumerate(self.interfaces, start=1):
            self._inside(interface, f"Interface {number}")
        return self

    @model_validator(mode="after")
    def _layered(self) -> Self:
        if self.background is not None:
            if self.interfaces or self.layers:
                raise ValueError(
                    "A drawing over a background has no interface nor layer: the background is "
                    "the ground under its shapes"
                )
        elif len(self.layers) != len(self.interfaces) + 1:
            raise ValueError(
                "A drawing needs its half-space: one layer at least, one more than its "
                f"interfaces, got {len(self.layers)} layers for {len(self.interfaces)} interfaces"
            )
        names = [item.name for item in (*self.layers, *self.shapes)]
        for name in names:
            if names.count(name) > 1:
                raise ValueError(
                    f"Names are unique among layers and shapes: {name!r} is given twice"
                )
        return self

    @model_validator(mode="after")
    def _a_water_table(self) -> Self:
        soils = [
            item.name for item in (*self.layers, *self.shapes) if isinstance(item.material, Soil)
        ]
        if self.water_table is None and soils:
            raise ValueError(
                f"Soils take their velocities from the water table: draw one ({', '.join(soils)} "
                f"{'is a soil' if len(soils) == 1 else 'are soils'})"
            )
        if self.water_table is not None and not soils:
            raise ValueError(
                "The water table is the soils' only: no layer nor shape is a soil, so nothing "
                "reads it; leave it out, or make a layer or a shape a soil"
            )
        return self

    def _inside(self, interface: Interface, what: str) -> None:
        """ValueError unless `interface` (named `what`) lies in the model: over its span and from
        its top to a cell above its bottom."""
        (start_m, end_m), deepest_m = self.span_m, self.depth_m - self.cell_m[1]
        for x_m, depth_m in interface.points_m:
            if not (
                start_m - POSITION_MARGIN_M <= x_m <= end_m + POSITION_MARGIN_M
                and depth_m <= deepest_m + POSITION_MARGIN_M
            ):
                raise ValueError(
                    f"{what} lies in the model, over its span ({start_m:g} to {end_m:g} m) and a "
                    f"cell above its bottom at least ({deepest_m:g} m deep at most): got a point "
                    f"at x = {x_m:g} m, {depth_m:g} m deep"
                )


class DrawingFile(Model):
    """A ground drawn by hand, its file (Drawing, saved as its JSON): `path`, relative to whatever
    names the file (a line's description) or absolute."""

    kind: Literal["drawing"] = "drawing"
    path: Path

    def read(self) -> Drawing:
        """The drawing the file holds."""
        return Drawing.load(self.path)


class DrawnGround(Model):
    """A drawing as a ground: its `drawing`, which a full-wave mesh follows (its interfaces and
    shapes as one sees them, its surface and its water table); its `columns`, each exact at its
    position (sigpipe.algorithms.grounds.drawing's: the interfaces' and the shapes' depths there,
    a soil cut finely), which a column is read from; and the `grid` its cells paint, its picture,
    which a mesh reads where its background holds."""

    HDF5: ClassVar[bool] = True

    kind: Literal["drawn"] = "drawn"
    drawing: Drawing
    grid: VelocityGrid
    columns: VelocitySection

    def column(self, position_m: float) -> VelocityModel:
        """As a ground: the column nearest `position_m` (m along the line), the end's past the
        model's span."""
        return self.columns.column(position_m)

    @property
    def span_m(self) -> tuple[float, float]:
        """As a ground, the model's span: beyond it, its end columns."""
        return self.drawing.span_m


# Any ground a forward model takes: a ground of one of AnyGround's kinds, or a drawing, read back
# as its kind.
type ModeledGround = Annotated[
    VelocityModel | VelocitySection | VelocityGrid | LineGround | DrawnGround,
    Field(discriminator="kind"),
]


def _along_the_line(points_m: Points, what: str) -> None:
    """ValueError unless `points_m` (of `what`) are one at least, x increasing: each more than
    POSITION_MARGIN_M after the one before."""
    if not points_m:
        raise ValueError(f"{what} needs at least one point, but has none.")
    if any(following[0] - point[0] <= POSITION_MARGIN_M for point, following in pairwise(points_m)):
        raise ValueError(
            f"{what}'s points must each lie more than {POSITION_MARGIN_M:g} m further along "
            f"the line than the one before, got {points_m} m."
        )
