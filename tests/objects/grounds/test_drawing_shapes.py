"""A drawn section's objects (objects.grounds.drawing): its interfaces, layers, shapes and
materials, the checks that refuse what draws none, and its file."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from layered_grounds import layered
from pydantic import ValidationError

from sigpipe.algorithms.grounds.sections.velocity import ground_grid
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.grounds import drawing as drawing_objects
from sigpipe.objects.grounds import petro_model, velocity_model
from sigpipe.objects.grounds.drawing import (
    Circle,
    Drawing,
    DrawingFile,
    DrawnGround,
    Ellipse,
    Interface,
    Layer,
    Outline,
    Rectangle,
    WaterTable,
)
from sigpipe.objects.grounds.ground import GridFile
from sigpipe.objects.grounds.petro_model import Soil, SoilProperties, SoilType
from sigpipe.objects.grounds.velocity_model import Elastic, VelocitySection
from sigpipe.objects.model import load_yaml, save_yaml

# A soil of its own: a sand of more silt and pores than sigpipe's.
OWN = SoilProperties(sand_fraction=0.7, clay_fraction=0.05, porosity=0.45, van_genuchten_alpha_per_m=9.0,
                     van_genuchten_n=2.1, residual_water_content=0.05)  # fmt: skip
VALUES: dict[str, Any] = {
    "material": {
        "kind": "elastic",
        "shear_velocity_m_per_s": 100.0,
        "compressional_velocity_m_per_s": 200.0,
        "density_kg_per_m3": 1_700.0,
    }
}
ROCK = Elastic(
    shear_velocity_m_per_s=500.0, compressional_velocity_m_per_s=1_200.0, density_kg_per_m3=2_100.0
)
SECTION = Drawing(
    span_m=(0.0, 10.0), depth_m=5.0, cell_m=(0.5, 0.25), layers=(Layer(name="rock", material=ROCK),)
)
LAYERS = layered(
    thicknesses_m=(2.0, 1_000.0),
    shear_velocities_m_per_s=(150.0, 450.0),
    compressional_velocities_m_per_s=(300.0, 900.0),
    densities_kg_per_m3=(1_800.0, 2_000.0),
)
SAND = Soil(soil=SoilType.SAND, coordination_number=9.0, non_slipping_fraction=0.3)
SANDY = SECTION.replace(
    layers=(Layer(name="sand", material=SAND),), water_table=WaterTable(points_m=((0.0, 2.0),))
)


def test_the_surface_leaves_a_cell_of_ground_at_least() -> None:
    with pytest.raises(ValidationError, match="surface"):
        SECTION.replace(surface=Interface(points_m=((0.0, 4.8),)))
    with pytest.raises(ValidationError, match="further along"):
        Interface(points_m=((2.0, 1.0), (1.0, 1.0)))


def test_a_drawing_is_painted_on_cells_of_a_tenth_of_a_metre_unless_told() -> None:
    # Fine enough that its picture and its soils' samples show nothing of them; the mesh follows
    # its interfaces whatever they are.
    drawing = Drawing(span_m=(0.0, 10.0), depth_m=5.0, layers=SECTION.layers)
    assert drawing.cell_m == drawing_objects.DRAWING_CELL_M == (0.1, 0.1)


def test_a_span_holds_a_cell_across_and_a_depth_two_cells_down() -> None:
    with pytest.raises(ValidationError, match="span_m"):
        SECTION.replace(span_m=(0.0, 0.25))
    with pytest.raises(ValidationError, match="depth_m"):
        SECTION.replace(depth_m=0.25)


@pytest.mark.parametrize(
    ("kind", "given", "said"),
    [
        pytest.param(
            Interface, {"points_m": ()}, "at least one point", id="an interface, no point"
        ),
        pytest.param(
            Interface, {"points_m": ((2.0, 2.0), (1.0, 2.0))}, "further along", id="x back"
        ),
        pytest.param(
            Interface,
            {"points_m": ((1.0, 2.0), (1.0 + 5e-7, 3.0))},
            "further along",
            id="x within the margin",
        ),
        pytest.param(Outline, {"points_m": ((0.0, 1.0), (2.0, 1.0))}, "3 points", id="two points"),
        pytest.param(
            Outline, {"points_m": ((0.0, 1.0), (2.0, 1.0), (2.0, 1.0))}, "twice", id="twice"
        ),
        pytest.param(Circle, {"center_m": (5.0, 2.0), "radius_m": 0.0}, "radius_m", id="no radius"),
        pytest.param(
            Ellipse, {"center_m": (5.0, 2.0), "radii_m": (1.0, -1.0)}, "radii_m", id="radii"
        ),
        pytest.param(
            Rectangle, {"center_m": (5.0, 2.0), "size_m": (0.0, 1.0)}, "size_m", id="no size"
        ),
        pytest.param(
            Layer,
            {
                "material": {
                    "kind": "elastic",
                    "shear_velocity_m_per_s": 100.0,
                    "compressional_velocity_m_per_s": 140.0,
                    "density_kg_per_m3": 1_700.0,
                },
            },
            r"compressional_velocity_m_per_s must be above shear_velocity_m_per_s \* sqrt\(2\)",
            id="a vp a column refuses",
        ),
        pytest.param(
            Layer,
            {
                "material": {
                    "kind": "soil",
                    "soil": "",
                    "coordination_number": 9.0,
                    "non_slipping_fraction": 0.3,
                },
            },
            "Input should be 'clay', 'silt'",  # the types, an empty one not among them
            id="a soil without its type",
        ),
        pytest.param(
            Layer,
            {"material": {"kind": "soil", "soil": "sand", "coordination_number": 0}},
            "greater than or equal to 1",
            id="a soil's N",
        ),
        pytest.param(
            Layer,
            {"material": {"kind": "soil", "soil": "sand", "non_slipping_fraction": 1.2}},
            "less than or equal to 1",
            id="a soil's non-slipping fraction",
        ),
        pytest.param(
            Layer,
            {"material": {"kind": "soil", "soil": OWN.model_dump() | {"clay_fraction": 0.5}}},
            "fractions of the grains",
            id="a soil of its own, its fractions over 1",
        ),
        pytest.param(
            Circle,
            {"center_m": (5.0, 2.0), "radius_m": 1.0, "name": ""},
            "name",
            id="name",
        ),
    ],
)
def test_what_draws_none_is_refused(kind: type, given: dict[str, Any], said: str) -> None:
    named: dict[str, Any] = {} if kind is Interface else VALUES | {"name": "piece"}
    with pytest.raises(ValidationError, match=said):
        kind(**(named | given))


def test_a_drawing_reads_its_shapes_by_their_kind_straight_unless_smooth() -> None:
    saved = {
        "span_m": [0.0, 10.0],
        "depth_m": 5.0,
        "cell_m": [0.5, 0.25],
        "interfaces": [{"points_m": [[0, 2]]}],
        "layers": [
            {
                "name": "top",
                "material": {
                    "kind": "elastic",
                    "shear_velocity_m_per_s": 150,
                    "compressional_velocity_m_per_s": 300,
                    "density_kg_per_m3": 1_800,
                },
            },
            {"name": "bottom", **VALUES},
        ],
        "shapes": [
            {"name": "lens", "kind": "outline", "points_m": [[2, 1], [6, 1], [6, 3]], **VALUES}
        ],
    }
    drawing = Drawing.model_validate(saved)
    assert isinstance(drawing.shapes[0], Outline) and not drawing.shapes[0].smooth
    assert [layer.name for layer in drawing.layers] == ["top", "bottom"]
    assert not drawing.interfaces[0].smooth


def test_a_drawings_materials_are_sigpipes() -> None:
    assert drawing_objects.Elastic is velocity_model.Elastic
    assert drawing_objects.Soil is petro_model.Soil


def test_a_drawings_materials_name_their_velocities_in_full(tmp_path: Path) -> None:
    drawing = SECTION.replace(
        interfaces=(Interface(points_m=((0.0, 2.0),)),),
        layers=(
            Layer(
                name="top",
                material=Elastic(
                    shear_velocity_m_per_s=200.0,
                    compressional_velocity_m_per_s=400.0,
                    density_kg_per_m3=1_800.0,
                ),
            ),
            Layer(
                name="sand",
                material=Soil(
                    soil=SoilType.SAND, coordination_number=8.0, non_slipping_fraction=0.2
                ),
            ),
        ),
        water_table=WaterTable(points_m=((0.0, 3.0),)),
    )

    save_yaml(drawing, tmp_path / "shapes.yaml")
    saved = yaml.safe_load((tmp_path / "shapes.yaml").read_text(encoding="utf-8"))

    assert load_yaml(tmp_path / "shapes.yaml", Drawing, "drawing") == drawing
    elastic, soil = (layer["material"] for layer in saved["layers"])
    assert set(elastic) == {
        "kind",
        "shear_velocity_m_per_s",
        "compressional_velocity_m_per_s",
        "density_kg_per_m3",
    }
    assert set(soil) == {"kind", "soil", "coordination_number", "non_slipping_fraction"}
    assert set(saved["water_table"]) == {"points_m", "smooth"}  # no velocity of its own


def test_a_soil_of_its_own_refused_says_why_once_at_its_properties() -> None:
    with pytest.raises(ValidationError) as refused:
        Soil.model_validate(
            {
                "soil": OWN.model_dump() | {"porosity": 1.5},
                "coordination_number": 9.0,
                "non_slipping_fraction": 0.3,
            }
        )
    assert [error["loc"] for error in refused.value.errors()] == [
        ("soil", "properties", "porosity")
    ]


# The water table is the soils' only.


def test_soils_wait_for_a_water_table_and_a_water_table_needs_soils() -> None:
    # Soils without a water table: a drawing still being drawn, their velocities not known yet
    # (sigpipe.algorithms.grounds.drawing's water_table_needed says what to draw).
    assert SANDY.replace(water_table=None).water_table is None
    pocket = Circle(name="pocket", center_m=(5.0, 2.0), radius_m=1.0, material=SAND)
    assert SECTION.replace(shapes=(pocket,)).shapes == (pocket,)
    with pytest.raises(ValidationError, match="the soils' only: no layer nor shape is a soil"):
        SECTION.replace(water_table=WaterTable(points_m=((0.0, 2.0),)))
    assert SECTION.water_table is None  # an elastic drawing is dry: no water table
    assert SANDY.water_table is not None  # soils with one: drawn


def test_a_background_is_a_grids_or_a_sections_file() -> None:
    drawing = SECTION.replace(layers=(), background=GridFile(path=Path("under.hdf5")))
    assert drawing.background == GridFile(path=Path("under.hdf5"))
    with pytest.raises(ValidationError, match="background"):
        SECTION.replace(layers=(), background={"kind": "column"})


# The interfaces make the layers, the last the half-space.


def test_a_drawing_needs_its_half_space() -> None:
    with pytest.raises(ValidationError, match="one layer at least"):
        SECTION.replace(layers=())
    two = (Interface(points_m=((0.0, 1.0),)), Interface(points_m=((0.0, 2.0),)))
    with pytest.raises(ValidationError, match="got 2 layers for 2 interfaces"):
        SECTION.replace(interfaces=two, layers=(*SECTION.layers, Layer(name="b", material=ROCK)))
    drawn = SECTION.replace(
        interfaces=two,
        layers=(*SECTION.layers, Layer(name="b", material=ROCK), Layer(name="c", material=ROCK)),
    )
    assert drawn.layers[-1].name == "c"  # the half-space, under the last interface


def test_a_drawing_over_a_background_has_no_layer() -> None:
    with pytest.raises(ValidationError, match="over a background has no interface nor layer"):
        SECTION.replace(background=GridFile(path=Path("under.hdf5")))


@pytest.mark.parametrize(
    "point_m",
    [(-1.0, 2.0), (11.0, 2.0), (5.0, 4.9)],
    ids=["before the span", "past the span", "under a cell above the bottom"],
)
def test_an_interface_lies_in_the_model(point_m: tuple[float, float]) -> None:
    with pytest.raises(
        ValidationError, match=f"Interface 1 lies in the model.*x = {point_m[0]:g} m"
    ):
        SECTION.replace(
            interfaces=(Interface(points_m=(point_m,)),),
            layers=(*SECTION.layers, Layer(name="b", material=ROCK)),
        )
    with pytest.raises(ValidationError, match="The surface lies in the model"):
        SECTION.replace(surface=Interface(points_m=(point_m,)))
    on_the_bottom_cell = SECTION.replace(surface=Interface(points_m=((0.0, 4.75),)))
    assert on_the_bottom_cell.surface is not None


def test_names_are_unique_across_layers_and_shapes() -> None:
    with pytest.raises(ValidationError, match="'rock' is given twice"):
        SECTION.replace(shapes=(Circle(name="rock", center_m=(5.0, 2.0), radius_m=1.0, **VALUES),))


# A drawing as a ground.


def test_a_drawings_file_reads_the_drawing_it_names(tmp_path: Path) -> None:
    SANDY.save(tmp_path / "drawing.json")
    file = DrawingFile(path=tmp_path / "drawing.json")
    assert file.kind == "drawing" and file.read() == SANDY
    assert DrawingFile.model_validate({"kind": "drawing", "path": "a/b.json"}).path == Path(
        "a/b.json"
    )
    with pytest.raises(ValidationError, match="kind"):
        DrawingFile.model_validate({"kind": "grid", "path": "drawing.json"})


def test_a_drawn_ground_is_a_ground_by_its_columns() -> None:
    grid = ground_grid(LAYERS, np.arange(0.0, 11.0), 0.5, 5.0)
    columns = VelocitySection(
        models=tuple(
            LAYERS.replace(position=Coordinate(x_m=x_m, y_m=0.0, z_m=0.0)) for x_m in (0.0, 10.0)
        )
    )
    ground = DrawnGround(drawing=SECTION, grid=grid, columns=columns)
    assert ground.span_m == SECTION.span_m == (0.0, 10.0)
    assert ground.column(3.0) == columns.column(3.0)
    assert ground.column(-5.0) == columns.column(0.0).replace(
        position=Coordinate(x_m=-5.0, y_m=0.0, z_m=0.0)
    )  # the end column past the span
    with pytest.raises(ValidationError, match="frozen"):
        ground.drawing = SANDY  # pyright: ignore[reportAttributeAccessIssue]
