"""A drawn section's objects (objects.grounds.drawing): its regions, curves and materials, the
checks that refuse what draws none, and its file."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from layered_grounds import layered
from pydantic import ValidationError

from sigpipe.algorithms.grounds.sections.velocity import ground_grid
from sigpipe.objects.grounds import drawing as drawing_objects
from sigpipe.objects.grounds import petro_model, velocity_model
from sigpipe.objects.grounds.drawing import (
    Body,
    Circle,
    Drawing,
    DrawingFile,
    DrawnGround,
    Ellipse,
    Layer,
    Rectangle,
    SectionCurve,
    WaterTable,
)
from sigpipe.objects.grounds.ground import GridFile
from sigpipe.objects.grounds.petro_model import Soil, SoilProperties, SoilType
from sigpipe.objects.grounds.velocity_model import Elastic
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
SECTION = Drawing(span_m=(0.0, 10.0), depth_m=5.0, cell_m=(0.5, 0.25))
LAYERS = layered(
    thicknesses_m=(2.0, 1_000.0),
    shear_velocities_m_per_s=(150.0, 450.0),
    compressional_velocities_m_per_s=(300.0, 900.0),
    densities_kg_per_m3=(1_800.0, 2_000.0),
)
SAND = Soil(soil=SoilType.SAND, coordination_number=9.0, non_slipping_fraction=0.3)
SANDY = SECTION.replace(
    regions=(Layer(name="sand", points_m=((0.0, 5.0),), material=SAND),),
    water_table=WaterTable(points_m=((0.0, 2.0),)),
)


def test_the_surface_leaves_a_cell_of_ground_at_least() -> None:
    with pytest.raises(ValidationError, match="surface"):
        SECTION.replace(surface=SectionCurve(points_m=((0.0, 4.8),)))
    with pytest.raises(ValidationError, match="x increasing"):
        SectionCurve(points_m=((2.0, 1.0), (1.0, 1.0)))


def test_a_span_holds_a_cell_across_and_a_depth_two_cells_down() -> None:
    with pytest.raises(ValidationError, match="span_m"):
        SECTION.replace(span_m=(0.0, 0.25))
    with pytest.raises(ValidationError, match="depth_m"):
        SECTION.replace(depth_m=0.25)


@pytest.mark.parametrize(
    ("kind", "given", "said"),
    [
        pytest.param(Layer, {"points_m": ()}, "1 point at least", id="a layer without a point"),
        pytest.param(Layer, {"points_m": ((2.0, 2.0), (1.0, 2.0))}, "x increasing", id="x back"),
        pytest.param(Body, {"points_m": ((0.0, 1.0), (2.0, 1.0))}, "3 points", id="two points"),
        pytest.param(Body, {"points_m": ((0.0, 1.0), (2.0, 1.0), (2.0, 1.0))}, "twice", id="twice"),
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
                "points_m": ((0.0, 2.0),),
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
                "points_m": ((0.0, 2.0),),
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
            {
                "points_m": ((0.0, 2.0),),
                "material": {"kind": "soil", "soil": "sand", "coordination_number": 0},
            },
            "greater than or equal to 1",
            id="a soil's N",
        ),
        pytest.param(
            Layer,
            {
                "points_m": ((0.0, 2.0),),
                "material": {"kind": "soil", "soil": "sand", "non_slipping_fraction": 1.2},
            },
            "less than or equal to 1",
            id="a soil's non-slipping fraction",
        ),
        pytest.param(
            Layer,
            {
                "points_m": ((0.0, 2.0),),
                "material": {"kind": "soil", "soil": OWN.model_dump() | {"clay_fraction": 0.5}},
            },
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
def test_regions_refuse_what_draws_none(kind: type, given: dict[str, Any], said: str) -> None:
    with pytest.raises(ValidationError, match=said):
        kind(**(VALUES | {"name": "region"} | given))


def test_a_drawing_reads_its_regions_by_their_kind_straight_unless_smooth() -> None:
    saved = {
        "span_m": [0.0, 10.0],
        "depth_m": 5.0,
        "cell_m": [0.5, 0.25],
        "regions": [
            {"name": "lens", "kind": "body", "points_m": [[2, 1], [6, 1], [6, 3]], **VALUES},
            {
                "name": "top",
                "kind": "layer",
                "points_m": [[0, 2]],
                "material": {
                    "kind": "elastic",
                    "shear_velocity_m_per_s": 150,
                    "compressional_velocity_m_per_s": 300,
                    "density_kg_per_m3": 1_800,
                },
            },
        ],
    }
    drawing = Drawing.model_validate(saved)
    assert isinstance(drawing.regions[0], Body) and isinstance(drawing.regions[1], Layer)
    assert not drawing.regions[0].smooth and not drawing.regions[1].smooth


def test_a_drawings_materials_are_sigpipes() -> None:
    assert drawing_objects.Elastic is velocity_model.Elastic
    assert drawing_objects.Soil is petro_model.Soil


def test_a_drawings_materials_name_their_velocities_in_full(tmp_path: Path) -> None:
    drawing = SECTION.replace(
        regions=(
            Layer(
                name="top",
                points_m=((0.0, 2.0),),
                material=Elastic(
                    shear_velocity_m_per_s=200.0,
                    compressional_velocity_m_per_s=400.0,
                    density_kg_per_m3=1_800.0,
                ),
            ),
            Layer(
                name="sand",
                points_m=((0.0, 5.0),),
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
    elastic, soil = (region["material"] for region in saved["regions"])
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


def test_soils_need_a_water_table_and_a_water_table_needs_soils() -> None:
    with pytest.raises(ValidationError, match="Soils take their velocities from the water table"):
        SANDY.replace(water_table=None)
    dry = Layer(
        name="rock",
        points_m=((0.0, 5.0),),
        material=Elastic(
            shear_velocity_m_per_s=500.0,
            compressional_velocity_m_per_s=1_200.0,
            density_kg_per_m3=2_100.0,
        ),
    )
    with pytest.raises(ValidationError, match="the soils' only: no region is a soil"):
        SECTION.replace(regions=(dry,), water_table=WaterTable(points_m=((0.0, 2.0),)))
    SECTION.replace(regions=(dry,))  # an elastic drawing is dry: no water table
    assert SANDY.water_table is not None  # soils with one: drawn


def test_a_background_is_a_grids_or_a_sections_file() -> None:
    drawing = SECTION.replace(background=GridFile(path=Path("under.hdf5")))
    assert drawing.background == GridFile(path=Path("under.hdf5"))
    with pytest.raises(ValidationError, match="background"):
        SECTION.replace(background={"kind": "column"})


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


def test_a_drawn_ground_is_a_ground_by_its_painted_grid() -> None:
    grid = ground_grid(LAYERS, np.arange(0.0, 11.0), 0.5, 5.0)
    ground = DrawnGround(drawing=SECTION, grid=grid)
    assert ground.span_m == grid.span_m == (0.0, 10.0)
    assert ground.slowest_shear_velocity_m_per_s == grid.slowest_shear_velocity_m_per_s
    assert ground.column(3.0) == grid.column(3.0)
    with pytest.raises(ValidationError, match="frozen"):
        ground.drawing = SANDY  # pyright: ignore[reportAttributeAccessIssue]
