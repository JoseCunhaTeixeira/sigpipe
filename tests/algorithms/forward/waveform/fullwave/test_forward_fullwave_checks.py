"""A shot's mesh, the one its run meshes, and the checks shown under it (fullwave.checks): what
each found, and whether it holds what the validation held."""

import re
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from described_lines import BASE, changed
from layered_grounds import layered
from specfem2d_settings import AXISYMMETRIC, PLANE_STRAIN

from sigpipe.algorithms.forward.waveform.fullwave.checks import (
    ELEMENT_STEP_COSTS_S,
    LONG_LINE_S,
    grid_check,
    line_cost_check,
    mesh_checks,
    run_cost_s,
    shot_mesh,
)
from sigpipe.algorithms.forward.waveform.fullwave.runs import Run, mesh_files
from sigpipe.algorithms.grounds.drawing.ground import drawn_ground
from sigpipe.algorithms.grounds.drawing.interfaces import axes
from sigpipe.algorithms.grounds.drawing.picture import (
    background_cells,
    background_ground,
    painted,
)
from sigpipe.algorithms.grounds.sections.velocity import ground_grid
from sigpipe.applications.line.modeling import (
    ChangingGround,
    ColumnGround,
    model_line,
    receiver_depths_m,
    receiver_positions_m,
    shot_depths_m,
    shot_positions_m,
)
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.forward.checks import Check
from sigpipe.objects.forward.mesh import Mesh
from sigpipe.objects.forward.modeling import Specfem2D
from sigpipe.objects.forward.wavelet import BandWavelet
from sigpipe.objects.grounds.drawing import (
    Circle,
    Drawing,
    DrawnGround,
    Interface,
    Layer,
    ModeledGround,
)
from sigpipe.objects.grounds.ground import GridFile, LateralChange, LineGround
from sigpipe.objects.grounds.velocity_model import Elastic

LAYER = layered(
    thicknesses_m=(2.0, 1_000.0),
    shear_velocities_m_per_s=(150.0, 450.0),
    compressional_velocities_m_per_s=(300.0, 900.0),
    densities_kg_per_m3=(1_800.0, 2_000.0),
)
THICKER = layered(
    thicknesses_m=(4.0, 1_000.0),
    shear_velocities_m_per_s=(170.0, 450.0),
    compressional_velocities_m_per_s=(340.0, 900.0),
    densities_kg_per_m3=(1_800.0, 2_000.0),
)
WAVELET = BandWavelet(min_frequency_hz=10.0, max_frequency_hz=40.0)
LINE = changed(
    BASE,
    ground=ColumnGround(column=LAYER),
    shots__every=6,
    record__duration_s=0.5,
    record__sampling_frequency_hz=1_000.0,
    source__wavelet=WAVELET,
    seed=3,
)
NAMES = ["points per wavelength", "element shapes", "run cost", "absorbing layers"]


def mesh_of(settings: Specfem2D, ground: ModeledGround = LAYER) -> Mesh:
    """The mesh of LINE's shot 1 on `ground`, run by `settings`."""
    return shot_mesh(
        ground,
        shot_positions_m(LINE),
        shot_depths_m(LINE),
        receiver_positions_m(LINE.receivers),
        receiver_depths_m(LINE.receivers),
        WAVELET,
        settings,
        1,
    )


def checks_of(settings: Specfem2D) -> tuple[Check, Check, Check, Check]:
    """The checks of LINE's shot 1 run by `settings`."""
    return mesh_checks(mesh_of(settings), WAVELET, LINE.quality_factor, settings, 1_000.0, 0.5)


def line_cost_of(
    settings: Specfem2D, ground: ModeledGround = LAYER, duration_s: float = 0.5
) -> Check:
    """What LINE costs on `ground`, run by `settings` for records `duration_s` (s) long, from its
    shot 1."""
    return line_cost_check(
        mesh_of(settings, ground),
        ground,
        shot_positions_m(LINE),
        shot_depths_m(LINE),
        receiver_positions_m(LINE.receivers),
        receiver_depths_m(LINE.receivers),
        WAVELET,
        LINE.quality_factor,
        settings,
        1_000.0,
        duration_s,
        1,
    )


def _lens_ground() -> DrawnGround:
    """LAYER drawn with a lens, a slower circle 0.8 m in radius in its top layer: a closed
    boundary, which rows do not follow."""
    drawing = Drawing(
        span_m=(-30.0, 45.0),
        depth_m=30.0,
        cell_m=(0.5, 0.25),
        interfaces=(Interface(points_m=((0.0, 2.0),)),),
        layers=(
            Layer(
                name="top",
                material=Elastic(
                    shear_velocity_m_per_s=150.0,
                    compressional_velocity_m_per_s=300.0,
                    density_kg_per_m3=1_800.0,
                ),
            ),
            Layer(
                name="rock",
                material=Elastic(
                    shear_velocity_m_per_s=450.0,
                    compressional_velocity_m_per_s=900.0,
                    density_kg_per_m3=2_000.0,
                ),
            ),
        ),
        shapes=(
            Circle(
                name="lens",
                center_m=(9.0, 1.0),
                radius_m=0.8,
                material=Elastic(
                    shear_velocity_m_per_s=120.0,
                    compressional_velocity_m_per_s=280.0,
                    density_kg_per_m3=1_750.0,
                ),
            ),
        ),
    )
    return drawn_ground(drawing, Path())


@pytest.mark.parametrize("geometry", ["axisymmetric", "plane_strain"])
def test_a_shots_mesh_is_the_one_its_run_meshes(
    specfem_runs: list[Run], geometry: Literal["axisymmetric", "plane_strain"]
) -> None:
    # A ground that changes is run in plane strain, a run a shot; one that is the same all along
    # is run once, its mesh holding every shot's distances.
    settings = Specfem2D(geometry=geometry, source_type="vertical")
    if geometry == "plane_strain":
        ground = LineGround(
            change=LateralChange.FAULT,
            left=LAYER,
            right=THICKER,
            change_start_m=6.5,
            change_end_m=6.5,
        )
        line = LINE.replace(ground=ChangingGround(ground=ground), specfem2d=settings)
    else:
        ground = LAYER
        line = LINE.replace(specfem2d=settings)
    model_line(line, workers=1)
    positions_m = shot_positions_m(line)
    stations_m = receiver_positions_m(line.receivers)
    meshes = [
        shot_mesh(
            ground,
            positions_m,
            shot_depths_m(line),
            stations_m,
            receiver_depths_m(line.receivers),
            WAVELET,
            line.specfem2d,
            shot,
        )
        for shot in range(len(positions_m))
    ]
    assert len(positions_m) == 3 and len(specfem_runs) == (1 if geometry == "axisymmetric" else 3)
    for shot, mesh in enumerate(meshes):
        run = specfem_runs[0 if geometry == "axisymmetric" else shot]
        files = mesh_files(mesh)
        assert files == {name: run.files[name] for name in files}


def test_a_layered_drawings_mesh_holds_its_checks() -> None:
    checks = checks_of(PLANE_STRAIN)
    assert [check.name for check in checks] == NAMES
    assert all(check.holds for check in checks), checks
    points, drawing, cost, layers = (check.found for check in checks)
    assert float(points.split()[0]) >= 5.0 and "(5 validated)" in points
    assert drawing.startswith("No element is folded or skewed under 0.1.")
    # The run's cost: its elements, its time step, its steps over the record, its time.
    assert cost.endswith(" on one core.")
    assert " elements. The time step is " in cost and "the mesh's stable time step is" in cost
    assert "steps cover the run's " in cost and "the record's 0.5 s plus the wavelet's lead" in cost
    assert "4 elements thick (4 validated)" in layers and "m at the bottom" in layers


def test_the_run_cost_counts_the_steps_its_run_takes(specfem_runs: list[Run]) -> None:
    # A run lasts from the wavelet's onset to the taper's end past the record (run_duration): the
    # cost counts the steps SPECFEM2D is asked for, not the record's alone.
    model_line(LINE.replace(specfem2d=PLANE_STRAIN), workers=1)
    assert len(specfem_runs) == 1  # the ground the same all along: one run for every shot
    asked = re.search(r"^NSTEP\s*=\s*(\d+)$", specfem_runs[0].files["DATA/Par_file"].decode(), re.M)
    assert asked is not None
    _, _, cost, _ = checks_of(PLANE_STRAIN)
    assert f"{int(asked.group(1)):_} steps cover the run's " in cost.found


def test_each_check_fails_where_its_setting_is_below_the_validated() -> None:
    for settings, failing in (
        (PLANE_STRAIN.replace(points_per_wavelength=2.0), "points per wavelength"),
        (PLANE_STRAIN.replace(pml_element_count=2), "absorbing layers"),
    ):
        checks = checks_of(settings)
        assert [check.name for check in checks if not check.holds] == [failing]
    mesh = mesh_of(PLANE_STRAIN)
    fast = PLANE_STRAIN.replace(time_step_s=2 * mesh.max_time_step_s)
    checks = checks_of(fast)
    assert [check.name for check in checks if not check.holds] == ["run cost"]
    assert "above the mesh's stable time step" in checks[2].found


def test_the_absorbing_check_says_how_the_edges_absorb() -> None:
    for absorbing_boundary, said in (
        ("c-pml", "C-PML 4 elements thick"),
        (
            "stacey",
            "No layer. Stacey's condition acts on the domain's edges, at the model's sides.",
        ),
        ("none", "Free edges. Waves reflect off the domain's sides and bottom."),
    ):
        layers = checks_of(PLANE_STRAIN.replace(absorbing_boundary=absorbing_boundary))[3]
        assert layers.holds
        assert layers.found.startswith(said)
    # Only C-PML is a layer: its thickness is checked, a count asked of the others is not theirs.
    assert not checks_of(PLANE_STRAIN.replace(pml_element_count=2))[3].holds
    for absorbing_boundary in ("stacey", "none"):
        layers = checks_of(
            PLANE_STRAIN.replace(absorbing_boundary=absorbing_boundary, pml_element_count=2)
        )[3]
        assert layers.holds and "thick" not in layers.found


def test_the_element_shapes_check_says_the_problem_in_a_sentence() -> None:
    mesh = mesh_of(PLANE_STRAIN)
    positions_m = mesh.node_positions_m.copy()
    nodes = mesh.element_nodes[len(mesh.element_nodes) // 2]
    center_m = positions_m[nodes].mean(axis=0)
    # past the corner across the element: a bow tie, its area under zero whatever its shape
    positions_m[nodes[0]] = 3 * center_m - 2 * positions_m[nodes[0]]

    drawing = mesh_checks(
        mesh.replace(node_positions_m=positions_m),
        WAVELET,
        LINE.quality_factor,
        PLANE_STRAIN,
        1_000.0,
        0.5,
    )[1]

    assert drawing.name == "element shapes" and not drawing.holds
    count, _, sentences = drawing.found.partition(" elements are folded or degenerate")
    assert 1 <= int(count) <= 4  # the elements sharing the moved node
    # a sentence for each problem, the least quality once at the end
    assert drawing.found.count("The least quality is ") == 1
    assert len(sentences.split(". ")) <= 3 and drawing.found.rpartition(" ")[2].startswith("-")


def test_a_shots_mesh_is_meshed_as_its_settings_say() -> None:
    # In rows, each element stands in a straight column: its left corners one over the other, and
    # its right ones.
    mesh = mesh_of(PLANE_STRAIN.replace(meshing="rows"))
    corners_m = mesh.node_positions_m[mesh.element_nodes]
    np.testing.assert_allclose(corners_m[:, 0, 0], corners_m[:, 3, 0])
    np.testing.assert_allclose(corners_m[:, 1, 0], corners_m[:, 2, 0])


def test_a_runs_cost_counts_its_c_pml_elements_and_its_attenuation_at_their_own_costs() -> None:
    # A C-PML element updates memory variables of its own at each step, several times a plain
    # element's work, and attenuation adds its standard linear solids' (docs/specfem2d.md): an
    # elastic run (no quality factor) is the cheaper. Under Stacey's condition or with free edges,
    # no element is C-PML's, whatever the mesh holds.
    mesh = mesh_of(PLANE_STRAIN)
    layers = len(mesh.pml_regions)
    assert 0 < layers < len(mesh.element_nodes)
    plain = len(mesh.element_nodes) - layers
    costs = ELEMENT_STEP_COSTS_S
    for quality_factor, (plain_s, pml_s) in (
        (None, costs["elastic"]),
        (30.0, costs["viscoelastic"]),
    ):
        assert plain_s < pml_s
        assert run_cost_s(mesh, 1_000, quality_factor, PLANE_STRAIN) == pytest.approx(
            1_000 * (plain * plain_s + layers * pml_s)
        )
        for edges in ("stacey", "none"):
            settings = PLANE_STRAIN.replace(absorbing_boundary=edges)
            assert run_cost_s(mesh, 1_000, quality_factor, settings) == pytest.approx(
                1_000 * len(mesh.element_nodes) * plain_s
            )
    assert all(
        elastic_s < viscoelastic_s
        for elastic_s, viscoelastic_s in zip(
            ELEMENT_STEP_COSTS_S["elastic"], ELEMENT_STEP_COSTS_S["viscoelastic"], strict=True
        )
    )


def test_the_line_cost_counts_its_runs_meshed_both_ways() -> None:
    # LINE's ground is one column: one run makes every shot. Its cost is told as the settings mesh
    # it, then as the other meshing would.
    duration = r"[\d.]+ (s|min|h)"
    for meshing, first, other in (
        ("free", "free-form", "in rows"),
        ("rows", "in rows", "free-form"),
    ):
        check = line_cost_of(PLANE_STRAIN.replace(meshing=meshing))
        assert check.name == "line cost" and check.holds
        assert re.fullmatch(
            rf"About {duration} on one core, meshed {first}\. The line takes 1 run as long as "
            rf"this shot's\. Meshed {other}, about {duration}\.",
            check.found,
        ), check.found
    # An axisymmetric run is meshed free-form alone.
    check = line_cost_of(AXISYMMETRIC)
    assert re.fullmatch(
        rf"About {duration} on one core, meshed free-form\. The line takes 1 run as long as this "
        r"shot's\.",
        check.found,
    ), check.found


def test_the_line_cost_fails_past_an_hour() -> None:
    # A long record: its steps many more, the line runs for hours.
    assert pytest.approx(3_600.0) == LONG_LINE_S
    check = line_cost_of(PLANE_STRAIN, duration_s=300.0)
    assert not check.holds and re.match(r"About [\d.]+ h on one core", check.found), check.found


def test_the_line_cost_says_when_rows_cannot_mesh_a_ground() -> None:
    # A drawn ground changes along the line: a run a shot, LINE's three. Its lens closes: free-form.
    check = line_cost_of(PLANE_STRAIN, ground=_lens_ground())
    assert check.found.endswith(
        "meshed free-form. The line takes 3 runs as long as this shot's. It cannot be meshed in "
        "rows."
    ), check.found


def test_the_grid_check_counts_empty_cells(tmp_path: Path) -> None:
    # A background whose ground lies 2 m under the drawing's top leaves the cells above it empty.
    drawing = Drawing(span_m=(0.0, 10.0), depth_m=5.0, cell_m=(0.5, 0.25),
                      background=GridFile(path=Path("under.hdf5")))  # fmt: skip
    sunken = LAYER.replace(position=Coordinate(x_m=0.0, y_m=0.0, z_m=-2.0))
    ground_grid(sunken, axes(drawing)[0], 0.25, 5.0).save(tmp_path / "under.hdf5")
    under = background_cells(drawing, background_ground(drawing, tmp_path))
    empty = grid_check(drawing, painted(drawing, under))
    assert empty.name == "grid" and not empty.holds
    assert empty.found.startswith("168 cells hold no ground")
    rock = Elastic(shear_velocity_m_per_s=450.0, compressional_velocity_m_per_s=900.0,
                   density_kg_per_m3=2_000.0)  # fmt: skip
    full = drawing.replace(background=None, layers=(Layer(name="rock", material=rock),))
    assert grid_check(full, painted(full, None)).holds


def test_a_check_is_a_name_what_it_found_and_whether_it_holds() -> None:
    check = Check(name="grid", found="Every cell under the surface has ground.", holds=True)
    assert check.model_dump() == {"name": "grid", "found": check.found, "holds": True}
