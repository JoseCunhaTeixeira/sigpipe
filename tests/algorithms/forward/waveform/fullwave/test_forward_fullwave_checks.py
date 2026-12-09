"""A shot's mesh, the one its run meshes, and the checks shown under it (fullwave.checks): what
each found, and whether it holds what the validation held."""

from pathlib import Path
from typing import Literal

import pytest
from described_lines import BASE, changed
from layered_grounds import layered
from specfem2d_settings import PLANE_STRAIN

from sigpipe.algorithms.forward.waveform.fullwave.checks import (
    drawing_checks,
    grid_check,
    mesh_checks,
    shot_mesh,
)
from sigpipe.algorithms.forward.waveform.fullwave.runs import Run, mesh_files
from sigpipe.algorithms.grounds.drawing import cells_grid, painted
from sigpipe.applications.line.modelling import (
    ChangingGround,
    ColumnGround,
    model_line,
    receiver_depths_m,
    receiver_positions_m,
    shot_depths_m,
    shot_positions_m,
)
from sigpipe.objects.forward.checks import Check
from sigpipe.objects.forward.modeling import Specfem2D
from sigpipe.objects.forward.wavelet import BandWavelet
from sigpipe.objects.grounds.drawing import DrawnGround, Layer, Shapes
from sigpipe.objects.grounds.ground import LateralChange, LineGround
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


def checks_of(settings: Specfem2D, shot: int = 1) -> tuple[Check, Check, Check, Check]:
    """The checks of LINE's shot `shot` run by `settings`."""
    mesh = shot_mesh(
        LAYER,
        shot_positions_m(LINE),
        shot_depths_m(LINE),
        receiver_positions_m(LINE.receivers),
        receiver_depths_m(LINE.receivers),
        WAVELET,
        settings,
        shot,
    )
    return mesh_checks(mesh, WAVELET, settings, 1_000.0, 0.5)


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
    points, shapes, cost, layers = (check.found for check in checks)
    assert float(points.split()[0]) >= 5.0 and "(5 validated)" in points
    assert shapes.startswith("no element folded or skewed under 0.1")
    # The run's cost, in one sentence: its elements, its time step, its steps over the record.
    assert ". " not in cost and cost.endswith("on one core")
    assert " elements, a time step of " in cost and "stable" in cost
    assert "steps over the record's 0.5 s" in cost
    assert "4 elements thick (4 validated)" in layers and "m below" in layers


def test_each_check_fails_where_its_setting_is_below_the_validated() -> None:
    for settings, failing in (
        (PLANE_STRAIN.replace(points_per_wavelength=2.0), "points per wavelength"),
        (PLANE_STRAIN.replace(pml_element_count=2), "absorbing layers"),
    ):
        checks = checks_of(settings)
        assert [check.name for check in checks if not check.holds] == [failing]
    mesh = shot_mesh(
        LAYER,
        shot_positions_m(LINE),
        shot_depths_m(LINE),
        receiver_positions_m(LINE.receivers),
        receiver_depths_m(LINE.receivers),
        WAVELET,
        PLANE_STRAIN,
        1,
    )
    fast = PLANE_STRAIN.replace(time_step_s=2 * mesh.max_time_step_s)
    checks = checks_of(fast)
    assert [check.name for check in checks if not check.holds] == ["run cost"]
    assert "above the mesh's stable time step" in checks[2].found


def test_the_element_shapes_check_says_the_problem_in_a_sentence() -> None:
    mesh = shot_mesh(
        LAYER,
        shot_positions_m(LINE),
        shot_depths_m(LINE),
        receiver_positions_m(LINE.receivers),
        receiver_depths_m(LINE.receivers),
        WAVELET,
        PLANE_STRAIN,
        1,
    )
    positions_m = mesh.node_positions_m.copy()
    nodes = mesh.element_nodes[len(mesh.element_nodes) // 2]
    centre_m = positions_m[nodes].mean(axis=0)
    # past the corner across the element: a bow tie, its area under zero whatever its shape
    positions_m[nodes[0]] = 3 * centre_m - 2 * positions_m[nodes[0]]

    shapes = mesh_checks(
        mesh.replace(node_positions_m=positions_m), WAVELET, PLANE_STRAIN, 1_000.0, 0.5
    )[1]

    assert shapes.name == "element shapes" and not shapes.holds
    count, _, sentences = shapes.found.partition(" elements are folded or degenerate")
    assert 1 <= int(count) <= 4  # the elements sharing the moved node
    # a sentence for each problem, the least quality once at the end
    assert shapes.found.count(", the least quality") == 1
    assert len(sentences.split(". ")) <= 2 and shapes.found.rpartition(" ")[2].startswith("-")


def test_the_grid_check_counts_empty_cells() -> None:
    top = Layer(
        name="top",
        points_m=((0.0, 2.0),),
        material=Elastic(
            shear_velocity_m_per_s=150.0,
            compressional_velocity_m_per_s=300.0,
            density_kg_per_m3=1_800.0,
        ),
    )
    shapes = Shapes(span_m=(0.0, 10.0), depth_m=5.0, cell_m=(0.5, 0.25), regions=(top,))
    empty = grid_check(shapes, painted(shapes, None))
    assert empty.name == "grid" and not empty.holds
    assert empty.found.startswith("252 cells hold no region")
    full = shapes.replace(regions=(top, top.replace(name="bottom", points_m=((0.0, 5.0),))))
    assert grid_check(full, painted(full, None)).holds


def test_a_check_is_a_name_what_it_found_and_whether_it_holds() -> None:
    check = Check(name="grid", found="every cell holds a region or the background", holds=True)
    assert check.model_dump() == {"name": "grid", "found": check.found, "holds": True}


# A drawing's checks in one call: its grid's and, where it holds, its shot's mesh's.
TOP = Layer(
    name="top",
    points_m=((0.0, 2.0),),
    material=Elastic(
        shear_velocity_m_per_s=150.0,
        compressional_velocity_m_per_s=300.0,
        density_kg_per_m3=1_800.0,
    ),
)
BOTTOM = TOP.replace(name="bottom", points_m=((0.0, 30.0),))


def drawing_checks_of(shapes: Shapes, folder: Path, shot: int = 0) -> list[Check]:
    return drawing_checks(
        shapes,
        folder,
        shot_positions_m(LINE),
        shot_depths_m(LINE),
        receiver_positions_m(LINE.receivers),
        receiver_depths_m(LINE.receivers),
        WAVELET,
        PLANE_STRAIN,
        shot,
        1_000.0,
        0.5,
    )


def test_a_drawings_checks_are_its_grids_and_its_shots_meshs(tmp_path: Path) -> None:
    shapes = Shapes(span_m=(-10.0, 30.0), depth_m=30.0, cell_m=(0.5, 0.5), regions=(TOP, BOTTOM))
    checks = drawing_checks_of(shapes, tmp_path, shot=1)
    assert [check.name for check in checks] == ["grid", *NAMES]
    assert all(check.holds for check in checks), checks
    mesh = shot_mesh(
        DrawnGround(shapes=shapes, grid=cells_grid(shapes, painted(shapes, None))),
        shot_positions_m(LINE),
        shot_depths_m(LINE),
        receiver_positions_m(LINE.receivers),
        receiver_depths_m(LINE.receivers),
        WAVELET,
        PLANE_STRAIN,
        1,
    )
    assert checks[1:] == list(mesh_checks(mesh, WAVELET, PLANE_STRAIN, 1_000.0, 0.5))


def test_a_drawing_with_empty_cells_is_checked_by_its_grid_alone(tmp_path: Path) -> None:
    shapes = Shapes(span_m=(-10.0, 30.0), depth_m=30.0, cell_m=(0.5, 0.5), regions=(TOP,))
    (grid,) = drawing_checks_of(shapes, tmp_path)
    assert grid.name == "grid" and not grid.holds and "cells hold no region" in grid.found
