"""A profile's runs meshed and checked (fullwave.checks): what each check found, whether it holds,
warns or fails and in which shots; what the modeling takes and how much faster the other meshing
would run it; and a shot's mesh, the one its run meshes."""

import re
import threading
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from described_profiles import BASE, changed
from layered_grounds import layered
from specfem2d_settings import AXISYMMETRIC, PLANE_STRAIN

from sigpipe.algorithms.forward.waveform.fullwave import checks
from sigpipe.algorithms.forward.waveform.fullwave.checks import (
    ELEMENT_STEP_COSTS_S,
    LONG_MODELING_S,
    check_shots,
    grid_check,
    modeling_time_check,
    other_meshing_speedup,
    run_cost_s,
    runs_checks,
    shot_mesh,
    shots_text,
)
from sigpipe.algorithms.forward.waveform.fullwave.runs import Run, mesh_files, modeling_time
from sigpipe.algorithms.forward.waveform.fullwave.shots import meshed_runs, shot_runs
from sigpipe.algorithms.grounds.drawing.ground import drawn_ground
from sigpipe.algorithms.grounds.drawing.interfaces import axes
from sigpipe.algorithms.grounds.drawing.picture import (
    background_cells,
    background_ground,
    painted,
)
from sigpipe.algorithms.grounds.sections.velocity import ground_grid
from sigpipe.applications.profile.modeling import (
    ChangingGround,
    ColumnGround,
    model_profile,
    receiver_depths_m,
    receiver_positions_m,
    shot_depths_m,
    shot_positions_m,
)
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.forward.checks import Check, ProfileCheck
from sigpipe.objects.forward.mesh import Mesh, MeshedRun
from sigpipe.objects.forward.modeling import ModelingRound, ModelingTime, Specfem2D
from sigpipe.objects.forward.wavelet import BandWavelet
from sigpipe.objects.grounds.drawing import (
    Circle,
    Drawing,
    DrawnGround,
    Interface,
    Layer,
    ModeledGround,
)
from sigpipe.objects.grounds.ground import GridFile, LateralChange, ProfileGround
from sigpipe.objects.grounds.velocity_model import Elastic
from sigpipe.running.tasks import ProgressCallback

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
PROFILE = changed(
    BASE,
    ground=ColumnGround(column=LAYER),
    shots__every=6,
    record__duration_s=0.5,
    record__sampling_frequency_hz=1_000.0,
    source__wavelet=WAVELET,
    seed=3,
)
NAMES = ["Mesh resolution", "Element shapes", "Time step", "Edges"]


def mesh_of(settings: Specfem2D, ground: ModeledGround = LAYER) -> Mesh:
    """The mesh of PROFILE's shot 1 on `ground`, run by `settings`."""
    return shot_mesh(
        ground,
        shot_positions_m(PROFILE),
        shot_depths_m(PROFILE),
        receiver_positions_m(PROFILE.receivers),
        receiver_depths_m(PROFILE.receivers),
        WAVELET,
        settings,
        1,
    )


def runs_of(settings: Specfem2D, ground: ModeledGround = LAYER) -> list[MeshedRun]:
    """PROFILE's runs on `ground`, meshed by `settings` as its modeling meshes them."""
    plans, run_rows = shot_runs(
        ground,
        shot_positions_m(PROFILE),
        shot_depths_m(PROFILE),
        np.asarray(receiver_positions_m(PROFILE.receivers)),
        np.asarray(receiver_depths_m(PROFILE.receivers)),
        settings,
    )
    return meshed_runs(plans, run_rows, WAVELET, settings)


def checks_of(
    settings: Specfem2D, meshed: list[MeshedRun] | None = None
) -> tuple[Check, Check, Check, Check]:
    """The checks of PROFILE's runs (`meshed`, else meshed by `settings`) run by `settings`."""
    return runs_checks(runs_of(settings) if meshed is None else meshed, WAVELET, settings)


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


@pytest.fixture(scope="module")
def coarse_lens() -> list[MeshedRun]:
    """PROFILE's runs on _lens_ground, a run a shot, meshed with 2 points per wavelength."""
    return runs_of(PLANE_STRAIN.replace(points_per_wavelength=2.0), _lens_ground())


@pytest.mark.parametrize("geometry", ["axisymmetric", "plane_strain"])
def test_a_shots_mesh_is_the_one_its_run_meshes(
    specfem_runs: list[Run], geometry: Literal["axisymmetric", "plane_strain"]
) -> None:
    # A ground that changes is run in plane strain, a run a shot; one that is the same all along
    # is run once, its mesh holding every shot's distances.
    settings = Specfem2D(geometry=geometry, source_type="vertical")
    if geometry == "plane_strain":
        ground = ProfileGround(
            change=LateralChange.FAULT,
            left=LAYER,
            right=THICKER,
            change_start_m=6.5,
            change_end_m=6.5,
        )
        profile = PROFILE.replace(ground=ChangingGround(ground=ground), specfem2d=settings)
    else:
        ground = LAYER
        profile = PROFILE.replace(specfem2d=settings)
    model_profile(profile, workers=1)
    positions_m = shot_positions_m(profile)
    stations_m = receiver_positions_m(profile.receivers)
    meshes = [
        shot_mesh(
            ground,
            positions_m,
            shot_depths_m(profile),
            stations_m,
            receiver_depths_m(profile.receivers),
            WAVELET,
            profile.specfem2d,
            shot,
        )
        for shot in range(len(positions_m))
    ]
    assert len(positions_m) == 3 and len(specfem_runs) == (1 if geometry == "axisymmetric" else 3)
    for shot, mesh in enumerate(meshes):
        run = specfem_runs[0 if geometry == "axisymmetric" else shot]
        files = mesh_files(mesh)
        assert files == {name: run.files[name] for name in files}


def test_a_layered_profiles_runs_hold_their_checks() -> None:
    found = checks_of(PLANE_STRAIN)
    assert [check.name for check in found] == NAMES
    assert all(check.verdict == "holds" and check.shot_indices == () for check in found), found
    resolution, shapes, time_step, edges = (check.found for check in found)
    assert re.fullmatch(
        r"The worst element has [\d.]+ points per shear wavelength at the source's top frequency, "
        rf"{WAVELET.highest_frequency_hz:.3g} Hz\. At least 5 are needed\.",
        resolution,
    ), resolution
    assert re.fullmatch(
        r"No element is folded or has a bad corner\. Corner quality \(0 is flat, 1 is square\): "
        r"worst [\d.]+, median [\d.]+, minimum allowed 0\.1\.",
        shapes,
    ), shapes
    assert time_step == (
        "No time step is set, so each shot's step comes from its mesh and stays under that mesh's "
        "stable limit."
    )
    assert re.fullmatch(
        r"The C-PML layers are 4 elements thick \(4 or more needed\): at least [\d.]+ m at the "
        r"sides and [\d.]+ m at the bottom\.",
        edges,
    ), edges


def test_a_check_names_the_shots_of_the_runs_it_fails_in(coarse_lens: list[MeshedRun]) -> None:
    # A run a shot: each run's shots its own. Meshed with 2 points per wavelength, every run fails.
    assert [run.shot_indices for run in coarse_lens] == [(0,), (1,), (2,)]
    resolution = checks_of(PLANE_STRAIN, coarse_lens)[0]
    assert resolution.verdict == "fails" and resolution.shot_indices == (0, 1, 2)
    assert re.fullmatch(
        r"In shots 1, 2 and 3, the worst element has only [\d.]+ points per shear wavelength, and "
        r"5 are needed\.",
        resolution.found,
    ), resolution.found
    # A time step above some runs' stable limits fails in theirs alone.
    limits_s = [run.mesh.max_time_step_s for run in coarse_lens]
    typed_s = (
        (min(limits_s) + max(limits_s)) / 2
        if max(limits_s) > min(limits_s) * 1.001
        else 1.5 * min(limits_s)
    )
    failing = tuple(
        shot
        for run in coarse_lens
        if run.mesh.max_time_step_s < typed_s
        for shot in run.shot_indices
    )
    time_step = checks_of(PLANE_STRAIN.replace(time_step_s=typed_s), coarse_lens)[2]
    assert time_step.verdict == "fails" and time_step.shot_indices == failing
    assert time_step.found == (
        f"In {shots_text(failing)}, the time step of {typed_s:.3g} s is over the stable limit "
        f"(lowest {min(limits_s):.3g} s), so the run{' would' if len(failing) == 1 else 's would'} "
        "be unstable."
    )
    # Under every run's limit, it holds.
    under_s = 0.5 * min(limits_s)
    held = checks_of(PLANE_STRAIN.replace(time_step_s=under_s), coarse_lens)[2]
    assert held.verdict == "holds" and held.shot_indices == ()
    assert held.found == (
        f"{under_s:.3g} s is under the stable limit of {min(limits_s):.3g} s (the lowest of all "
        "shots)."
    )


def test_shots_are_named_from_1_four_at_most() -> None:
    assert shots_text([2]) == "shot 3"
    assert shots_text([2, 6]) == "shots 3 and 7"
    assert shots_text([2, 6, 11]) == "shots 3, 7 and 12"
    assert shots_text([0, 1, 2, 3]) == "shots 1, 2, 3 and 4"
    assert shots_text(range(12)) == "shots 1, 2, 3 and 9 more"


def test_each_check_fails_where_its_setting_is_below_the_validated() -> None:
    for settings, failing in (
        (PLANE_STRAIN.replace(points_per_wavelength=2.0), "Mesh resolution"),
        (PLANE_STRAIN.replace(pml_element_count=2), "Edges"),
    ):
        found = checks_of(settings)
        assert [check.name for check in found if check.verdict != "holds"] == [failing]
    meshed = runs_of(PLANE_STRAIN)
    fast = PLANE_STRAIN.replace(time_step_s=2 * meshed[0].mesh.max_time_step_s)
    found = checks_of(fast, meshed)
    assert [check.name for check in found if check.verdict != "holds"] == ["Time step"]
    assert found[2].verdict == "fails" and "is over the stable limit" in found[2].found


def test_the_edges_check_says_how_the_sides_and_bottom_absorb() -> None:
    for absorbing_boundary, verdict, said in (
        ("c-pml", "holds", "The C-PML layers are 4 elements thick (4 or more needed): at least "),
        ("stacey", "holds", "Stacey's condition absorbs waves at the sides and bottom, with no extra layer."),
        ("none", "warns", "Nothing absorbs waves at the sides and bottom, so they bounce back into the records."),
    ):  # fmt: skip
        edges = checks_of(PLANE_STRAIN.replace(absorbing_boundary=absorbing_boundary))[3]
        assert edges.verdict == verdict and edges.shot_indices == ()
        assert edges.found.startswith(said)
    # Only C-PML is a layer: its thickness is checked, a count asked of the others is not theirs.
    thin = checks_of(PLANE_STRAIN.replace(pml_element_count=2))[3]
    assert thin.verdict == "fails"
    assert thin.found == "The C-PML layers are only 2 elements thick, and 4 or more are needed."
    for absorbing_boundary, verdict in (("stacey", "holds"), ("none", "warns")):
        edges = checks_of(
            PLANE_STRAIN.replace(absorbing_boundary=absorbing_boundary, pml_element_count=2)
        )[3]
        assert edges.verdict == verdict and "thick" not in edges.found


def test_the_element_shapes_check_says_the_problem_and_its_shots() -> None:
    meshed = runs_of(PLANE_STRAIN)
    mesh = meshed[0].mesh
    positions_m = mesh.node_positions_m.copy()
    nodes = mesh.element_nodes[len(mesh.element_nodes) // 2]
    center_m = positions_m[nodes].mean(axis=0)
    # past the corner across the element: a bow tie, its area under zero whatever its shape
    positions_m[nodes[0]] = 3 * center_m - 2 * positions_m[nodes[0]]
    bowed = [meshed[0].replace(mesh=mesh.replace(node_positions_m=positions_m))]

    shapes = checks_of(PLANE_STRAIN, bowed)[1]

    # PROFILE's ground the same all along: one run models its three shots.
    assert shapes.verdict == "fails" and shapes.shot_indices == (0, 1, 2)
    found = re.fullmatch(
        r"In shots 1, 2 and 3, (\d+) elements? (is|are) folded( and \d+ elements? (has|have) a "
        r"corner of quality under 0\.1)?\.",
        shapes.found,
    )
    assert found is not None, shapes.found
    assert 1 <= int(found.group(1)) <= 4  # the elements sharing the moved node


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


def modeling(
    duration_s: float, run_count: int = 13, kept_count: int = 0, cores: int = 11
) -> ModelingTime:
    """A modeling of `run_count` runs (`kept_count` kept) on `cores` lasting `duration_s` (s): its
    meshing a tenth of it, its one round the rest."""
    rounds = (
        [
            ModelingRound(
                processes=(1,) * cores, round_count=1, start_s=0.0, step_s=0.9 * duration_s,
                step_count=1,
            )
        ]
        if run_count
        else []
    )  # fmt: skip
    return modeling_time(
        cores, run_count, kept_count, rounds, 0.1 * duration_s if run_count else duration_s,
        mpi=False,
    )  # fmt: skip


def test_the_time_to_model_warns_past_an_hour() -> None:
    assert pytest.approx(3_600.0) == LONG_MODELING_S
    short = modeling_time_check(modeling(1_800.0), None)
    assert (short.name, short.verdict, short.shot_indices) == ("Time to model", "holds", ())
    assert short.found == "About 30 min on 11 cores."
    long = modeling_time_check(modeling(7_200.0), ("rows", 3.04))
    assert long.verdict == "warns"
    assert long.found == (
        "About 2.0 h on 11 cores. Meshed in rows, each run would be about 3.0 times faster."
    )
    assert modeling_time_check(modeling(7_200.0), None).found == "About 2.0 h on 11 cores."
    days = modeling_time_check(modeling(3.9 * 86_400.0, cores=1), None)
    assert days.found == "About 3.9 days on one core."
    kept = modeling_time_check(modeling(600.0, run_count=3, kept_count=2), None)
    assert kept.found == (
        "About 10 min on 11 cores. 2 of 5 runs are already modeled, so the time covers only the rest."
    )
    nothing = modeling_time_check(modeling(3.0, run_count=0, kept_count=5), None)
    assert (nothing.verdict, nothing.found) == (
        "holds",
        "Nothing to run: every shot is already modeled.",
    )


def test_the_time_to_model_says_how_its_runs_share_the_cores_and_how_long_meshing_took() -> None:
    def tried(processes: tuple[int, ...], round_count: int = 1) -> ModelingRound:
        return ModelingRound(
            processes=processes, round_count=round_count, start_s=1.0, step_s=0.1, step_count=100
        )

    # 97 runs on 11 cores: 88 a core each, 11 at a time, then the last 9 split over the cores.
    split = modeling_time(
        11, 97, 0, [tried((1,) * 11, 8), tried((2, 2, *(1,) * 7))], 60.0, mpi=True
    )
    assert modeling_time_check(split, None).details == (
        "11 runs at a time, one core each, then the last 9 runs split over the 11 cores. "
        "Meshing took 60 s."
    )
    # Without Open MPI, one core a run, whatever its rounds.
    serial = modeling_time(4, 6, 3, [tried((1,) * 4), tried((1, 1))], 2.0, mpi=False)
    assert modeling_time_check(serial, None).details == (
        "One core per run, because Open MPI is missing and a run cannot be split. "
        "Meshing took 2.0 s."
    )
    # A round of its own: fewer runs than cores split over them, or one core each.
    fewer = modeling_time(11, 6, 0, [tried((2, 2, 2, 2, 2, 1))], 1.0, mpi=True)
    assert modeling_time_check(fewer, None).details == (
        "6 runs split over the 11 cores. Meshing took 1.0 s."
    )
    alone = modeling_time(1, 2, 0, [tried((1,), 2)], 1.0, mpi=True)
    assert modeling_time_check(alone, None).details == (
        "1 run at a time, one core each. Meshing took 1.0 s."
    )
    once = modeling_time(4, 3, 0, [tried((1, 1, 1))], 1.0, mpi=True)
    assert modeling_time_check(once, None).details == (
        "3 runs at a time, one core each. Meshing took 1.0 s."
    )
    # Every run modeled already: its meshing alone.
    kept = modeling_time(2, 0, 5, [], 3.0, mpi=False)
    assert modeling_time_check(kept, None).details == "Meshing took 3.0 s."
    # The other checks say all in what they found.
    assert all(check.details is None for check in checks_of(PLANE_STRAIN))


def test_the_other_meshing_is_told_where_it_runs_faster() -> None:
    plans, _ = shot_runs(
        LAYER,
        shot_positions_m(PROFILE),
        shot_depths_m(PROFILE),
        np.asarray(receiver_positions_m(PROFILE.receivers)),
        np.asarray(receiver_depths_m(PROFILE.receivers)),
        PLANE_STRAIN,
    )
    told = {
        meshing: other_meshing_speedup(
            plans[0], mesh_of(PLANE_STRAIN.replace(meshing=meshing)), WAVELET, None,
            PLANE_STRAIN.replace(meshing=meshing), 1_000.0,
        )
        for meshing in ("free", "rows")
    }  # fmt: skip
    # Told only of the faster one, the other meshing, more than 1.1 times faster.
    assert told["free"] is None or told["rows"] is None
    for meshing, speedup in told.items():
        if speedup is not None:
            assert speedup[0] != meshing and speedup[1] > 1.1
    # Rows cannot mesh a lens's closed boundary; an axisymmetric run is meshed free-form alone.
    lens = _lens_ground()
    lens_plans, _ = shot_runs(
        lens, shot_positions_m(PROFILE), shot_depths_m(PROFILE),
        np.asarray(receiver_positions_m(PROFILE.receivers)),
        np.asarray(receiver_depths_m(PROFILE.receivers)),
        PLANE_STRAIN,
    )  # fmt: skip
    assert (
        other_meshing_speedup(
            lens_plans[0], mesh_of(PLANE_STRAIN, lens), WAVELET, None, PLANE_STRAIN, 1_000.0
        )
        is None
    )
    assert (
        other_meshing_speedup(plans[0], mesh_of(AXISYMMETRIC), WAVELET, None, AXISYMMETRIC, 1_000.0)
        is None
    )


def test_a_profiles_check_meshes_its_runs_checks_them_and_times_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tried: list[list[Run]] = []

    def time_runs(
        runs: list[Run],
        workers: int = 1,
        on_progress: ProgressCallback | None = None,
        stop: threading.Event | None = None,  # noqa: ARG001
    ) -> ModelingTime:
        tried.append(runs)
        if on_progress is not None:
            on_progress(0, 1)
            on_progress(1, 1)
        return modeling_time(workers, len(runs), 0, [], mpi=False)

    monkeypatch.setattr(checks, "time_runs", time_runs)
    meshing: list[tuple[int, int]] = []
    timing: list[tuple[int, int]] = []
    places = (
        shot_positions_m(PROFILE), shot_depths_m(PROFILE),
        np.asarray(receiver_positions_m(PROFILE.receivers)),
        np.asarray(receiver_depths_m(PROFILE.receivers)), 1_000.0, 0.5, WAVELET, None,
    )  # fmt: skip
    lens = _lens_ground()

    profile = check_shots(
        lens, *places, PLANE_STRAIN, quantity="displacement", timed=True, workers=2,
        on_progress=lambda done, total: meshing.append((done, total)),
        on_timing=lambda done, total: timing.append((done, total)),
    )  # fmt: skip

    assert [check.name for check in profile.checks] == [*NAMES, "Time to model"]
    assert profile.modeling_time is not None and profile.modeling_time.run_count == 3
    assert profile.modeling_time.preparing_s > 0.0
    assert len(tried) == 1 and len(tried[0]) == 3
    # Its meshing told over its runs, then its timing over its trials, each on its own.
    assert meshing == [(0, 3), (1, 3), (2, 3), (3, 3)] and timing == [(0, 1), (1, 1)]

    # Untimed: meshed and checked, nothing tried.
    meshing.clear()
    timing.clear()
    untimed = check_shots(
        lens, *places, PLANE_STRAIN, quantity="displacement", timed=False, workers=2,
        on_progress=lambda done, total: meshing.append((done, total)),
        on_timing=lambda done, total: timing.append((done, total)),
    )  # fmt: skip
    assert untimed == ProfileCheck(checks=profile.checks[:4], modeling_time=None)
    assert len(tried) == 1 and meshing == [(0, 3), (1, 3), (2, 3), (3, 3)] and timing == []

    # A time step over a run's stable limit: the runs could not be modeled, the modeling not tried,
    # the Time to model saying so.
    limit_s = min(run.mesh.max_time_step_s for run in runs_of(PLANE_STRAIN, lens))
    unstable = check_shots(
        lens, *places, PLANE_STRAIN.replace(time_step_s=2 * limit_s), quantity="displacement",
        timed=True, workers=1,
    )  # fmt: skip
    assert unstable.modeling_time is None and len(tried) == 1
    time_step, untried = unstable.checks[2], unstable.checks[4]
    assert (time_step.name, time_step.verdict) == ("Time step", "fails")
    assert untried == Check(
        name="Time to model", found="Not measured: unstable runs are not tried.", details=None,
        verdict="warns", shot_indices=(),
    )  # fmt: skip
    # the same meshes: the other checks as they were
    assert unstable.checks[:2] + unstable.checks[3:4] == profile.checks[:2] + profile.checks[3:4]
    with pytest.raises(ValueError, match=re.escape("workers must be at least 1. Got 0.")):
        check_shots(lens, *places, PLANE_STRAIN, quantity="displacement", timed=True, workers=0)


def test_the_grid_check_counts_empty_cells(tmp_path: Path) -> None:
    # A background whose ground lies 2 m under the drawing's top leaves the cells above it empty.
    drawing = Drawing(span_m=(0.0, 10.0), depth_m=5.0, cell_m=(0.5, 0.25),
                      background=GridFile(path=Path("under.hdf5")))  # fmt: skip
    sunken = LAYER.replace(position=Coordinate(x_m=0.0, y_m=0.0, z_m=-2.0))
    ground_grid(sunken, axes(drawing)[0], 0.25, 5.0).save(tmp_path / "under.hdf5")
    under = background_cells(drawing, background_ground(drawing, tmp_path))
    empty = grid_check(drawing, painted(drawing, under))
    assert (empty.name, empty.verdict, empty.shot_indices) == ("Ground", "fails", ())
    assert empty.found == (
        "168 grid cells have no ground (x 0 to 10 m, depth 0 to 1.75 m). Cover them with a shape. "
        "The meshes are checked once this is fixed."
    )
    rock = Elastic(shear_velocity_m_per_s=450.0, compressional_velocity_m_per_s=900.0,
                   density_kg_per_m3=2_000.0)  # fmt: skip
    full = drawing.replace(background=None, layers=(Layer(name="rock", material=rock),))
    whole = grid_check(full, painted(full, None))
    assert (whole.verdict, whole.found) == ("holds", "The drawing has no gaps under the surface.")


def test_a_check_is_a_name_what_it_found_its_verdict_and_its_shots() -> None:
    check = Check(name="Mesh resolution", found="In shot 3, …", verdict="fails", shot_indices=(2,))
    assert check.model_dump() == {
        "name": "Mesh resolution",
        "found": "In shot 3, …",
        "details": None,
        "verdict": "fails",
        "shot_indices": (2,),
    }
    timed = Check(name="Time to model", found="About 2.0 h on 4 cores.",
                  details="Meshing took 3.0 s.", verdict="warns", shot_indices=())  # fmt: skip
    assert timed.model_dump()["details"] == "Meshing took 3.0 s."
    assert ProfileCheck(checks=(check,), modeling_time=None).model_dump() == {
        "checks": (check.model_dump(),),
        "modeling_time": None,
    }
