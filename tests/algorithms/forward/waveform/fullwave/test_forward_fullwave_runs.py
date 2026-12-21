"""SPECFEM2D's runs (runs): a run's files from the mesh and the settings, its key, its failures,
its stop, where it runs (a folder's programs or the image's, a CUDA build's GPU or the CPU) and
the runs kept, by the release, commit and device that modeled them; without SPECFEM2D (its
stand-ins, specfem2d_fakes)."""

import io
import math
import os
import re
import threading
import time
import warnings
from collections.abc import Callable, Mapping
from functools import cache
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from data_folder import DATA
from layered_grounds import layered
from pydantic import ValidationError
from specfem2d_fakes import LABELS, TESTED, executable, fake_docker, fake_programs
from specfem2d_settings import AXISYMMETRIC, PLANE_STRAIN

from sigpipe.algorithms.forward.waveform.fullwave import mesh, programs, runs
from sigpipe.algorithms.forward.waveform.fullwave.programs import ProgramsMissing
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.forward.mesh import Mesh
from sigpipe.objects.forward.modeling import MotionQuantity, Specfem2D
from sigpipe.objects.forward.wavelet import BandWavelet, Ricker, Wavelet, wavelet_at
from sigpipe.objects.grounds.velocity_model import VelocityModel, VelocitySection
from sigpipe.running.tasks import Stopped

LAYER = layered(
    thicknesses_m=(5.0, 1_000.0),
    shear_velocities_m_per_s=(150.0, 450.0),
    compressional_velocities_m_per_s=(300.0, 900.0),
    densities_kg_per_m3=(1_800.0, 2_000.0),
)
WAVELET = BandWavelet(min_frequency_hz=10.0, max_frequency_hz=40.0)
STATION_POSITIONS_M = np.array([1.0, 2.0, 4.0, 6.0])
SAMPLING_FREQUENCY_HZ = 1_000.0


# The value of a seismogram's samples whose four bytes are each 0o100 (_solver's).
FILLED = float(np.frombuffer(bytes([0o100]) * 4, dtype="<f4")[0])
# How far a source time function may lie from another machine's, as a fraction of its peak: numpy
# rounds the last bits of its exponentials, logarithms and powers by the machine's SIMD (5e-15 of
# its peak between AVX-512's and AVX2's).
SOURCE_TIME_FUNCTION_MARGIN = 1e-12


@pytest.fixture
def cache_folder(nowhere: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The runs kept in a folder of their own, SPECFEM2D found nowhere unless a test puts it
    there (conftest's nowhere)."""
    monkeypatch.setenv(runs.CACHE_VARIABLE, str(nowhere / "cache"))
    return nowhere / "cache"


def _specfem2d(
    folder: Path, monkeypatch: pytest.MonkeyPatch, record: Mapping[str, object] = TESTED
) -> Path:
    """A build of SPECFEM2D in `folder` (specfem2d_fakes': programs that do nothing, the install
    command's `record` beside them), named by SIGPIPE_SPECFEM2D; the system's tools on the PATH,
    for the stand-ins a test writes there."""
    fake_programs(folder, record)
    monkeypatch.setenv(programs.VARIABLE, str(folder))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    return folder


def _solver(run: runs.Run, log: Path, byte: int = 0) -> str:
    """A solver standing for SPECFEM2D's: it logs its Par_file's GPU_MODE, then writes `run`'s
    seismograms, each of their bytes `byte` (zeros by default)."""
    byte_count = 4 * run.station_count * run.sample_count
    return (
        f'grep "^GPU_MODE" DATA/Par_file >> "{log}"\n'
        f"head -c {byte_count} /dev/zero | tr '\\000' '\\{byte:03o}' "
        f"> {runs._SEISMOGRAMS_FILE}"  # pyright: ignore[reportPrivateUsage]
    )


def _side(ground: VelocityModel) -> Mesh:
    return mesh.side_mesh(
        ground,
        0.0,
        0.0,
        STATION_POSITIONS_M,
        np.zeros(STATION_POSITIONS_M.size),
        WAVELET.highest_frequency_hz,
        WAVELET.min_frequency_hz,
    )


@cache
def _mesh() -> Mesh:
    return _side(LAYER)


@cache
def _section() -> Mesh:
    return mesh.section_mesh(
        LAYER,
        0.0,
        0.0,
        STATION_POSITIONS_M,
        np.zeros(STATION_POSITIONS_M.size),
        WAVELET.highest_frequency_hz,
        WAVELET.min_frequency_hz,
    )


def _square(axisymmetric: bool) -> Mesh:
    """A mesh made by hand, two elements under a surface falling from 0.5 m to 0 (r or x from -2
    or 0 to 2 m), of one material: what a run writes of a mesh, without Gmsh."""
    shape = (2, mesh.GLL_POINT_COUNT, mesh.GLL_POINT_COUNT)
    left_m = 0.0 if axisymmetric else -2.0
    return Mesh(
        node_positions_m=np.array(
            [[left_m, -2.0], [0.0, -2.0], [2.0, -2.0], [left_m, 0.5], [0.0, 0.25], [2.0, 0.0]]
        ),
        element_nodes=np.array([[0, 1, 4, 3], [1, 2, 5, 4]]),
        densities_kg_per_m3=np.full(shape, 1_800.0),
        compressional_velocities_m_per_s=np.full(shape, 600.0),
        shear_velocities_m_per_s=np.full(shape, 250.0),
        axial_edges=np.array([[0, 0, 3]]) if axisymmetric else np.zeros((0, 3), dtype=np.int64),
        pml_regions=np.array([[1, 1]]),
        absorbing_edges=np.array([[1, 1, 2, 1], [1, 2, 5, 2]]),
        surface_points_m=np.array([[left_m, 0.5], [0.0, 0.25], [2.0, 0.0]]),
        max_time_step_s=1e-4,
        axisymmetric=axisymmetric,
    )


def _hill() -> VelocitySection:
    """LAYER under a surface sloping up from 1 m below 0 at the shot, a fifth along x: a column
    every metre, a step of a fifth of a metre between each two."""
    return VelocitySection(
        models=tuple(
            LAYER.replace(position=Coordinate(x_m=x_m, y_m=0.0, z_m=0.2 * x_m - 1.0))
            for x_m in np.arange(-45.0, 46.0)
        )
    )


def _run(on: Mesh | None = None, **changed: object) -> runs.Run:
    given: dict[str, object] = {
        "source_depth_m": 0.0,
        "station_positions_m": STATION_POSITIONS_M,
        "wavelet": WAVELET,
        "quality_factor": 30.0,
        "sampling_frequency_hz": SAMPLING_FREQUENCY_HZ,
        "duration_s": 0.5,
        "settings": AXISYMMETRIC,  # the side's
    }
    given.update(changed)
    given.setdefault("station_depths_m", np.zeros(len(given["station_positions_m"])))  # pyright: ignore[reportArgumentType]
    return runs.prepare(on or _mesh(), **given)  # pyright: ignore[reportArgumentType]


def _entries(run: runs.Run, name: str = "DATA/Par_file") -> dict[str, str]:
    """The entries of the run's file `name` (its Par_file, or its SOURCE)."""
    rows = run.files[name].decode().splitlines()
    return {row.split("=")[0].strip(): row.split("=", 1)[1].strip() for row in rows if "=" in row}


def _par_file_entries(run: runs.Run) -> dict[str, str]:
    """The run's Par_file entries."""
    return _entries(run)


def _materials(run: runs.Run) -> list[list[str]]:
    """The run's materials, a row each after nbmodels: number, 1, density, Vp, Vs, 0, 0, Qκ, Qμ,
    then zeros."""
    rows = run.files["DATA/Par_file"].decode().splitlines()
    row_index = next(i for i, row in enumerate(rows) if row.startswith("nbmodels"))
    return [
        row.split()
        for row in rows[row_index + 1 : row_index + 1 + int(rows[row_index].split("=")[1])]
    ]


def _model(run: runs.Run, name: str) -> np.ndarray:
    """The run's model file of `name` (rho, vp, vs, Qkappa, Qmu): one Fortran unformatted record,
    its byte count before and after its values, single precision, (elements, GLL_POINT_COUNT,
    GLL_POINT_COUNT)."""
    data = run.files[f"DATA/proc000000_{name}.bin"]
    byte_count = int(np.frombuffer(data[:4], dtype="<i4")[0])
    assert len(data) == byte_count + 8 and data[-4:] == data[:4]
    return np.frombuffer(data[4:-4], dtype="<f4").reshape(
        -1, mesh.GLL_POINT_COUNT, mesh.GLL_POINT_COUNT
    )


def test_a_runs_key_is_every_file_it_reads() -> None:
    run = _run()
    assert _run().key == run.key
    assert {"DATA/Par_file", "DATA/SOURCE", "DATA/STATIONS", "DATA/stf.txt"} <= set(run.files)
    for name, data in run.files.items():
        assert run.replace(files={**run.files, name: data + b"\n"}).key != run.key, name
    others = (
        _run(quality_factor=20.0),
        _run(station_positions_m=STATION_POSITIONS_M + 0.5),
        _run(wavelet=BandWavelet(min_frequency_hz=10.0, max_frequency_hz=35.0)),
        _run(duration_s=0.6),
        _run(settings=AXISYMMETRIC.replace(max_pml_stretching=4.0)),
    )
    assert len({run.key, *(other.key for other in others)}) == 1 + len(others)


def test_the_pml_is_damped_for_the_grounds_slowest_s_wave() -> None:
    # SPECFEM2D damps its C-PML for the ground's fastest P wave (900 m/s here), which grows on a
    # ground whose S waves are far slower: damped vpmax / vs_min (6) times less, 2 at least.
    def damping(ground: VelocityModel, settings: Specfem2D | None = None) -> str:
        side = _side(ground)
        run = runs.prepare(
            side,
            0.0,
            STATION_POSITIONS_M,
            np.zeros(STATION_POSITIONS_M.size),
            WAVELET,
            30.0,
            SAMPLING_FREQUENCY_HZ,
            0.5,
            settings or AXISYMMETRIC,
        )
        return _par_file_entries(run)["damping_change_factor_elastic"]

    assert damping(LAYER) == "6.0d0"
    even = layered(
        thicknesses_m=(10.0, 1_000.0),
        shear_velocities_m_per_s=(200.0, 200.0),
        compressional_velocities_m_per_s=(360.0, 360.0),
        densities_kg_per_m3=(1_800.0, 1_800.0),
    )
    assert damping(even) == "2.0d0"
    assert damping(LAYER, AXISYMMETRIC.replace(pml_damping=3.5)) == "3.5d0"
    assert runs.pml_damping(_mesh(), AXISYMMETRIC) == 6.0


def test_steps_per_sample_hold_the_stable_step() -> None:
    side = _mesh()
    steps_in_sample = runs.steps_per_sample(side, SAMPLING_FREQUENCY_HZ, AXISYMMETRIC)
    assert (
        1 / (SAMPLING_FREQUENCY_HZ * steps_in_sample)
        <= side.max_time_step_s
        < 1 / (SAMPLING_FREQUENCY_HZ * (steps_in_sample - 1))
    )
    given_time_step_s = side.max_time_step_s / 3
    steps_in_sample = runs.steps_per_sample(
        side, SAMPLING_FREQUENCY_HZ, AXISYMMETRIC.replace(time_step_s=given_time_step_s)
    )
    assert (
        1 / (SAMPLING_FREQUENCY_HZ * steps_in_sample)
        <= given_time_step_s
        < 1 / (SAMPLING_FREQUENCY_HZ * (steps_in_sample - 1))
    )
    with pytest.raises(ValueError, match="time_step_s"):
        runs.steps_per_sample(
            side, SAMPLING_FREQUENCY_HZ, AXISYMMETRIC.replace(time_step_s=2 * side.max_time_step_s)
        )


def test_a_runs_mesh_files_are_its_meshs() -> None:
    files = runs.mesh_files(_mesh())
    run = _run()
    assert files == {name: run.files[name] for name in files}


def test_a_runs_ground_is_its_meshs_values_by_the_point() -> None:
    # SPECFEM2D's model by the point (MODEL = gll): each GLL point's density, Vp and Vs, its
    # elements all of one material, elastic, whose own values the model's replace.
    side = _mesh()
    run = _run()
    assert _par_file_entries(run)["MODEL"] == "gll"
    (material,) = _materials(run)
    assert material[:2] == ["1", "1"]
    assert run.files["DATA/materials_file"] == b"1\n" * len(side.element_nodes)
    for name, values in zip(
        ("rho", "vp", "vs"),
        (
            side.densities_kg_per_m3,
            side.compressional_velocities_m_per_s,
            side.shear_velocities_m_per_s,
        ),
        strict=True,
    ):
        np.testing.assert_array_equal(_model(run, name), values.astype(np.float32))
    # Viscoelastic, its Qκ and Qμ at every point; elastic, none.
    np.testing.assert_array_equal(_model(run, "Qkappa"), 30.0)
    np.testing.assert_array_equal(_model(run, "Qmu"), 30.0)
    elastic = _run(quality_factor=None)
    assert not {"DATA/proc000000_Qkappa.bin", "DATA/proc000000_Qmu.bin"} & set(elastic.files)


def test_the_settings_reach_the_par_file() -> None:
    passed = (("time_stepping_scheme", 2), ("OUTPUT_ENERGY", True))
    entries = _par_file_entries(
        _run(settings=AXISYMMETRIC.replace(max_pml_stretching=4.0, par_file_entries=passed))
    )
    assert entries["K_MAX_PML"] == "4.0d0"
    assert entries["time_stepping_scheme"] == "2" and entries["OUTPUT_ENERGY"] == ".true."
    assert entries["GPU_MODE"] == ".false."  # a CUDA build's GPU written where the run is run
    assert (
        entries["AXISYM"] == ".true."
        and _par_file_entries(_run(on=_section()))["AXISYM"] == ".false."
    )


def test_stacey_absorbs_at_the_meshs_outer_edges_in_place_of_its_pml() -> None:
    # One mesh, written alike under either condition (a Stacey run's mesh has no layer:
    # shots.pml_element_count); its absorbing edges the section's bottom, right and left (1, 2,
    # 4), not its surface. SPECFEM2D has no Stacey on
    # the axis (its error: "not implemented for axisymmetric simulations").
    pml, stacey = (
        _run(on=_section(), settings=PLANE_STRAIN.replace(absorbing_boundary=absorbing_boundary))
        for absorbing_boundary in ("c-pml", "stacey")
    )
    assert _par_file_entries(pml)["PML_BOUNDARY_CONDITIONS"] == ".true."
    assert _par_file_entries(pml)["STACEY_ABSORBING_CONDITIONS"] == ".false."
    assert _par_file_entries(stacey)["PML_BOUNDARY_CONDITIONS"] == ".false."
    assert _par_file_entries(stacey)["STACEY_ABSORBING_CONDITIONS"] == ".true."
    edge_rows = stacey.files["DATA/absorbing_surface_file"].decode().splitlines()[1:]
    assert {int(row.split()[-1]) for row in edge_rows} == {1, 2, 4}
    assert {name: data for name, data in stacey.files.items() if name != "DATA/Par_file"} == {
        name: data for name, data in pml.files.items() if name != "DATA/Par_file"
    }
    with pytest.raises(ValidationError, match="Stacey"):
        AXISYMMETRIC.replace(absorbing_boundary="stacey")


def test_free_edges_write_no_absorbing_condition() -> None:
    # Free edges: neither C-PML nor Stacey's condition, on the mesh a Stacey run writes: the
    # waves reflect off the domain's sides and bottom.
    stacey, free = (
        _run(on=_section(), settings=PLANE_STRAIN.replace(absorbing_boundary=absorbing_boundary))
        for absorbing_boundary in ("stacey", "none")
    )
    entries = _par_file_entries(free)
    assert entries["PML_BOUNDARY_CONDITIONS"] == ".false."
    assert entries["STACEY_ABSORBING_CONDITIONS"] == ".false."
    assert {name: data for name, data in free.files.items() if name != "DATA/Par_file"} == {
        name: data for name, data in stacey.files.items() if name != "DATA/Par_file"
    }


def test_free_edges_are_allowed_in_an_axisymmetric_run() -> None:
    entries = _par_file_entries(_run(settings=AXISYMMETRIC.replace(absorbing_boundary="none")))
    assert entries["AXISYM"] == ".true."
    assert entries["PML_BOUNDARY_CONDITIONS"] == ".false."
    assert entries["STACEY_ABSORBING_CONDITIONS"] == ".false."


def test_an_axisymmetric_run_is_meshed_free_form() -> None:
    # In rows, the source's column, as narrow as its nearest station is near, would run straight
    # down the axis into the bottom C-PML, where SPECFEM2D's axisymmetric C-PML grows.
    with pytest.raises(ValidationError, match="an axisymmetric run is meshed free-form"):
        AXISYMMETRIC.replace(meshing="rows")
    PLANE_STRAIN.replace(meshing="rows")


def test_without_a_quality_factor_a_run_is_elastic() -> None:
    run = _run(quality_factor=None)
    assert _par_file_entries(run)["ATTENUATION_VISCOELASTIC"] == ".false."
    assert {(row[7], row[8]) for row in _materials(run)} == {("9999.0", "9999.0")}
    assert "DATA/proc000000_Qmu.bin" not in run.files
    assert _par_file_entries(_run())["ATTENUATION_VISCOELASTIC"] == ".true."
    with pytest.raises(ValueError, match="takes no bulk_quality_factor"):
        _run(quality_factor=None, settings=AXISYMMETRIC.replace(bulk_quality_factor=50.0))
    with pytest.raises(ValueError, match="takes no bulk_quality_factor"):
        runs.check_quality_factor(None, PLANE_STRAIN.replace(bulk_quality_factor=50.0))
    runs.check_quality_factor(None, PLANE_STRAIN)  # an elastic profile without a bulk one
    runs.check_quality_factor(30.0, PLANE_STRAIN.replace(bulk_quality_factor=50.0))


def test_the_bulk_quality_factor_stands_apart_from_the_shear_one_the_profiles_quality_factor() -> (
    None
):
    def quality_factors(run: runs.Run) -> tuple[set[float], set[float]]:
        """The run's Qκ and Qμ at its points."""
        return tuple(set(_model(run, name).ravel().tolist()) for name in ("Qkappa", "Qmu"))  # pyright: ignore[reportReturnType]  # two names, two sets

    assert quality_factors(_run()) == ({30.0}, {30.0})
    assert quality_factors(_run(settings=AXISYMMETRIC.replace(bulk_quality_factor=60.0))) == (
        {60.0},
        {30.0},
    )
    # A Q past SPECFEM2D's none (NO_ATTENUATION_QUALITY_FACTOR) is written as none.
    none = runs.NO_ATTENUATION_QUALITY_FACTOR
    assert quality_factors(_run(quality_factor=1e6)) == ({none}, {none})


def test_the_standard_linear_solids_are_the_settings() -> None:
    assert _par_file_entries(_run())["N_SLS"] == "3"
    assert (
        _par_file_entries(_run(settings=AXISYMMETRIC.replace(standard_linear_solid_count=5)))[
            "N_SLS"
        ]
        == "5"
    )
    for wrong in (0, 6):
        with pytest.raises(ValidationError, match="standard_linear_solid_count"):
            AXISYMMETRIC.replace(standard_linear_solid_count=wrong)


def test_the_source_is_a_vertical_force_a_horizontal_one_or_an_explosion() -> None:
    vertical = _entries(_run(), "DATA/SOURCE")
    assert vertical["source_type"] == "1" and float(vertical["anglesource"]) == 0
    explosion = _entries(
        _run(on=_section(), settings=PLANE_STRAIN.replace(source_type="explosion")), "DATA/SOURCE"
    )
    assert explosion["source_type"] == "2"
    assert [float(explosion[name]) for name in ("Mxx", "Mzz", "Mxz")] == [1, 1, 0]
    across = Specfem2D(geometry="plane_strain", source_type="horizontal")
    horizontal = _entries(_run(on=_section(), settings=across), "DATA/SOURCE")
    assert horizontal["source_type"] == "1" and float(horizontal["anglesource"]) == 90
    with pytest.raises(ValidationError, match="horizontal"):  # not the same all round the axis
        Specfem2D(geometry="axisymmetric", source_type="horizontal")
    with pytest.raises(ValidationError, match="explosion"):  # SPECFEM2D's: forces only there
        Specfem2D(geometry="axisymmetric", source_type="explosion")


def test_a_force_of_1_n_is_an_axisymmetric_runs_factor_one_over_2_pi_and_a_sections_1() -> None:
    # SPECFEM2D's axisymmetric equations are per radian: a force of 1 N takes 1/(2π). A section's
    # force is 1 N a metre across it.
    axisymmetric = _entries(_run(), "DATA/SOURCE")
    section = _entries(_run(on=_section(), settings=PLANE_STRAIN), "DATA/SOURCE")
    assert float(axisymmetric["factor"]) == pytest.approx(1 / (2 * math.pi), rel=1e-14)
    assert float(section["factor"]) == 1.0


def test_the_geometry_and_the_source_are_for_the_settings_to_say() -> None:
    # What the data are: a line source's records or a point source's, a force or an explosion.
    with pytest.raises(ValidationError, match="geometry"):
        Specfem2D.model_validate({"source_type": "vertical"})
    with pytest.raises(ValidationError, match="source_type"):
        Specfem2D.model_validate({"geometry": "plane_strain"})


def test_the_time_step_is_the_meshs_stable_one_or_the_one_given() -> None:
    stable_s = _mesh().max_time_step_s
    time_step_s = float(_par_file_entries(_run())["DT"])
    steps_in_sample = int(_par_file_entries(_run())["NTSTEP_BETWEEN_OUTPUT_SAMPLE"])
    assert (
        time_step_s <= stable_s
        and np.isclose(time_step_s * steps_in_sample, 1 / SAMPLING_FREQUENCY_HZ)
        and time_step_s > stable_s / 2
    )
    given_entries = _par_file_entries(_run(settings=AXISYMMETRIC.replace(time_step_s=stable_s / 3)))
    assert float(given_entries["DT"]) <= stable_s / 3 and np.isclose(
        float(given_entries["DT"]) * int(given_entries["NTSTEP_BETWEEN_OUTPUT_SAMPLE"]),
        1 / SAMPLING_FREQUENCY_HZ,
    )
    with pytest.raises(ValueError, match="time_step_s"):
        _run(settings=AXISYMMETRIC.replace(time_step_s=2 * stable_s))


def test_par_file_entries_never_set_what_the_runs_write() -> None:
    # Among them those that would change the run silently: the mesh files' 4 nodes an element
    # (NGNOD), the record's time zero (USER_T0) and its vertical component (anglerec); and the
    # GPU's, which the programs found decide.
    runs.check_par_file_entries([("time_stepping_scheme", 2)])  # passed through
    for entry in (
        "AXISYM", "NSTEP", "DT", "NSOURCES", "mesh_file", "K_MAX_PML", "seismotype", "NGNOD",
        "USER_T0", "anglerec", "N_SLS", "ATTENUATION_VISCOELASTIC", "STACEY_ABSORBING_CONDITIONS",
        "GPU_MODE",
    ):  # fmt: skip
        with pytest.raises(ValueError, match=f"par_file_entries: {entry} is set from "):
            runs.check_par_file_entries([(entry, 1)])
    for entry, source in (("DT", "the time step"), ("GPU_MODE", "the SPECFEM2D build found")):
        with pytest.raises(
            ValueError, match=re.escape(f"{entry} is set from {source}. Remove it.")
        ):
            runs.check_par_file_entries([(entry, 1)])
    with pytest.raises(ValueError, match="NOT_AN_ENTRY is not an entry of SPECFEM2D's Par_file"):
        runs.check_par_file_entries([("NOT_AN_ENTRY", 1)])
    with pytest.raises(
        ValueError, match="DT is set from the time step"
    ):  # checked as a run is prepared
        _run(settings=AXISYMMETRIC.replace(par_file_entries=(("DT", 1e-4),)))


@pytest.mark.parametrize("meshed", ["side", "section"])
def test_the_stations_and_the_source_stand_on_the_meshs_surface(meshed: str) -> None:
    side = meshed == "side"
    station_positions_m = (
        STATION_POSITIONS_M if side else np.concatenate((-STATION_POSITIONS_M, STATION_POSITIONS_M))
    )
    mesh_of, geometry = (
        (mesh.side_mesh, "axisymmetric") if side else (mesh.section_mesh, "plane_strain")
    )
    hill = mesh_of(
        _hill(),
        0.0,
        0.0,
        station_positions_m,
        np.zeros(station_positions_m.size),
        WAVELET.highest_frequency_hz,
        WAVELET.min_frequency_hz,
    )
    run = _run(
        on=hill,
        station_positions_m=station_positions_m,
        settings=Specfem2D(geometry=geometry, source_type="vertical"),
    )
    rows = [row.split() for row in run.files["DATA/STATIONS"].decode().splitlines()]
    r, z = hill.surface_points_m.T
    assert [float(row[2]) for row in rows] == station_positions_m.tolist()
    np.testing.assert_allclose(
        [float(row[3]) for row in rows], np.interp(station_positions_m, r, z)
    )
    source_entries = _entries(run, "DATA/SOURCE")
    assert float(source_entries["xs"]) == 0.0
    assert float(source_entries["zs"]) == pytest.approx(float(np.interp(0.0, r, z)))
    assert float(source_entries["zs"]) == pytest.approx(-1.0)
    level = _run()  # a level ground: its files as before, z 0
    assert all(
        row.split()[3] == "0.0" for row in level.files["DATA/STATIONS"].decode().splitlines()
    )
    assert _entries(level, "DATA/SOURCE")["zs"] == "0.0"


@pytest.mark.parametrize("meshed", ["side", "section"])
def test_a_buried_shot_and_its_stations_stand_at_their_depths_below_the_meshs_surface(
    meshed: str,
) -> None:
    # SPECFEM2D places a source and a station by their x and z (no burial of a station: its z),
    # each its depth under the mesh's surface where it stands.
    side = meshed == "side"
    station_positions_m = (
        STATION_POSITIONS_M if side else np.concatenate((-STATION_POSITIONS_M, STATION_POSITIONS_M))
    )
    station_depths_m = np.linspace(0.0, 3.0, station_positions_m.size)  # the first on the surface
    mesh_of, geometry = (
        (mesh.side_mesh, "axisymmetric") if side else (mesh.section_mesh, "plane_strain")
    )
    hill = mesh_of(
        _hill(),
        0.0,
        1.5,
        station_positions_m,
        station_depths_m,
        WAVELET.highest_frequency_hz,
        WAVELET.min_frequency_hz,
    )
    run = _run(
        on=hill,
        source_depth_m=1.5,
        station_positions_m=station_positions_m,
        station_depths_m=station_depths_m,
        settings=Specfem2D(geometry=geometry, source_type="vertical"),
    )
    rows = [row.split() for row in run.files["DATA/STATIONS"].decode().splitlines()]
    r, z = hill.surface_points_m.T
    assert [float(row[2]) for row in rows] == station_positions_m.tolist()
    np.testing.assert_allclose(
        [float(row[3]) for row in rows], np.interp(station_positions_m, r, z) - station_depths_m
    )
    assert all(row[4:] == ["0.0", "0.0"] for row in rows)
    source_entries = _entries(run, "DATA/SOURCE")
    assert source_entries["source_surf"] == ".false." and float(source_entries["xs"]) == 0.0
    assert float(source_entries["zs"]) == pytest.approx(float(np.interp(0.0, r, z)) - 1.5)


def test_a_run_at_the_surface_without_frames_writes_its_files_as_before() -> None:
    # Their keys, the digests of every file they read, as the code before the depths and the
    # frames wrote them (2026-12-09, commit c42ce6a): their runs kept are read again. Their source
    # time functions within SOURCE_TIME_FUNCTION_MARGIN of those then (kept in tests/data), their
    # other files byte for byte (the keys with those then).
    side = runs.prepare(
        _square(True),
        0.0,
        np.array([0.5, 1.0, 1.75]),
        np.zeros(3),
        BandWavelet(min_frequency_hz=10.0, max_frequency_hz=40.0),
        30.0,
        1_000.0,
        0.05,
        AXISYMMETRIC,
    )
    section = runs.prepare(
        _square(False),
        0.0,
        np.array([-1.5, 0.5, 1.75]),
        np.zeros(3),
        Ricker(peak_frequency_hz=25.0),
        None,
        500.0,
        0.04,
        PLANE_STRAIN.replace(absorbing_boundary="stacey", source_type="horizontal"),
    )
    for run, name, key in (
        (side, "side", "4dd143239441439e15abe7594e7ebbc02af769af4afe37d75cec24536071b2ad"),
        (section, "section", "9d0ea57cbd4dbd3b8f0afcd06739e1a6c08500818582fe07cee168c00564ed96"),
    ):
        kept = (DATA / f"{name}_source_time_function_reference.txt").read_bytes()
        written_samples, kept_samples = (
            np.loadtxt(io.BytesIO(text)) for text in (run.files["DATA/stf.txt"], kept)
        )
        np.testing.assert_allclose(
            written_samples,
            kept_samples,
            rtol=0,
            atol=SOURCE_TIME_FUNCTION_MARGIN * np.abs(kept_samples[:, 1]).max(),
        )
        assert run.replace(files=run.files | {"DATA/stf.txt": kept}).key == key


@pytest.mark.parametrize(
    ("quantity", "image_type"), [("displacement", 1), ("velocity", 2), ("acceleration", 3)]
)
def test_a_run_with_frames_dumps_its_wavefield_every_step_count_over_frame_count_steps(
    quantity: MotionQuantity, image_type: int
) -> None:
    # SPECFEM2D's dumps, binary, the record's quantity; the run's files otherwise as without them.
    plain = _run()
    framed = _run(frames=runs.Frames(frame_count=7, quantity=quantity))
    entries, plain_entries = _par_file_entries(framed), _par_file_entries(plain)
    step_count = int(entries["NSTEP"])
    dumps = {
        "output_wavefield_dumps": ".true.",
        "use_binary_for_wavefield_dumps": ".true.",
        "imagetype_wavefield_dumps": str(image_type),
        "NTSTEP_BETWEEN_OUTPUT_IMAGES": str(step_count // 7),
    }
    assert entries == plain_entries | dumps
    assert {name for name in framed.files if framed.files[name] != plain.files[name]} == {
        "DATA/Par_file"
    }
    assert framed.frame_steps == tuple(step_count // 7 * k for k in range(1, 8))
    assert plain.frame_steps == () and framed.time_step_s == float(entries["DT"])
    assert framed.key != plain.key
    with pytest.raises(ValidationError, match="frame_count"):
        runs.Frames(frame_count=0, quantity=quantity)
    with pytest.raises(ValueError, match="frames: at most"):
        _run(frames=runs.Frames(frame_count=step_count + 1, quantity=quantity))
    for entry in ("output_wavefield_dumps", "NTSTEP_BETWEEN_OUTPUT_IMAGES"):
        with pytest.raises(ValueError, match=f"{entry} is set from the waves' frames"):
            runs.check_par_file_entries([(entry, 1)])


@pytest.mark.parametrize(
    "wavelet", [WAVELET, Ricker(peak_frequency_hz=20.0)], ids=["band", "ricker"]
)
def test_the_time_function_is_the_wavelets_causal_half_integral(wavelet: Wavelet) -> None:
    run = _run(wavelet=wavelet, duration_s=1.0)
    times_s, source_time_function = np.loadtxt(io.BytesIO(run.files["DATA/stf.txt"])).T
    time_step_s = float(times_s[1] - times_s[0])
    assert times_s[0] == 0.0 and np.allclose(np.diff(times_s), time_step_s, rtol=0, atol=1e-12)
    assert source_time_function[0] == 0.0  # nothing before the wavelet's onset, the run's start
    # Its spectrum times (i2πf)^½ is the wavelet's, from its onset (lead_time_s before its time
    # zero), over the band and its top edge (its tail, cut where the file ends, leaves 5e-5).
    padded_sample_count = 2 * times_s.size
    frequencies_hz = np.fft.rfftfreq(padded_sample_count, time_step_s)
    back = np.fft.rfft(source_time_function, padded_sample_count) * np.sqrt(
        2j * np.pi * frequencies_hz
    )
    shape = np.fft.rfft(wavelet_at(wavelet, times_s - wavelet.lead_time_s), padded_sample_count)
    band = (frequencies_hz >= wavelet.min_frequency_hz) & (
        frequencies_hz <= wavelet.highest_frequency_hz
    )
    assert np.abs(back - shape)[band].max() <= 1e-4 * np.abs(shape).max()


def _seismograms_written(folder: Path, run: runs.Run, value: float) -> None:
    """`run`'s seismograms written in its `folder` as SPECFEM2D writes them, every sample
    `value`."""
    path = folder / runs._SEISMOGRAMS_FILE  # pyright: ignore[reportPrivateUsage]
    path.parent.mkdir(exist_ok=True)
    np.full(run.station_count * run.sample_count, value, dtype="<f4").tofile(path)


def test_a_cached_run_is_not_run_again(
    cache_folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _specfem2d(tmp_path / "bin", monkeypatch)
    calls: list[str] = []

    def execute(
        folder: Path,
        run: runs.Run,
        _found: programs.Programs,
        _stop: threading.Event | None,
        _processes: int,
    ) -> None:
        calls.append(run.key)
        assert (folder / "DATA" / "Par_file").read_bytes() == run.files["DATA/Par_file"]
        _seismograms_written(folder, run, len(calls))

    monkeypatch.setattr(runs, "_execute", execute)
    run = _run()
    first = runs.simulate([run, run], workers=2)
    again = runs.simulate([_run()])
    assert calls == [run.key]
    assert first[0].shape == (STATION_POSITIONS_M.size, 500)
    assert all(np.array_equal(record, first[0]) for record in (*first, *again))
    assert not any((cache_folder / "scratch").iterdir())


def test_a_record_is_the_ground_moving_down_its_run_kept_as_specfem2d_wrote_it(
    cache_folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # SPECFEM2D's z points up and its vertical force at anglesource 0 pushes down (-z, since its
    # sign fix of May 2018): a record is its Uz negated, the displacement along the force,
    # downward positive. A run is kept as SPECFEM2D wrote it.
    run = _run()
    folder = _specfem2d(tmp_path / "bin", monkeypatch)
    executable(folder / "xspecfem2D", _solver(run, tmp_path / "ran.log", 0o100))
    (record,) = runs.simulate([run])
    np.testing.assert_array_equal(record, -FILLED)
    (kept,) = (cache_folder / "runs").rglob(f"{run.key}.npy")
    np.testing.assert_array_equal(np.load(kept), FILLED)


@pytest.mark.usefixtures("cache_folder")
@pytest.mark.parametrize("mpi", [False, True], ids=["serial", "mpi"])
def test_each_run_kept_is_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mpi: bool
) -> None:
    # With Open MPI, the third run is modeled on both cores once the first two are.
    _mpi(tmp_path / "bin", monkeypatch, tmp_path, TESTED | {"mpi": mpi})

    def execute(
        folder: Path,
        run: runs.Run,
        _found: programs.Programs,
        _stop: threading.Event | None,
        _processes: int,
    ) -> None:
        _seismograms_written(folder, run, 0)

    monkeypatch.setattr(runs, "_execute", execute)
    given, seen = [_run(quality_factor=quality_factor) for quality_factor in (20.0, 30.0, 40.0)], []
    runs.simulate(given, workers=2, on_progress=lambda done, total: seen.append((done, total)))
    assert seen == [(0, 3), (1, 3), (2, 3), (3, 3)]
    seen.clear()
    runs.simulate(given[:2], on_progress=lambda done, total: seen.append((done, total)))
    assert seen == [(2, 2)]  # read from the cache: done at once


def test_a_kept_run_is_read_by_a_build_of_its_release_and_commit_on_its_device(
    cache_folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Rebuilt, a release keeps its runs; another commit, or the GPU, runs them again: two builds
    # of one release share their runs, and compared, each takes a cache of its own.
    log = tmp_path / "ran.log"
    stacey = _run(_section(), settings=PLANE_STRAIN.replace(absorbing_boundary="stacey"))
    pml = _run(_section(), settings=PLANE_STRAIN)  # on a CUDA build's CPU
    assert (pml.station_count, pml.sample_count) == (stacey.station_count, stacey.sample_count)

    def modeled(name: str, byte: int, **built: object) -> list[float]:
        """The runs' first samples, modeled or read by build `name`, whose solver writes `byte`."""
        folder = _specfem2d(tmp_path / name / "bin", monkeypatch, {**TESTED, **built})
        executable(folder / "xspecfem2D", _solver(stacey, log, byte))
        return [float(seismograms[0, 0]) for seismograms in runs.simulate([stacey, pml])]

    assert modeled("first", 0) == [0.0, 0.0]
    assert modeled("rebuilt", 0o100) == [0.0, 0.0]  # the same release and commit: read
    assert modeled("cuda", 0o100, cuda=True) == [-FILLED, 0.0]  # its GPU runs one, its CPU reads
    with pytest.warns(UserWarning, match="untested"):
        assert modeled("other_commit", 0o100, commit="0" * 40) == [-FILLED, -FILLED]
    assert len(log.read_text().splitlines()) == 5
    assert {folder.name for folder in (cache_folder / "runs").iterdir()} == {
        f"{programs.SPECFEM2D_VERSION}-{programs.SPECFEM2D_COMMIT}-cpu",
        f"{programs.SPECFEM2D_VERSION}-{programs.SPECFEM2D_COMMIT}-gpu",
        f"{programs.SPECFEM2D_VERSION}-{'0' * 40}-cpu",
    }


@pytest.mark.usefixtures("cache_folder")
def test_without_specfem2d_no_run_is_modeled_nor_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run()
    executable(
        _specfem2d(tmp_path / "bin", monkeypatch) / "xspecfem2D", _solver(run, tmp_path / "ran.log")
    )
    runs.simulate([run])  # kept
    monkeypatch.delenv(programs.VARIABLE)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    with pytest.raises(ProgramsMissing, match=re.escape(programs.INSTALL_COMMAND)):
        runs.simulate([run])  # kept by a build of a release: which, the build found says
    monkeypatch.setenv(programs.VARIABLE, str(tmp_path / "missing"))
    with pytest.raises(ProgramsMissing, match=programs.VARIABLE):
        runs.simulate([run])


def test_the_runs_are_kept_in_sigpipe_s_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(runs.CACHE_VARIABLE, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert runs.cache_folder() == tmp_path / ".cache" / "sigpipe" / "specfem2d"
    monkeypatch.setenv(runs.CACHE_VARIABLE, "~/elsewhere")
    assert runs.cache_folder() == tmp_path / "elsewhere"


@pytest.mark.usefixtures("cache_folder")
@pytest.mark.parametrize(
    ("cuda", "geometry", "absorbing_boundary", "on_gpu"),
    [
        (True, "plane_strain", "stacey", True),
        (True, "plane_strain", "none", True),
        (True, "plane_strain", "c-pml", False),
        (True, "axisymmetric", "c-pml", False),
        (True, "axisymmetric", "none", False),
        (False, "plane_strain", "stacey", False),
    ],
)
def test_a_cuda_build_runs_only_plane_strain_runs_without_c_pml_on_its_gpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cuda: bool,
    geometry: Literal["plane_strain", "axisymmetric"],
    absorbing_boundary: Literal["c-pml", "stacey", "none"],
    on_gpu: bool,
) -> None:
    settings = Specfem2D(
        geometry=geometry, source_type="vertical", absorbing_boundary=absorbing_boundary
    )
    run = _run(_mesh() if geometry == "axisymmetric" else _section(), settings=settings)
    log = tmp_path / "ran.log"
    folder = _specfem2d(tmp_path / "bin", monkeypatch, {**TESTED, "cuda": cuda})
    executable(folder / "xspecfem2D", _solver(run, log))

    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        runs.simulate([run])

    assert log.read_text() == f"GPU_MODE = {'.true.' if on_gpu else '.false.'}\n"
    assert "GPU_MODE = .false." in run.files["DATA/Par_file"].decode()  # the key's files
    on_cpu = [str(warning.message) for warning in said if "use the CPU" in str(warning.message)]
    assert len(on_cpu) == int(cuda and not on_gpu)


@pytest.mark.parametrize("cuda", [False, True], ids=["cpu", "cuda"])
def test_a_run_in_the_image_runs_in_its_container(
    cache_folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cuda: bool
) -> None:
    run = _run(_section(), settings=PLANE_STRAIN.replace(absorbing_boundary="stacey"))
    inside = tmp_path / "image"  # the programs the image holds
    executable(inside / "xmeshfem2D", "exit 0")
    executable(inside / "xspecfem2D", _solver(run, tmp_path / "ran.log"))
    image = programs.CUDA_IMAGE if cuda else programs.IMAGE
    docker = fake_docker(tmp_path / "docker", {image: LABELS}, runs=inside)
    monkeypatch.setenv("PATH", str(docker))

    (record,) = runs.simulate([run])

    np.testing.assert_array_equal(record, np.zeros((run.station_count, run.sample_count)))
    asked = [row.split() for row in (docker / "docker.log").read_text().splitlines()]
    ran = [row for row in asked if row[0] == "run"]
    assert [row[-2:] for row in ran] == [[image, "xmeshfem2D"], [image, "xspecfem2D"]]
    for row in ran:
        volume = row[row.index("--volume") + 1]
        assert volume.endswith(":/run") and volume.startswith(str(cache_folder / "scratch"))
        assert ("--gpus" in row) == cuda
    gpu_mode = ".true." if cuda else ".false."
    assert (tmp_path / "ran.log").read_text() == f"GPU_MODE = {gpu_mode}\n"


def test_a_stopped_run_ends_and_leaves_nothing(
    cache_folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executable(_specfem2d(tmp_path / "bin", monkeypatch) / "xspecfem2D", "sleep 30")
    stop = threading.Event()
    threading.Timer(0.5, stop.set).start()
    started = time.perf_counter()
    with pytest.raises(Stopped):
        runs.simulate(
            [_run(quality_factor=quality_factor) for quality_factor in (20.0, 30.0, 40.0)],
            workers=2,
            stop=stop,
        )
    assert time.perf_counter() - started < 5
    assert not any((cache_folder / "scratch").iterdir())
    assert not any((cache_folder / "runs").rglob("*.npy"))


def test_a_stopped_program_is_asked_to_end_then_killed(
    cache_folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # SIGTERM first: Docker passes it on to its container's program, which a kill would leave
    # running.
    ended = tmp_path / "ended"
    asked = f"trap 'echo asked > {ended}; exit 143' TERM\nwhile :; do sleep 0.05; done"
    deaf = "trap '' TERM\nwhile :; do sleep 0.05; done"
    monkeypatch.setattr(runs, "_TERMINATION_TIMEOUT_S", 0.5)
    for solver, quality_factor in ((asked, 20.0), (deaf, 21.0)):
        folder = _specfem2d(tmp_path / f"bin{quality_factor:g}", monkeypatch)
        executable(folder / "xspecfem2D", solver)
        stop = threading.Event()
        threading.Timer(0.3, stop.set).start()
        started = time.perf_counter()
        with pytest.raises(Stopped):
            runs.simulate([_run(quality_factor=quality_factor)], stop=stop)
        assert time.perf_counter() - started < 3
    assert ended.read_text() == "asked\n"
    assert not any((cache_folder / "scratch").iterdir())


@pytest.mark.usefixtures("cache_folder")
def test_a_failed_run_says_why(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    failing = "echo 'Error: the source lies outside the mesh'\nexit 1"
    executable(_specfem2d(tmp_path / "bin", monkeypatch) / "xspecfem2D", failing)
    with pytest.raises(RuntimeError, match="the source lies outside the mesh"):
        runs.simulate([_run()])


def _mpi(
    folder: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    record: Mapping[str, object] = TESTED | {"mpi": True},
) -> Path:
    """A build of SPECFEM2D with Open MPI in `folder` (_specfem2d's, its `record` saying MPI), and
    a stand-in for Open MPI's mpirun first on the PATH, which logs its arguments into the file it
    gives, then runs its last one, the program, in its place."""
    _specfem2d(folder, monkeypatch, record)
    tools = tmp_path / "mpi"
    log = tools / "mpirun.log"
    executable(tools / "mpirun", f'echo "$@" >> "{log}"\nfor last; do :; done\nexec "$last"')
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}/usr/bin{os.pathsep}/bin")
    return log


def _launches(log: Path, program: str = "xspecfem2D") -> list[int]:
    """The processes `program` was launched on, in order, as the stand-in mpirun logged them;
    each launch with mpirun's options first."""
    launches = []
    for row in log.read_text().splitlines():
        words = row.split()
        assert words[:3] == ["--bind-to", "none", "--oversubscribe"], row
        if Path(words[-1]).name == program:
            launches.append(int(words[words.index("-np") + 1]))
    return launches


# A mesher standing for SPECFEM2D's: it logs its Par_file's NPROC into LOG, then cuts the mesh
# into as many pieces, its elements in turn on each, writing them as SPECFEM2D does (its
# mesh_partition_number.vtk, its points and cells left out).
_SPLITTING_MESHER = """#!/usr/bin/env python3
import re
processes = int(re.search(r"^NPROC = (\\d+)", open("DATA/Par_file").read(), re.M).group(1))
element_count = int(open("DATA/mesh_file").readline())
pieces = "\\n".join(str(index % processes) for index in range(element_count))
open("OUTPUT_FILES/mesh_partition_number.vtk", "w").write(
    "# vtk DataFile Version 3.1\\nmaterial model VTK file\\nASCII\\nDATASET UNSTRUCTURED_GRID\\n"
    f"CELL_DATA {element_count:12d}\\nSCALARS elem_flag integer\\nLOOKUP_TABLE default\\n"
    f"{pieces}\\n"
)
open(LOG, "a").write(f"NPROC = {processes}\\n")
"""


def _splitting_mesher(folder: Path, log: Path) -> None:
    """The mesher in `folder` (an executable already) cutting the mesh into the pieces asked
    (_SPLITTING_MESHER)."""
    (folder / "xmeshfem2D").write_text(_SPLITTING_MESHER.replace("LOG", repr(str(log))))


def _split_kept(run: runs.Run, kept_path: Path, stop: threading.Event | None) -> None:
    """`run` modeled on two processes by the build found and kept at `kept_path`."""
    runs._keep(run, programs.find_programs(), kept_path, stop, 2)  # pyright: ignore[reportPrivateUsage]


# How SPECFEM2D's solver says its fifth step.
STEP_LINE = "echo ' Time step number       5   t =    0.0005 s out of     500'"


def _fortran_record(path: Path) -> np.ndarray:
    """A ground file's one Fortran unformatted record: its values (elements, GLL_POINT_COUNT,
    GLL_POINT_COUNT)."""
    data = path.read_bytes()
    byte_count = int(np.frombuffer(data[:4], dtype="<i4")[0])
    assert len(data) == byte_count + 8 and data[-4:] == data[:4]
    return np.frombuffer(data[4:-4], dtype="<f4").reshape(
        -1, mesh.GLL_POINT_COUNT, mesh.GLL_POINT_COUNT
    )


def test_a_split_run_cuts_its_ground_by_the_meshers_pieces(
    cache_folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run()
    folder = tmp_path / "bin"
    launched = _mpi(folder, monkeypatch, tmp_path)
    _splitting_mesher(folder, tmp_path / "nproc.log")
    seen = tmp_path / "seen"
    executable(
        folder / "xspecfem2D",
        f'cp -r DATA "{seen}"\n{STEP_LINE}\n' + _solver(run, tmp_path / "ran.log"),
    )
    kept_path = tmp_path / "kept" / f"{run.key}.npy"

    _split_kept(run, kept_path, None)

    assert (tmp_path / "nproc.log").read_text() == "NPROC = 2\n"
    assert _launches(launched, "xmeshfem2D") == [1]
    assert _launches(launched) == [2]
    for name in ("rho", "vp", "vs", "Qkappa", "Qmu"):
        whole = _model(run, name)
        for piece in (0, 1):
            np.testing.assert_array_equal(
                _fortran_record(seen / f"proc{piece:06d}_{name}.bin"), whole[piece::2]
            )
    np.testing.assert_array_equal(np.load(kept_path), 0.0)
    assert not any((cache_folder / "scratch").iterdir())


def test_a_split_run_stopping_at_its_start_is_run_again_then_on_one_process(
    cache_folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run()
    folder = tmp_path / "bin"
    launched = _mpi(folder, monkeypatch, tmp_path)
    _splitting_mesher(folder, tmp_path / "nproc.log")
    executable(
        folder / "xspecfem2D",
        'grep -q "^NPROC = 1$" DATA/Par_file || { echo "Floating-point exception"; exit 136; }\n'
        + _solver(run, tmp_path / "ran.log"),
    )

    kept_path = tmp_path / "kept" / f"{run.key}.npy"
    # a record written before sigpipe's fix: whether the build has it not known
    told = (
        "SPECFEM2D stopped at its start twice on 2 processes: this run is modeled on one process. "
        "A build without sigpipe's fix to its C-PML under attenuation stops so; "
        f"`{programs.INSTALL_COMMAND}` builds it fixed. The last lines of its log:\n"
        "Floating-point exception"
    )

    with pytest.warns(UserWarning, match=f"^{re.escape(told)}$"):
        _split_kept(run, kept_path, None)

    assert _launches(launched) == [2, 2, 1]
    np.testing.assert_array_equal(np.load(kept_path), 0.0)
    assert not any((cache_folder / "scratch").iterdir())


def test_a_fixed_build_stopping_at_its_start_is_told_what_its_log_said(
    cache_folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run()
    folder = tmp_path / "bin"
    _mpi(folder, monkeypatch, tmp_path, TESTED | {"mpi": True, "cpml_attenuation_fix": True})
    _splitting_mesher(folder, tmp_path / "nproc.log")
    executable(
        folder / "xspecfem2D",
        'grep -q "^NPROC = 1$" DATA/Par_file || { echo "shared memory too small"; exit 1; }\n'
        + _solver(run, tmp_path / "ran.log"),
    )
    told = (
        "SPECFEM2D stopped at its start twice on 2 processes: this run is modeled on one process. "
        "The last lines of its log:\nshared memory too small"
    )

    with pytest.warns(UserWarning, match=f"^{re.escape(told)}$"):
        _split_kept(run, tmp_path / "kept" / f"{run.key}.npy", None)
    assert not any((cache_folder / "scratch").iterdir())


def test_a_split_run_failing_after_its_first_step_fails_as_before(
    cache_folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run()
    folder = tmp_path / "bin"
    launched = _mpi(folder, monkeypatch, tmp_path)
    _splitting_mesher(folder, tmp_path / "nproc.log")
    executable(folder / "xspecfem2D", f"{STEP_LINE}\necho 'the run went wrong'\nexit 1")

    with pytest.raises(RuntimeError, match="xspecfem2D failed"):
        _split_kept(run, tmp_path / "kept" / f"{run.key}.npy", None)

    assert _launches(launched) == [2]
    (left,) = (cache_folder / "scratch").iterdir()  # its logs kept
    assert "the run went wrong" in (left / "xspecfem2D.log").read_text()


def test_a_stop_is_never_tried_again(
    cache_folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run()
    folder = tmp_path / "bin"
    launched = _mpi(folder, monkeypatch, tmp_path)
    _splitting_mesher(folder, tmp_path / "nproc.log")
    executable(folder / "xspecfem2D", "sleep 30")
    stop = threading.Event()
    threading.Timer(0.5, stop.set).start()
    started = time.perf_counter()

    with pytest.raises(Stopped):
        _split_kept(run, tmp_path / "kept" / f"{run.key}.npy", stop)

    assert time.perf_counter() - started < 10
    assert _launches(launched) == [2]
    assert not any((cache_folder / "scratch").iterdir())


@pytest.mark.filterwarnings("error:SPECFEM2D stopped at its start")
def test_an_mpi_build_without_mpirun_says_how_to_get_it_back_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cache_folder: Path
) -> None:
    _specfem2d(tmp_path / "bin", monkeypatch, {**TESTED, "mpi": True})
    (tmp_path / "no-mpirun").mkdir()
    monkeypatch.setenv("PATH", str(tmp_path / "no-mpirun"))

    with pytest.raises(RuntimeError, match=r"mpirun is not on the PATH.*Open MPI"):
        runs.simulate([_run()], 2)  # a split run: not tried again, nor on one process

    assert not any((cache_folder / "scratch").glob("*"))  # no folder begun


@pytest.mark.usefixtures("cache_folder")
@pytest.mark.parametrize("call", [runs.simulate, runs.time_runs], ids=["simulate", "time_runs"])
def test_runs_are_modeled_on_one_core_at_least(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, call: Callable[[list[runs.Run], int], object]
) -> None:
    _specfem2d(tmp_path / "bin", monkeypatch)

    with pytest.raises(ValueError, match=r"workers must be at least 1\. Got 0\."):
        call([_run()], 0)


@pytest.mark.usefixtures("cache_folder")
def test_mpi_runs_are_allowed_as_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Open MPI's mpirun refuses root (a container's, a notebook's) unless told.
    run = _run()
    folder = tmp_path / "bin"
    _mpi(folder, monkeypatch, tmp_path)
    allowed = tmp_path / "allowed.log"
    executable(
        folder / "xspecfem2D",
        f'env | grep "^OMPI_ALLOW_RUN_AS_ROOT" | sort > "{allowed}"\n'
        + _solver(run, tmp_path / "ran.log"),
    )

    runs.simulate([run])

    assert allowed.read_text() == "OMPI_ALLOW_RUN_AS_ROOT=1\nOMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1\n"


@pytest.mark.usefixtures("cache_folder")
def test_mpi_runs_read_the_machines_layout_with_hwlocs_own_parser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # mpirun hands each process the machine's layout in XML: libxml2 2.9 (Debian's, Ubuntu's)
    # divides by zero as it starts, which SPECFEM2D's programs trap, stopping at MPI_Init.
    run = _run()
    folder = tmp_path / "bin"
    _mpi(folder, monkeypatch, tmp_path)
    told = tmp_path / "told.log"
    executable(
        folder / "xspecfem2D",
        f'env | grep "^HWLOC_LIBXML" > "{told}"\n' + _solver(run, tmp_path / "ran.log"),
    )

    runs.simulate([run])

    assert told.read_text() == "HWLOC_LIBXML=0\n"


@pytest.mark.parametrize(
    ("run_count", "cores", "split", "shared"),
    [
        (13, 11, True, (11, (6, 5))),
        (6, 11, True, (0, (2, 2, 2, 2, 2, 1))),
        (1, 11, True, (0, (11,))),
        (22, 11, True, (22, ())),
        (97, 11, True, (88, (2, 2, 1, 1, 1, 1, 1, 1, 1))),
        (13, 11, False, (13, ())),
        (3, 1, True, (3, ())),
        (0, 4, True, (0, ())),
    ],
)
def test_runs_take_a_core_each_in_rounds_the_last_round_split_over_the_cores(
    run_count: int, cores: int, split: bool, shared: tuple[int, tuple[int, ...]]
) -> None:
    assert runs.shared_cores(run_count, cores, split) == shared


def _solving(folder: Path, given: list[runs.Run], log: Path) -> None:
    """A solver in `folder` standing for SPECFEM2D's on every run of `given` (their seismograms
    alike: _solver's), its fifth step said."""
    executable(folder / "xspecfem2D", f"{STEP_LINE}\n" + _solver(given[0], log))


@pytest.mark.usefixtures("cache_folder")
def test_fewer_runs_than_cores_split_over_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "bin"
    launched = _mpi(folder, monkeypatch, tmp_path)
    _splitting_mesher(folder, tmp_path / "nproc.log")
    given = [_run(), _run(quality_factor=20.0)]
    _solving(folder, given, tmp_path / "ran.log")

    records = runs.simulate(given, workers=5)

    assert sorted(_launches(launched)) == [2, 3]
    assert len(records) == 2


@pytest.mark.usefixtures("cache_folder")
def test_the_last_round_waits_for_the_rounds_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "bin"
    launched = _mpi(folder, monkeypatch, tmp_path)
    _splitting_mesher(folder, tmp_path / "nproc.log")
    given = [_run(quality_factor=quality_factor) for quality_factor in (20.0, 30.0, 40.0)]
    _solving(folder, given, tmp_path / "ran.log")

    runs.simulate(given, workers=2)

    assert _launches(launched) == [1, 1, 2]


@pytest.mark.usefixtures("cache_folder")
def test_a_build_without_mpi_runs_a_core_each(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "bin"
    launched = _mpi(folder, monkeypatch, tmp_path, TESTED)  # mpirun there, the build without MPI
    given = [_run(), _run(quality_factor=20.0)]
    _solving(folder, given, tmp_path / "ran.log")

    records = runs.simulate(given, workers=5)

    assert not launched.exists()
    assert len(records) == 2


@pytest.mark.usefixtures("cache_folder")
def test_a_cuda_build_running_on_its_gpu_does_not_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "bin"
    launched = _mpi(folder, monkeypatch, tmp_path, TESTED | {"cuda": True, "mpi": True})
    run = _run(_section(), settings=PLANE_STRAIN.replace(absorbing_boundary="stacey"))
    _solving(folder, [run], tmp_path / "ran.log")

    runs.simulate([run], workers=4)

    assert _launches(launched) == [1]
    assert (tmp_path / "ran.log").read_text() == "GPU_MODE = .true.\n"


# A solver standing for SPECFEM2D's telling its time steps as SPECFEM2D does (its fifth, every
# NTSTEP_BETWEEN_OUTPUT_INFO, its last), each STEP_S after the one before, then writing its
# seismograms (zeros); its Par_file appended to LOG.
_CLOCKED = """#!/usr/bin/env python3
import array, re
par_file = open("DATA/Par_file").read()
def entry(name):
    return int(re.search(rf"^{name} = (\\d+)", par_file, re.M).group(1))
step_count, info_steps = entry("NSTEP"), entry("NTSTEP_BETWEEN_OUTPUT_INFO")
for step in range(1, step_count + 1):
    if step == 5 or step % info_steps == 0 or step == step_count:
        print(f"Time step number {step:7d}   t = {step * 1e-4:9.4f} s out of {step_count:7d}")
        print(f" Elapsed time in seconds =    {STEP_S * step!r}")
        print(" Mean elapsed time per time step in seconds =    0.5")
station_count = len(open("DATA/STATIONS").readlines())
sample_count = step_count // entry("NTSTEP_BETWEEN_OUTPUT_SAMPLE")
with open("OUTPUT_FILES/Uz_file_single_d.bin", "wb") as out:
    array.array("f", [0.0] * (station_count * sample_count)).tofile(out)
open(LOG, "a").write(par_file + "=====\\n")
"""
# The time a step takes as the clocked solver tells it (s), and how near a trial reads it.
CLOCKED_STEP_S = 0.01
STEP_MARGIN_S = 1e-9


def _clocked(folder: Path, log: Path) -> None:
    """The solver in `folder` (an executable already) telling its steps (_CLOCKED)."""
    solver = _CLOCKED.replace("STEP_S", repr(CLOCKED_STEP_S)).replace("LOG", repr(str(log)))
    (folder / "xspecfem2D").write_text(solver)


def _par_files(log: Path) -> list[dict[str, str]]:
    """The entries of each Par_file the clocked solver ran, in order."""
    return [
        {
            row.split("=")[0].strip(): row.split("=", 1)[1].strip()
            for row in text.splitlines()
            if "=" in row
        }
        for text in log.read_text().split("=====\n")
        if text
    ]


def _step_count(run: runs.Run) -> int:
    """The time steps `run` takes (its Par_file's NSTEP)."""
    return int(_par_file_entries(run)["NSTEP"])


@pytest.mark.usefixtures("cache_folder")
def test_a_trial_runs_a_few_hundred_steps_of_its_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run(frames=FRAMES)
    steps_in_sample = int(_par_file_entries(run)["NTSTEP_BETWEEN_OUTPUT_SAMPLE"])
    _clocked(_specfem2d(tmp_path / "bin", monkeypatch), tmp_path / "ran.log")

    timed = runs.time_runs([run])

    (tried,) = _par_files(tmp_path / "ran.log")
    trial_step_count = -(-runs.TRIAL_STEP_COUNT // steps_in_sample) * steps_in_sample
    assert trial_step_count < _step_count(run)
    assert tried["NSTEP"] == tried["NTSTEP_BETWEEN_OUTPUT_SEISMOS"] == str(trial_step_count)
    assert tried["NTSTEP_BETWEEN_OUTPUT_INFO"] == str(runs.TRIAL_INFO_STEP_COUNT)
    assert tried["output_wavefield_dumps"] == ".false."
    (timed_round,) = timed.rounds
    assert timed_round.step_count == _step_count(run)
    assert not any((runs.cache_folder() / "runs").rglob("*.npy"))  # a trial is not kept


@pytest.mark.usefixtures("cache_folder")
@pytest.mark.parametrize("mpi", [False, True], ids=["serial", "mpi"])
def test_the_modeling_time_is_its_rounds_as_tried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mpi: bool
) -> None:
    # Without Open MPI, three runs on two cores are a round of two then one of one; with it, the
    # third split over both cores.
    folder = tmp_path / "bin"
    launched = _mpi(folder, monkeypatch, tmp_path, TESTED | {"mpi": mpi})
    _splitting_mesher(folder, tmp_path / "nproc.log")
    _clocked(folder, tmp_path / "ran.log")
    given = [_run(quality_factor=quality_factor) for quality_factor in (20.0, 30.0, 40.0)]
    seen: list[tuple[int, int]] = []

    timed = runs.time_runs(given, 2, lambda done, total: seen.append((done, total)))

    assert [(tried.processes, tried.round_count) for tried in timed.rounds] == [
        ((1, 1), 1),
        ((2,) if mpi else (1,), 1),
    ]
    for tried in timed.rounds:
        assert abs(tried.step_s - CLOCKED_STEP_S) < STEP_MARGIN_S
        assert tried.step_count == _step_count(given[0])
        assert tried.start_s >= 0.0
    assert (timed.cores, timed.run_count, timed.kept_count) == (2, 3, 0)
    expected_s = sum(
        tried.round_count * (tried.start_s + tried.step_count * tried.step_s)
        for tried in timed.rounds
    )
    assert abs(timed.duration_s - expected_s) < STEP_MARGIN_S
    assert seen == [(0, 2), (1, 2), (2, 2)]
    assert (_launches(launched) == [1, 1, 2]) if mpi else not launched.exists()
    assert not any((runs.cache_folder() / "scratch").iterdir())


@pytest.mark.usefixtures("cache_folder")
def test_runs_kept_are_left_out_of_the_modeling_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept, other = _run(), _run(quality_factor=20.0)
    folder = _specfem2d(tmp_path / "bin", monkeypatch)
    _clocked(folder, tmp_path / "kept.log")
    runs.simulate([kept])
    _clocked(folder, tmp_path / "ran.log")

    timed = runs.time_runs([kept, other], 2)

    assert (timed.run_count, timed.kept_count) == (1, 1)
    ((tried,),) = [_par_files(tmp_path / "ran.log")]
    assert tried["nbmodels"] == _par_file_entries(other)["nbmodels"]


@pytest.mark.usefixtures("cache_folder")
def test_a_profile_all_kept_takes_no_trial(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _run()
    folder = _specfem2d(tmp_path / "bin", monkeypatch)
    _clocked(folder, tmp_path / "kept.log")
    runs.simulate([run])
    _clocked(folder, tmp_path / "ran.log")

    timed = runs.time_runs([run, run], 4)

    assert (timed.rounds, timed.run_count, timed.kept_count) == ((), 0, 1)
    assert abs(timed.duration_s) < STEP_MARGIN_S
    assert not (tmp_path / "ran.log").exists()


def test_a_stop_ends_the_trials_and_leaves_nothing(
    cache_folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executable(_specfem2d(tmp_path / "bin", monkeypatch) / "xspecfem2D", "sleep 30")
    stop = threading.Event()
    threading.Timer(0.5, stop.set).start()
    started = time.perf_counter()

    with pytest.raises(Stopped):
        runs.time_runs([_run(), _run(quality_factor=20.0)], 2, stop=stop)

    assert time.perf_counter() - started < 10
    assert not any((cache_folder / "scratch").iterdir())


@pytest.mark.usefixtures("cache_folder")
def test_a_solver_telling_no_step_is_refused_its_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run()
    executable(
        _specfem2d(tmp_path / "bin", monkeypatch) / "xspecfem2D", _solver(run, tmp_path / "ran.log")
    )

    with pytest.raises(RuntimeError, match="told no time step"):
        runs.time_runs([run])


# A solver standing for SPECFEM2D's: each station's record decays as exp(-i/50), plus, where
# GROWS, a tail growing to 1 at its end (a C-PML's instability), and where ECHO, a late echo
# three quarters of the way and a weaker one in its last tenth, after a quiet one.
_RECORDS = """#!/usr/bin/env python3
import array, math, re
par_file = open("DATA/Par_file").read()
step_count = int(re.search(r"^NSTEP = (\\d+)", par_file, re.M).group(1))
steps_in_sample = int(
    re.search(r"^NTSTEP_BETWEEN_OUTPUT_SAMPLE = (\\d+)", par_file, re.M).group(1))
station_count, sample_count = len(open("DATA/STATIONS").readlines()), step_count // steps_in_sample
def echo(i, fraction):
    return math.exp(-(((i - fraction * sample_count) / 8) ** 2))
values = [math.exp(-i / 50) + GROWS * math.exp((i - sample_count) / 20)
          + ECHO * 0.01 * (echo(i, 0.75) + 0.6 * echo(i, 0.96)) for i in range(sample_count)]
with open("OUTPUT_FILES/Uz_file_single_d.bin", "wb") as out:
    array.array("f", values * station_count).tofile(out)
"""


# A solver standing for SPECFEM2D's dumping its wavefield: its seismograms dying away, its four
# points' motion at a step s (from 1) s + i along r for the point i and -s along z, dumped where
# SPECFEM2D dumps it (each NTSTEP_BETWEEN_OUTPUT_IMAGES steps, at the fifth and at the last).
_DUMPS = """#!/usr/bin/env python3
import array, re
par_file = open("DATA/Par_file").read()
def entry(name):
    return int(re.search(rf"^{name} = (\\d+)", par_file, re.M).group(1))
step_count, steps_between = entry("NSTEP"), entry("NTSTEP_BETWEEN_OUTPUT_IMAGES")
station_count = len(open("DATA/STATIONS").readlines())
sample_count = step_count // entry("NTSTEP_BETWEEN_OUTPUT_SAMPLE")
with open("OUTPUT_FILES/Uz_file_single_d.bin", "wb") as out:
    array.array("f", [0.5 ** i for i in range(sample_count)] * station_count).tofile(out)
with open("OUTPUT_FILES/wavefield_grid_for_dumps.bin", "wb") as out:
    array.array("f", [0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 1.0, -1.0]).tofile(out)
for step in range(1, step_count + 1):
    if step % steps_between == 0 or step in (5, step_count):
        with open(f"OUTPUT_FILES/wavefield{step:07d}_01.bin", "wb") as out:
            array.array("f", [v for i in range(4) for v in (step + i, -step)]).tofile(out)
"""


FRAMES = runs.Frames(frame_count=4, quantity="velocity")


def _dumping(folder: Path, monkeypatch: pytest.MonkeyPatch, log: Path) -> None:
    """A build of SPECFEM2D in `folder` whose solver dumps its wavefield (_DUMPS), each of its runs
    logged in `log`."""
    solver = _DUMPS + f'open("{log}", "a").write("ran\\n")\n'
    (_specfem2d(folder, monkeypatch) / "xspecfem2D").write_text(solver)


# A solver standing for SPECFEM2D's with Open MPI dumping its wavefield (_DUMPS' points and
# motion) and saying its mesh's points (four) as SPECFEM2D's does; past its points, on one
# process, two rows of zeros (SPECFEM2D 8.1.0 writes its points padded to its elements' there),
# and on more, two of its points twice (gathered from the pieces sharing them).
_PADDED_DUMPS = """#!/usr/bin/env python3
import array, re
par_file = open("DATA/Par_file").read()
def entry(name):
    return int(re.search(rf"^{name} = (\\d+)", par_file, re.M).group(1))
step_count, steps_between = entry("NSTEP"), entry("NTSTEP_BETWEEN_OUTPUT_IMAGES")
station_count = len(open("DATA/STATIONS").readlines())
sample_count = step_count // entry("NTSTEP_BETWEEN_OUTPUT_SAMPLE")
print(" Approximate total number of grid points in the mesh")
print(" (with a few duplicates coming from MPI buffers):            4")
with open("OUTPUT_FILES/Uz_file_single_d.bin", "wb") as out:
    array.array("f", [0.5 ** i for i in range(sample_count)] * station_count).tofile(out)
rows = [0, 1, 2, 3] if entry("NPROC") == 1 else [0, 1, 2, 3, 1, 3]
points = [(0.0, 0.0), (1.0, 0.0), (0.0, -1.0), (1.0, -1.0)]
padding = [(0.0, 0.0)] * 2 if entry("NPROC") == 1 else []
with open("OUTPUT_FILES/wavefield_grid_for_dumps.bin", "wb") as out:
    array.array("f", [v for i in rows for v in points[i]] + [0.0] * 2 * len(padding)).tofile(out)
for step in range(1, step_count + 1):
    if step % steps_between == 0 or step in (5, step_count):
        with open(f"OUTPUT_FILES/wavefield{step:07d}_01.bin", "wb") as out:
            motion = [v for i in rows for v in (step + i, -step)]
            array.array("f", motion + [0.0] * 2 * len(padding)).tofile(out)
"""


@pytest.mark.parametrize(
    ("processes", "rows"), [(1, [0, 1, 2, 3]), (2, [0, 1, 2, 3, 1, 3])], ids=["one", "split"]
)
def test_an_mpi_builds_dumps_are_kept_without_their_padding(
    cache_folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, processes: int,
    rows: list[int],
) -> None:  # fmt: skip
    # On one process, the solver's points alone (the real (0, 0) kept, the zeros past them not);
    # split, the dump gathered as written, the points the pieces share twice.
    folder = tmp_path / "bin"
    _mpi(folder, monkeypatch, tmp_path)
    _splitting_mesher(folder, tmp_path / "meshed.log")
    (folder / "xspecfem2D").write_text(_PADDED_DUMPS)
    framed = _run(frames=FRAMES)
    kept_path = cache_folder / "kept.npy"

    runs._keep(framed, programs.find_programs(), kept_path, None, processes)  # pyright: ignore[reportPrivateUsage]

    points_m, frames = runs._kept_frames(kept_path)  # pyright: ignore[reportPrivateUsage]
    points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, -1.0], [1.0, -1.0]])
    np.testing.assert_array_equal(points_m, points[rows])
    steps = np.array(framed.frame_steps)[:, None]
    np.testing.assert_array_equal(frames[:, :, 0], steps + np.array(rows))
    np.testing.assert_array_equal(frames[:, :, 1], np.repeat(-steps, len(rows), axis=1))


# _PADDED_DUMPS stopping at its start where split (no time step said), as SPECFEM2D's C-PML under
# attenuation can in a build without build.sh's fix.
_PADDED_DUMPS_ON_ONE = _PADDED_DUMPS.replace(
    "step_count, steps_between =",
    'if entry("NPROC") > 1:\n    raise SystemExit("Floating-point exception")\n'
    "step_count, steps_between =",
)


def test_a_split_run_modeled_on_one_process_keeps_its_dumps_without_their_padding(
    cache_folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Stopping at its start twice split, the run is modeled on one process: its dumps cut as one
    # process's are.
    folder = tmp_path / "bin"
    launched = _mpi(folder, monkeypatch, tmp_path)
    _splitting_mesher(folder, tmp_path / "meshed.log")
    (folder / "xspecfem2D").write_text(_PADDED_DUMPS_ON_ONE)
    framed = _run(frames=FRAMES)
    kept_path = cache_folder / "kept.npy"

    with pytest.warns(UserWarning, match="stopped at its start twice on 2 processes"):
        _split_kept(framed, kept_path, None)

    assert _launches(launched) == [2, 2, 1]
    points_m, frames = runs._kept_frames(kept_path)  # pyright: ignore[reportPrivateUsage]
    np.testing.assert_array_equal(points_m, [[0.0, 0.0], [1.0, 0.0], [0.0, -1.0], [1.0, -1.0]])
    assert frames.shape[1] == len(points_m)


def _kept_files(cache_folder: Path) -> set[str]:
    """The names of the files the cache keeps its runs in."""
    return {path.name for path in (cache_folder / "runs").rglob("*") if path.is_file()}


def test_a_runs_frames_are_kept_with_it_and_handed_over_in_its_order(
    cache_folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A run without frames and one with, then the second again: its frames kept with its
    # seismograms and read back with them, each run run once, the frames handed over after the
    # runs, each by its index in the call's runs.
    log = tmp_path / "ran.log"
    _dumping(tmp_path / "bin", monkeypatch, log)
    plain, framed = _run(), _run(frames=FRAMES)
    handed: list[tuple[int, np.ndarray, np.ndarray]] = []

    def on_frames(index: int, points_m: np.ndarray, frames: np.ndarray) -> None:
        handed.append((index, points_m, frames))

    first = runs.simulate([plain, framed], on_frames=on_frames)
    again = runs.simulate([framed], on_frames=on_frames)

    assert log.read_text().splitlines() == ["ran", "ran"]
    uz = (0.5 ** np.arange(framed.sample_count)).astype(np.float32)
    for seismograms in (first[1], again[0]):
        np.testing.assert_array_equal(seismograms, np.tile(-uz, (framed.station_count, 1)))
    steps = np.array(framed.frame_steps)[:, None]
    assert [index for index, _, _ in handed] == [1, 0]
    for _, points_m, frames in handed:
        assert points_m.dtype == np.float64 and frames.dtype == np.float32
        np.testing.assert_array_equal(points_m, [[0.0, 0.0], [1.0, 0.0], [0.0, -1.0], [1.0, -1.0]])
        assert frames.shape == (4, 4, 2)
        np.testing.assert_array_equal(frames[:, :, 0], steps + np.arange(4))
        np.testing.assert_array_equal(frames[:, :, 1], np.repeat(-steps, 4, axis=1))
    assert _kept_files(cache_folder) == {
        f"{plain.key}.npy",
        f"{framed.key}.npy",
        f"{framed.key}.frames.npz",
    }
    assert not any((cache_folder / "scratch").iterdir())


def test_a_run_whose_frames_are_gone_is_run_again(
    cache_folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = tmp_path / "ran.log"
    _dumping(tmp_path / "bin", monkeypatch, log)
    framed = _run(frames=FRAMES)
    runs.simulate([framed])  # kept, its frames handed to no one
    (kept_frames,) = (cache_folder / "runs").rglob(f"{framed.key}.frames.npz")
    kept_frames.unlink()
    handed: list[int] = []

    runs.simulate([framed], on_frames=lambda index, _points_m, _frames: handed.append(index))

    assert log.read_text().splitlines() == ["ran", "ran"] and handed == [0]
    assert kept_frames.exists()


def test_the_frames_kept_are_trimmed_least_recently_used_first_never_a_calls_own(
    cache_folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Three runs with frames kept one by one, the first read again before the third: past a
    # budget of two runs' frames and a half, the second goes, its seismograms with them. A budget
    # under a run's frames keeps a call's own run alone.
    _dumping(tmp_path / "bin", monkeypatch, tmp_path / "ran.log")
    first, second, third = (_run(frames=FRAMES, quality_factor=q) for q in (30.0, 31.0, 32.0))
    runs.simulate([first])
    (first_frames,) = (cache_folder / "runs").rglob(f"{first.key}.frames.npz")
    size = first_frames.stat().st_size
    monkeypatch.setattr(runs, "MAX_KEPT_FRAMES_BYTES", 2 * size + size // 2)
    runs.simulate([second])
    (second_frames,) = (cache_folder / "runs").rglob(f"{second.key}.frames.npz")
    os.utime(first_frames, (1.0, 1.0))
    os.utime(second_frames, (2.0, 2.0))  # the first kept before the second
    runs.simulate([first], on_frames=lambda _index, _points_m, _frames: None)  # read: used last
    runs.simulate([third])

    assert _kept_files(cache_folder) == {
        f"{run.key}{suffix}" for run in (first, third) for suffix in (".npy", ".frames.npz")
    }
    monkeypatch.setattr(runs, "MAX_KEPT_FRAMES_BYTES", size // 2)
    runs.simulate([second])
    assert _kept_files(cache_folder) == {f"{second.key}.npy", f"{second.key}.frames.npz"}


def test_a_call_reading_the_cache_keeps_its_runs_from_another_calls_trim(
    cache_folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # While a call hands its frames over, another ends past the budget: the first call's runs
    # stay until it has read them all, the last call to end trimming the cache.
    _dumping(tmp_path / "bin", monkeypatch, tmp_path / "ran.log")
    first, second, other = (_run(frames=FRAMES, quality_factor=q) for q in (30.0, 31.0, 32.0))
    runs.simulate([first, second])
    (first_frames,) = (cache_folder / "runs").rglob(f"{first.key}.frames.npz")
    monkeypatch.setattr(runs, "MAX_KEPT_FRAMES_BYTES", first_frames.stat().st_size // 2)
    handed: list[int] = []

    def meanwhile(index: int, _points_m: np.ndarray, _frames: np.ndarray) -> None:
        handed.append(index)
        if index == 0:
            runs.simulate([other])

    runs.simulate([first, second], on_frames=meanwhile)

    assert handed == [0, 1]
    assert _kept_files(cache_folder) == {
        f"{run.key}{suffix}" for run in (first, second) for suffix in (".npy", ".frames.npz")
    }


def test_a_run_that_grows_at_its_end_is_refused(
    cache_folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for grows, echo, quality_factor in ((0, 0, 30.0), (1, 0, 31.0), (0, 1, 32.0)):
        folder = _specfem2d(tmp_path / f"bin{grows}{echo}", monkeypatch)
        solver = _RECORDS.replace("GROWS", str(grows)).replace("ECHO", str(echo))
        (folder / "xspecfem2D").write_text(solver)
        run = _run(quality_factor=quality_factor)
        if grows:
            with pytest.raises(RuntimeError, match="grows at its end"):
                runs.simulate([run])
            assert not any((cache_folder / "runs").rglob(f"{run.key}.npy"))
        else:  # an echo after a quiet tenth swells, it does not grow
            (record,) = runs.simulate([run])
            # downward positive: its Uz negated
            np.testing.assert_allclose(record[0, :3], -np.exp(-np.arange(3) / 50), rtol=1e-6)


def test_a_run_records_the_vertical_displacement() -> None:
    # Its velocity and acceleration are the shots' (shots): its derivatives.
    assert _par_file_entries(_run())["seismotype"] == "1"
