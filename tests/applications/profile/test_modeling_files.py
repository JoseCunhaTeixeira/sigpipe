"""A modeled profile written (applications.profile.modeling.write_modeled_profile): its records and
positions as sigpipe reads a profile, its description and what it drew beside them, read back
(read_profile_files); and its records as sigpipe's own runner processes them."""

import json
import shutil
import threading
from pathlib import Path

import numpy as np
import pytest
import yaml
from described_profiles import (
    BASE,
    FAULT,
    QUIET,
    SAMPLING_FREQUENCY_HZ,
    changed,
    modeled,
    pulse_rows,
)
from layered_grounds import SOFT, STIFF, layered, layers_of
from obspy import UTCDateTime
from obspy import read as read_obspy
from specfem2d_settings import AXISYMMETRIC

from sigpipe.algorithms.forward.waveform.fullwave import runs
from sigpipe.algorithms.grounds.sections.velocity import ground_grid
from sigpipe.applications.profile.folder import find_run
from sigpipe.applications.profile.modeling import (
    DESCRIPTION_FILE,
    DRAWN_FILE,
    MESH_FOLDER,
    MODEL_FOLDER,
    DrawnProfile,
    ModeledProfile,
    described_ground,
    model_profile,
    profile_acquisitions,
    read_description,
    read_profile_files,
    run_shot_indices,
    write_modeled_profile,
)
from sigpipe.applications.profile.processing import ProfileProcessing
from sigpipe.applications.profile.runner import run_profile
from sigpipe.io.profile_folder import read_profile
from sigpipe.io.seismic_files import read_streams
from sigpipe.objects.acquisition.acquisition import known_acquisition
from sigpipe.objects.acquisition.profile import ProfileKind
from sigpipe.objects.acquisition.window import Windowing
from sigpipe.objects.dispersion.dispersion import DispersionImage
from sigpipe.objects.forward.mesh import MeshedRun
from sigpipe.objects.forward.wavelet import FileWavelet
from sigpipe.objects.grounds.drawing import Circle, Drawing, DrawingFile, DrawnGround, Layer
from sigpipe.objects.grounds.ground import GridFile, SectionFile
from sigpipe.objects.grounds.velocity_model import Elastic, VelocitySection
from sigpipe.objects.model import save_yaml

pytestmark = pytest.mark.usefixtures("specfem_runs")

# Twelve shots: names of two digits, which sort as the shots stand.
TWELVE = changed(QUIET, shots__every=1)
SMALL = changed(QUIET, shots__every=4)
PROCESSINGS = Path(__file__).parents[2] / "processings"


def written(profile: ModeledProfile, folder: Path) -> Path:
    write_modeled_profile(profile, folder)
    return folder


# The profile.


def test_a_modeled_profile_written_is_one_sigpipe_reads(tmp_path: Path) -> None:
    modeled_profile = modeled(TWELVE)
    records_folder = tmp_path / "records"
    written(modeled_profile, records_folder / "syn")
    profile = read_profile(records_folder / "syn")

    assert profile.kind is ProfileKind.ACTIVE
    assert [(r.x_m, r.z_m) for r in profile.receivers] == [
        (r.x_m, 0.0)
        for r in known_acquisition(modeled_profile.records["01.mseed"].acquisition).receivers
    ]
    names = [f"{i:02d}.mseed" for i in range(1, 13)]
    assert [record.name for record in profile.records] == names == list(modeled_profile.records)
    for record, shot in zip(profile.records, modeled_profile.drew.shots, strict=True):
        assert record.source is not None
        assert (record.source.x_m, record.source.z_m) == (shot.position_m, 0.0)
        assert record.trace_count == 12 and record.sampling_frequency_hz == SAMPLING_FREQUENCY_HZ
        # From 0 to its duration, its last sample at it, as a record read from a file says.
        assert record.duration_s == pytest.approx(0.5)
        assert record.trigger_time_s is None  # MiniSEED has no trigger header
    xs = [record.source.x_m for record in profile.records if record.source is not None]
    assert xs == sorted(xs)


def test_the_positions_are_written_as_a_list_and_a_map_of_x_and_z(tmp_path: Path) -> None:
    profile = modeled(SMALL)
    folder = written(profile, tmp_path / "a" / "b" / "c")  # folders made where missing
    receivers = yaml.safe_load((folder / "receiver_positions.yaml").read_text())
    assert receivers == [{"x_m": float(x), "z_m": 0.0} for x in range(12)]
    sources = yaml.safe_load((folder / "source_positions.yaml").read_text())
    assert sources == {
        shot.record: {"x_m": shot.position_m, "z_m": 0.0} for shot in profile.drew.shots
    }
    assert {path.name for path in folder.iterdir()} == {
        *profile.records,
        "receiver_positions.yaml",
        "source_positions.yaml",
        DESCRIPTION_FILE,
        DRAWN_FILE,
        MESH_FOLDER,
    }


@pytest.mark.parametrize(
    ("changes", "names", "folded"),
    [
        ({"ground": FAULT}, ["shot1", "shot2"], False),  # a run a shot: the ground changes
        ({}, ["all_shots"], True),  # one run: a ground the same all along
        ({"shots__depths_m": (1.0, 0.0)}, ["shot1", "shot2"], True),  # a run a depth
        (
            {"shots__positions_m": (-2.0, 4.0, 13.0), "shots__depths_m": (1.0, 0.0, 1.0)},
            ["shots_1_m_down", "shot2"],
            True,
        ),
    ],
    ids=["changing", "same_all_along", "two_depths", "shots_at_a_depth"],
)
def test_each_runs_mesh_is_written_as_itself_a_picture_and_gmshs_file_named_for_its_shots(
    changes: dict[str, object], names: list[str], folded: bool, tmp_path: Path
) -> None:
    description = changed(
        BASE, **{"shots__every": None, "shots__positions_m": (-2.0, 13.0), **changes}
    )
    profile = modeled(description)

    folder = written(profile, tmp_path / "run")

    assert {path.name for path in (folder / MESH_FOLDER).iterdir()} == {
        f"{name}{suffix}" for name in names for suffix in (".hdf5", ".png", ".msh")
    }
    assert len(profile.meshes) == len(names)
    for name, run in zip(names, profile.meshes, strict=True):
        assert run_shot_indices(name, description) == run.shot_indices  # its name read back
        assert run.folded is folded  # one run's shot at its depth folded too
        assert MeshedRun.load(folder / MESH_FOLDER / f"{name}.hdf5") == run
        assert (folder / MESH_FOLDER / f"{name}.png").read_bytes()[:4] == b"\x89PNG"
        assert (folder / MESH_FOLDER / f"{name}.msh").read_text().startswith("$MeshFormat\n4.1 ")
    assert read_profile(folder).records  # the meshes' folder is no record


def test_runs_sharing_a_depth_are_each_named_for_their_shots(tmp_path: Path) -> None:
    # Spun about each shot, free edges stand at the model's end farthest from it: the shots as far
    # from it (a shot and its mirror across the model's middle) share a run, so two runs model the
    # shots at one depth, each named for its own.
    rock = Elastic(
        shear_velocity_m_per_s=400.0,
        compressional_velocity_m_per_s=900.0,
        density_kg_per_m3=2_000.0,
    )
    Drawing(
        span_m=(0.0, 30.0),
        depth_m=20.0,
        cell_m=(0.5, 0.25),
        layers=(Layer(name="rock", material=rock),),
    ).save(tmp_path / "drawing.json")
    description = changed(
        SMALL,
        ground=DrawingFile(path=tmp_path / "drawing.json"),
        specfem2d=AXISYMMETRIC.replace(absorbing_boundary="none"),
        shots__every=None,
        shots__positions_m=(2.0, 9.0, 21.0, 28.0),
    )
    profile = model_profile(description, workers=1)

    folder = written(profile, tmp_path / "run")

    assert [list(run.shot_indices) for run in profile.meshes] == [[0, 3], [1, 2]]
    assert {path.name for path in (folder / MESH_FOLDER).iterdir()} == {
        f"{name}{suffix}"
        for name in ("shots1_4", "shots2_3")
        for suffix in (".hdf5", ".png", ".msh")
    }
    assert [run_shot_indices(name, description) for name in ("shots1_4", "shots2_3")] == [
        (0, 3),
        (1, 2),
    ]


@pytest.mark.parametrize("name", ["shot3", "shot01", "shots1", "shot1_2", "shots_2_m_down", "mesh"])
def test_a_name_no_run_of_the_profile_has_is_refused(name: str) -> None:
    # Two shots on the surface: shot1, shot2 or all_shots alone.
    description = changed(BASE, shots__every=None, shots__positions_m=(-2.0, 13.0))

    with pytest.raises(ValueError, match="No run of the profile is named"):
        run_shot_indices(name, description)


def test_the_positions_stand_on_the_grounds_surface(tmp_path: Path) -> None:
    # A grid of two layers under a surface falling a twentieth along the profile from 1 m down.
    positions_m = np.arange(-20.0, 41.0)
    grid = ground_grid(SOFT, positions_m, 0.25, 20.0)
    surface_m = -1.0 - 0.05 * positions_m
    shear_velocities_m_per_s = np.where(
        grid.elevations_m[None, :] > surface_m[:, None], np.nan, grid.shear_velocities_m_per_s
    )
    grid.replace(
        shear_velocities_m_per_s=shear_velocities_m_per_s, ground_elevations_m=surface_m
    ).save(tmp_path / "grid.hdf5")
    profile = modeled(changed(SMALL, ground=GridFile(path=tmp_path / "grid.hdf5")))

    folder = written(profile, tmp_path / "run")

    receivers = yaml.safe_load((folder / "receiver_positions.yaml").read_text())
    assert receivers == [
        {"x_m": float(x), "z_m": pytest.approx(-1.0 - 0.05 * x)} for x in range(12)
    ]
    sources = yaml.safe_load((folder / "source_positions.yaml").read_text())
    assert sources == {
        shot.record: {"x_m": shot.position_m, "z_m": pytest.approx(-1.0 - 0.05 * shot.position_m)}
        for shot in profile.drew.shots
    }


def test_the_positions_stand_at_their_depths_below_the_grounds_surface(
    tmp_path: Path, specfem_runs: list[runs.Run]
) -> None:
    # The sloping ground of the test before, its receivers deeper by 0.25 m each, its shots at -2
    # and 13 m, 1 m down and on the surface: each place's z its elevation, the surface's less its
    # depth, as the runs place them.
    positions_m = np.arange(-20.0, 41.0)
    grid = ground_grid(SOFT, positions_m, 0.25, 20.0)
    surface_m = -1.0 - 0.05 * positions_m
    shear_velocities_m_per_s = np.where(
        grid.elevations_m[None, :] > surface_m[:, None], np.nan, grid.shear_velocities_m_per_s
    )
    grid.replace(
        shear_velocities_m_per_s=shear_velocities_m_per_s, ground_elevations_m=surface_m
    ).save(tmp_path / "grid.hdf5")
    depths_m = tuple(0.25 * i for i in range(12))
    description = changed(
        SMALL,
        ground=GridFile(path=tmp_path / "grid.hdf5"),
        receivers__depths_m=depths_m,
        shots__every=None,
        shots__positions_m=(-2.0, 13.0),
        shots__depths_m=(1.0, 0.0),
    )
    profile = modeled(description)

    folder = written(profile, tmp_path / "run")

    receivers = yaml.safe_load((folder / "receiver_positions.yaml").read_text())
    assert receivers == [
        {"x_m": float(x), "z_m": pytest.approx(-1.0 - 0.05 * x - depth_m)}
        for x, depth_m in zip(range(12), depths_m, strict=True)
    ]
    sources = yaml.safe_load((folder / "source_positions.yaml").read_text())
    assert sources == {
        "1.mseed": {"x_m": -2.0, "z_m": pytest.approx(-1.0 + 0.1 - 1.0)},
        "2.mseed": {"x_m": 13.0, "z_m": pytest.approx(-1.0 - 0.65)},
    }
    acquisitions = profile_acquisitions(description, described_ground(description))
    assert [stream.acquisition for stream in profile.records.values()] == acquisitions
    assert read_profile_files(folder)[0].shots.depths_m == (1.0, 0.0)
    first = specfem_runs[0]  # the shot 1 m down at -2 m: its source 1 m under the mesh's surface
    assert float(dict(
        row.split(" = ") for row in first.files["DATA/SOURCE"].decode().splitlines()
    )["zs"]) == pytest.approx(-1.0 + 0.1 - 1.0, abs=1e-6)  # fmt: skip


def test_the_records_read_back_as_modeled(tmp_path: Path) -> None:
    profile = modeled(SMALL)
    folder = written(profile, tmp_path / "run")
    for name, stream in profile.records.items():
        traces = read_obspy(str(folder / name))
        assert len(traces) == 12
        assert all(trace.stats.starttime == UTCDateTime(0) for trace in traces)
        assert all(trace.stats.sampling_rate == SAMPLING_FREQUENCY_HZ for trace in traces)
        np.testing.assert_array_equal(np.array([trace.data for trace in traces]), stream.amplitudes)
        assert traces[0].data.dtype == np.float32
        [loaded] = read_streams([folder / name], [stream.acquisition])
        np.testing.assert_array_equal(loaded.amplitudes, stream.amplitudes)
        np.testing.assert_array_equal(loaded.times_s, stream.times_s)


def test_a_profile_is_not_written_over_another(tmp_path: Path) -> None:
    folder = written(modeled(SMALL), tmp_path / "run")
    before = {path: path.read_bytes() for path in folder.rglob("*") if path.is_file()}
    with pytest.raises(FileExistsError, match="not empty"):
        write_modeled_profile(modeled(TWELVE), folder)
    assert {path: path.read_bytes() for path in folder.rglob("*") if path.is_file()} == before
    empty = tmp_path / "empty"
    empty.mkdir()
    write_modeled_profile(modeled(SMALL), empty)  # an empty folder is written into
    assert (empty / DESCRIPTION_FILE).exists()


# The description and what the profile drew.


def test_the_description_and_what_the_profile_drew_read_back(tmp_path: Path) -> None:
    noisy = changed(
        SMALL,
        noise__bad_traces=(("ringing", 3), ("clipped", 5)),
        noise__min_trigger_error_s=0.002,
        noise__max_trigger_error_s=0.02,
    )
    profile = modeled(noisy)
    folder = written(profile, tmp_path / "run")

    description, drew = read_profile_files(folder)

    assert description == read_description(folder / DESCRIPTION_FILE) == profile.description
    assert drew == profile.drew == DrawnProfile.load(folder / DRAWN_FILE)
    assert [shot.record for shot in drew.shots] == list(profile.records)
    assert any(shot.time_s > 0.0 for shot in drew.shots)
    assert [defect.kind for defect in drew.bad_traces] == ["ringing", "clipped"]
    facts = json.loads((folder / DRAWN_FILE).read_text())
    assert set(facts) == {"shots", "bad_traces"}
    assert set(facts["shots"][0]) == {"record", "position_m", "time_s", "left_out_receiver_indices"}


def test_the_description_written_models_the_same_profile_again(tmp_path: Path) -> None:
    profile = modeled(changed(SMALL, noise__burst_count=2, noise__bad_traces=(("dead", 4),)))
    folder = written(profile, tmp_path / "run")

    again = model_profile(read_profile_files(folder)[0], workers=1)

    assert again.drew == profile.drew
    for name, stream in profile.records.items():
        np.testing.assert_array_equal(again.records[name].amplitudes, stream.amplitudes)


def _grounds_file(folder: Path, kind: str) -> tuple[Path, GridFile | SectionFile]:
    """A ground's file in `folder` (a grid's or a section's, by `kind`) and the description's
    ground naming it, as a description beside it would: by its relative name."""
    if kind == "grid":
        ground_grid(SOFT, np.arange(-20.0, 41.0), 0.5, 20.0).save(folder / "grid.hdf5")
        return folder / "grid.hdf5", GridFile(path=Path("grid.hdf5"))
    section = VelocitySection(
        models=(
            layered(*layers_of(SOFT), position_m=-20.0),
            layered(*layers_of(STIFF), position_m=40.0),
        )
    )
    section.save(folder / "section.json")
    return folder / "section.json", SectionFile(path=Path("section.json"))


@pytest.mark.parametrize(("kind", "copied"), [("grid", "ground.hdf5"), ("section", "ground.json")])
def test_a_written_profile_holds_its_grounds_file_and_is_read_where_it_is_moved(
    tmp_path: Path, kind: str, copied: str
) -> None:
    # The folder holds all that models the profile again: the ground's file is copied into its
    # MODEL_FOLDER, which a profile's reading leaves (its records the folder's files), and the
    # description names it by its relative name, no path of the machine it was written on.
    here = tmp_path / "here"
    here.mkdir()
    file, ground = _grounds_file(here, kind)
    save_yaml(changed(SMALL, ground=ground), here / "profile.yaml")
    profile = model_profile(
        read_description(here / "profile.yaml"), workers=1
    )  # its ground read beside it

    folder = written(profile, tmp_path / "elsewhere" / "run")

    assert {record.name for record in read_profile(folder).records} == set(profile.records)
    assert (folder / MODEL_FOLDER / copied).read_bytes() == file.read_bytes()
    named = yaml.safe_load((folder / DESCRIPTION_FILE).read_text())["ground"]
    assert named == {"kind": kind, "path": f"{MODEL_FOLDER}/{copied}"}
    assert str(tmp_path) not in (folder / DESCRIPTION_FILE).read_text()
    before = described_ground(profile.description)
    moved = tmp_path / "moved" / "far" / "run"
    moved.parent.mkdir(parents=True)
    shutil.move(folder, moved)
    shutil.rmtree(here)  # the profile is modeled again from what the folder holds
    read, _ = read_profile_files(moved)
    assert read.ground.path == moved / MODEL_FOLDER / copied  # pyright: ignore[reportAttributeAccessIssue]
    assert described_ground(read) == before
    assert read.replace(ground=ground) == profile.description.replace(ground=ground)
    again = model_profile(read, workers=1)
    assert again.drew == profile.drew
    for name, stream in profile.records.items():
        np.testing.assert_array_equal(again.records[name].amplitudes, stream.amplitudes)


def test_a_written_profile_holds_its_wavelets_file_and_is_read_where_it_is_moved(
    tmp_path: Path,
) -> None:
    # The wavelet's file is copied into MODEL_FOLDER as wavelet<its suffix>, the description
    # naming it so.
    here = tmp_path / "here"
    here.mkdir()
    (here / "pulse.csv").write_text(pulse_rows(), encoding="utf-8")
    save_yaml(
        changed(SMALL, source__wavelet=FileWavelet(path=Path("pulse.csv"))), here / "profile.yaml"
    )
    profile = model_profile(read_description(here / "profile.yaml"), workers=1)

    folder = written(profile, tmp_path / "elsewhere" / "run")

    assert {record.name for record in read_profile(folder).records} == set(profile.records)
    assert (folder / MODEL_FOLDER / "wavelet.csv").read_bytes() == (here / "pulse.csv").read_bytes()
    named = yaml.safe_load((folder / DESCRIPTION_FILE).read_text())["source"]["wavelet"]
    assert named == {"kind": "file", "path": f"{MODEL_FOLDER}/wavelet.csv"}
    assert str(tmp_path) not in (folder / DESCRIPTION_FILE).read_text()
    moved = tmp_path / "moved" / "far" / "run"
    moved.parent.mkdir(parents=True)
    shutil.move(folder, moved)
    shutil.rmtree(here)  # the profile is modeled again from what the folder holds
    read, _ = read_profile_files(moved)
    assert read.source.wavelet == FileWavelet(path=moved / MODEL_FOLDER / "wavelet.csv")
    again = model_profile(read, workers=1)
    assert again.drew == profile.drew
    for name, stream in profile.records.items():
        np.testing.assert_array_equal(again.records[name].amplitudes, stream.amplitudes)


def _drawing_file(folder: Path) -> DrawingFile:
    """A drawing in `folder` (drawing.json: a lens over its background, under.hdf5, a grid of
    SOFT) and the description's ground naming it, as a description beside it would: by its
    relative name."""
    ground_grid(SOFT, np.arange(-20.0, 41.0), 0.5, 20.0).save(folder / "under.hdf5")
    lens = Elastic(
        shear_velocity_m_per_s=400.0,
        compressional_velocity_m_per_s=900.0,
        density_kg_per_m3=2_000.0,
    )
    Drawing(
        span_m=(-20.0, 40.0),
        depth_m=20.0,
        cell_m=(0.5, 0.25),
        background=GridFile(path=Path("under.hdf5")),
        shapes=(Circle(name="lens", center_m=(8.0, 4.0), radius_m=1.5, material=lens),),
    ).save(folder / "drawing.json")
    return DrawingFile(path=Path("drawing.json"))


def test_a_profile_on_a_drawing_holds_its_drawing_and_its_background(tmp_path: Path) -> None:
    # The drawing is copied into MODEL_FOLDER as drawing.json, its background beside it as
    # background.hdf5, the drawing naming it so: the folder models the profile again where it is
    # moved to.
    here = tmp_path / "here"
    here.mkdir()
    save_yaml(changed(SMALL, ground=_drawing_file(here)), here / "profile.yaml")
    profile = model_profile(read_description(here / "profile.yaml"), workers=1)

    folder = written(profile, tmp_path / "elsewhere" / "run")

    assert {record.name for record in read_profile(folder).records} == set(profile.records)
    model = folder / MODEL_FOLDER
    assert (model / "background.hdf5").read_bytes() == (here / "under.hdf5").read_bytes()
    named = yaml.safe_load((folder / DESCRIPTION_FILE).read_text())["ground"]
    assert named == {"kind": "drawing", "path": f"{MODEL_FOLDER}/drawing.json"}
    drawing = json.loads((model / "drawing.json").read_text())
    assert drawing["background"] == {"kind": "grid", "path": "background.hdf5"}
    assert str(tmp_path) not in (folder / DESCRIPTION_FILE).read_text() + json.dumps(drawing)
    before = described_ground(profile.description)
    moved = tmp_path / "moved" / "far" / "run"
    moved.parent.mkdir(parents=True)
    shutil.move(folder, moved)
    shutil.rmtree(here)  # the profile is modeled again from what the folder holds
    read, _ = read_profile_files(moved)
    assert isinstance(read.ground, DrawingFile)
    assert read.ground.path == moved / MODEL_FOLDER / "drawing.json"
    again = described_ground(read)
    assert isinstance(again, DrawnGround) and isinstance(before, DrawnGround)
    assert again.grid == before.grid and again.columns == before.columns
    assert again.drawing.shapes == before.drawing.shapes
    remodeled = model_profile(read, workers=1)
    assert remodeled.drew == profile.drew
    for name, stream in profile.records.items():
        np.testing.assert_array_equal(remodeled.records[name].amplitudes, stream.amplitudes)


def test_a_profile_on_a_drawing_without_a_background_copies_only_the_drawing(
    tmp_path: Path,
) -> None:
    rock = Elastic(
        shear_velocity_m_per_s=400.0,
        compressional_velocity_m_per_s=900.0,
        density_kg_per_m3=2_000.0,
    )
    Drawing(
        span_m=(-20.0, 40.0),
        depth_m=20.0,
        cell_m=(0.5, 0.25),
        layers=(Layer(name="rock", material=rock),),
    ).save(tmp_path / "drawing.json")
    profile = model_profile(
        changed(SMALL, ground=DrawingFile(path=tmp_path / "drawing.json")), workers=1
    )

    folder = written(profile, tmp_path / "run")

    assert [path.name for path in (folder / MODEL_FOLDER).iterdir()] == ["drawing.json"]


def test_a_profile_on_a_column_copies_no_ground_file(tmp_path: Path) -> None:
    folder = written(modeled(SMALL), tmp_path / "run")
    assert not (folder / MODEL_FOLDER).exists()
    assert yaml.safe_load((folder / DESCRIPTION_FILE).read_text())["ground"]["kind"] == "column"


@pytest.mark.parametrize(
    ("kind", "copied"),
    [("grid", "ground.hdf5"), ("section", "ground.json"), ("drawing", "background.hdf5")],
)
def test_a_profile_is_written_with_its_files_as_model_profile_read_them(
    tmp_path: Path, kind: str, copied: str
) -> None:
    # The files its description names changed or removed once the profile is modeled (a drawing
    # saved again while its profile is modeled, say): the profile written holds them as
    # model_profile read them, and models the same profile again.
    here = tmp_path / "here"
    here.mkdir()
    if kind == "drawing":
        ground, file = _drawing_file(here), here / "under.hdf5"  # the file: its background
    else:
        file, ground = _grounds_file(here, kind)
    (here / "pulse.csv").write_text(pulse_rows(), encoding="utf-8")
    wavelet = FileWavelet(path=Path("pulse.csv"))
    save_yaml(changed(SMALL, ground=ground, source__wavelet=wavelet), here / "profile.yaml")
    profile = model_profile(read_description(here / "profile.yaml"), workers=1)
    read = {path.name: path.read_bytes() for path in here.iterdir()}
    assert {path.name: data for path, data in profile.files.items()} == {
        name: data for name, data in read.items() if name != "profile.yaml"
    }
    (here / "pulse.csv").write_text("0 1\n", encoding="utf-8")  # another wavelet's
    if kind == "drawing":
        (here / "drawing.json").write_text("{}", encoding="utf-8")  # another drawing's
    file.unlink()

    folder = written(profile, tmp_path / "run")

    model = folder / MODEL_FOLDER
    assert (model / "wavelet.csv").read_bytes() == read["pulse.csv"]
    assert (model / copied).read_bytes() == read[file.name]
    if kind == "drawing":
        drawing = Drawing.model_validate_json(read["drawing.json"])
        loaded = Drawing.load(model / "drawing.json")
        assert loaded.replace(background=drawing.background) == drawing  # its background renamed
    again = model_profile(read_profile_files(folder)[0], workers=1)
    assert again.drew == profile.drew
    for name, stream in profile.records.items():
        np.testing.assert_array_equal(again.records[name].amplitudes, stream.amplitudes)


# A modeled profile is one sigpipe's runner processes.


def test_a_modeled_profile_is_one_run_profile_processes(tmp_path: Path) -> None:
    # Two shots, one past each end of eight receivers, modeled on the stub (a wave of 200 m/s),
    # written, read as a profile and run in active mode: one window, imaged.
    modeled_profile = model_profile(
        changed(QUIET, receivers__count=8, receivers__spacing_m=1.0), workers=1
    )
    assert len(modeled_profile.records) == 2
    records_folder = tmp_path / "records"
    write_modeled_profile(modeled_profile, records_folder / "modeled")
    processing = ProfileProcessing.load(PROCESSINGS / "active.yaml").replace(
        windowing=Windowing(receiver_count=8, receiver_step=8)
    )
    profile = read_profile(records_folder / "modeled")
    stop = threading.Event()

    manifest = run_profile(
        processing,
        profile,
        records_folder / "modeled",
        tmp_path / "processing" / "modeled",
        workers=1,
        stop=stop,
    )

    assert profile.kind is ProfileKind.ACTIVE and not stop.is_set()
    assert [record.status for record in manifest.records] == ["succeeded"] * 2
    (window,) = manifest.windows
    assert window.status == "succeeded"
    folder = find_run(manifest.run_id, tmp_path / "processing")
    image = DispersionImage.load(folder / window.folder / "DispersionImage_0000.hdf5")
    energies = image.energies
    frequencies_hz = image.frequencies_hz
    velocities_m_per_s = image.velocities_m_per_s
    # The stub's wave does not disperse: its ridge stands at 200 m/s where it holds the energy.
    loud = (frequencies_hz >= 20.0) & (frequencies_hz <= 40.0)
    ridge_m_per_s = velocities_m_per_s[energies[loud].argmax(axis=1)]
    assert np.median(np.abs(ridge_m_per_s / 200.0 - 1.0)) < 0.1
    assert profile.sampling_frequency_hz == SAMPLING_FREQUENCY_HZ
