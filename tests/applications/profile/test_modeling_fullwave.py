"""A profile whose shots SPECFEM2D models: the same runs for its clean profile and its other noise
draws, what of the description reaches the runs, a profile written and read back, each run's waves
with the profile's modeling and a shot's run alone; the stub standing for SPECFEM2D's seismograms
and dumps (conftest's specfem_runs) and, by SPECFEM2D itself (slow), the same profile from its cache
and run again, a small elastic profile imaging its column's mode 0, and its waves leaving their
shot."""

import re
import shutil
import threading
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
from conftest import STUB_RING_VELOCITY_M_PER_S, STUB_RING_WIDTH_M, stub_seismograms
from described_profiles import BASE, FAULT, QUIET, SOFT, changed, clean_twin, modeled
from layered_grounds import layered
from ridges import MODE_0_TOLERANCE, ridge_error
from specfem2d_settings import AXISYMMETRIC

from sigpipe.algorithms.dispersion.imaging.phase_shift import dispersion_phase_shift
from sigpipe.algorithms.forward.dispersion.seismic import mode_velocities
from sigpipe.algorithms.forward.waveform.fullwave import checks, runs, shots
from sigpipe.algorithms.forward.waveform.fullwave.wavefields import shot_waves
from sigpipe.algorithms.grounds.drawing.interfaces import axes
from sigpipe.algorithms.grounds.sections.velocity import ground_grid
from sigpipe.applications.profile.modeling import (
    ChangingGround,
    ColumnGround,
    ModeledProfile,
    ProfileDescription,
    ProfileNoise,
    Receivers,
    Recording,
    Shots,
    ShotSource,
    check_profile,
    model_profile,
    read_profile_files,
    shot_run_waves,
    shot_times_s,
    write_modeled_profile,
)
from sigpipe.objects.acquisition.acquisition import known_acquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.forward.mesh import MeshedRun
from sigpipe.objects.forward.modeling import ModelingTime, Specfem2D
from sigpipe.objects.forward.wavefield import Wavefield
from sigpipe.objects.forward.wavelet import BandWavelet, Ricker
from sigpipe.objects.grounds.drawing import Drawing, DrawingFile, Layer
from sigpipe.objects.grounds.ground import GridFile
from sigpipe.objects.grounds.velocity_model import Elastic
from sigpipe.running.tasks import ProgressCallback, Stopped, threaded

stubbed = pytest.mark.usefixtures("specfem_runs")

FILE = changed(
    BASE,
    ground=ColumnGround(
        column=layered(
            thicknesses_m=(5.0, 1_000.0),
            shear_velocities_m_per_s=(150.0, 450.0),
            compressional_velocities_m_per_s=(300.0, 900.0),
            densities_kg_per_m3=(1_800.0, 2_000.0),
        )
    ),
    shots__every=6,
    noise__snr_db=10.0,
    noise__burst_count=1,
    noise__spike_count=1,
    seed=3,
)


def test_a_profile_its_clean_profile_and_its_other_noise_read_the_same_runs(
    specfem_runs: list[runs.Run],
) -> None:
    asked: list[list[str]] = []
    late = changed(FILE, noise__min_trigger_error_s=0.005, noise__max_trigger_error_s=0.02)
    for description in (late, clean_twin(late), changed(late, noise__draw=1)):
        model_profile(description, workers=1)
        asked.append([run.key for run in specfem_runs])
        specfem_runs.clear()
    assert asked[0] == asked[1] == asked[2] and len(asked[0]) == 1  # one ground: one run


@stubbed
def test_a_profile_on_uneven_receivers_hears_each_at_its_distance() -> None:
    # The stub's wave peaks 60 ms after the shot and travels at 200 m/s: each trace's peak is at
    # its receiver's distance from the shot (axisymmetric: a section's record, turned into a
    # point source's, peaks later).
    placed_m = (0.0, 1.0, 2.5, 4.0, 6.0, 7.0, 9.5, 12.0)
    profile = modeled(
        clean_twin(
            changed(
                FILE,
                receivers=Receivers(positions_m=placed_m),
                shots=Shots(positions_m=(-3.0, 15.0)),
                specfem2d=AXISYMMETRIC,
            )
        )
    )
    for shot in profile.drew.shots:
        stream = profile.records[shot.record]
        assert [
            receiver.x_m for receiver in known_acquisition(stream.acquisition).receivers
        ] == list(placed_m)
        peaks_s = stream.times_s[np.argmax(np.abs(stream.amplitudes), axis=1)]
        np.testing.assert_allclose(
            peaks_s, 0.06 + np.abs(np.array(placed_m) - shot.position_m) / 200.0, atol=1.5e-3
        )


@stubbed
def test_a_profile_is_written_and_its_description_read_back(tmp_path: Path) -> None:
    profile = modeled(changed(FILE, specfem2d=AXISYMMETRIC))
    write_modeled_profile(profile, tmp_path / "out")
    description, drew = read_profile_files(tmp_path / "out")
    assert description.model_dump_json() == profile.description.model_dump_json()
    assert drew == profile.drew
    assert sorted(path.name for path in (tmp_path / "out").glob("*.mseed")) == [
        "1.mseed",
        "2.mseed",
        "3.mseed",
    ]


def test_a_profile_without_a_quality_factor_is_elastic(specfem_runs: list[runs.Run]) -> None:
    # SPECFEM2D's Q of none (9999) for its runs: the profile's quality factor is the attenuation's.
    model_profile(changed(FILE, quality_factor=None), workers=1)
    assert specfem_runs and all(
        "ATTENUATION_VISCOELASTIC = .false." in run.files["DATA/Par_file"].decode()
        for run in specfem_runs
    )
    specfem_runs.clear()
    model_profile(FILE, workers=1)
    assert all(
        "ATTENUATION_VISCOELASTIC = .true." in run.files["DATA/Par_file"].decode()
        for run in specfem_runs
    )


def test_a_profiles_quantity_needs_no_runs_of_its_own(specfem_runs: list[runs.Run]) -> None:
    # Its velocity and acceleration are its displacement's derivatives: the same runs hold them.
    keys = []
    for quantity in ("displacement", "velocity", "acceleration"):
        specfem_runs.clear()
        model_profile(changed(FILE, record__quantity=quantity), workers=1)
        keys.append({run.key for run in specfem_runs})
    assert keys[0] == keys[1] == keys[2]


def test_the_descriptions_source_ground_and_settings_reach_the_runs(
    specfem_runs: list[runs.Run],
) -> None:
    def keys_of(description: ProfileDescription) -> set[str]:
        specfem_runs.clear()
        model_profile(description, workers=1)
        return {run.key for run in specfem_runs}

    base = keys_of(FILE)
    different = {
        "wavelet": changed(
            FILE, source__wavelet=BandWavelet(min_frequency_hz=8.0, max_frequency_hz=40.0)
        ),
        "kind of wavelet": changed(FILE, source__wavelet=Ricker(peak_frequency_hz=25.0)),
        "quality factor": changed(FILE, quality_factor=12.0),
        "elastic": changed(FILE, quality_factor=None),
        "settings": changed(FILE, specfem2d__points_per_wavelength=6.0),
        "ground": changed(FILE, ground=ColumnGround(column=SOFT)),
        "record": changed(FILE, record__duration_s=0.4),
        "receivers": changed(FILE, receivers__spacing_m=1.5),
    }
    for name, description in different.items():
        assert keys_of(description) != base, name
    same = {
        "noise": changed(FILE, noise__snr_db=30.0, noise__burst_count=0),
        "quantity": changed(FILE, record__quantity="velocity"),
    }
    for name, description in same.items():
        assert keys_of(description) == base, name
    # The seed draws the end shots' places: with the shots placed it changes no run.
    placed = changed(FILE, shots=Shots(positions_m=(-4.0, 6.0, 15.0)))
    assert keys_of(changed(placed, seed=9)) == keys_of(placed)
    assert keys_of(changed(FILE, seed=9)) != base


def test_a_ground_that_changes_is_run_in_plane_strain_and_refused_on_the_axis(
    specfem_runs: list[runs.Run],
) -> None:
    model_profile(changed(QUIET, ground=FAULT), workers=1)
    assert specfem_runs and all(
        "AXISYM = .false." in run.files["DATA/Par_file"].decode() for run in specfem_runs
    )
    with pytest.raises(ValueError, match="the same all along"):
        model_profile(changed(QUIET, ground=FAULT, specfem2d=AXISYMMETRIC), workers=1)


# Five shots (the two ends and one every three receivers inside) on a ground that changes: one run
# each.
FIVE = changed(QUIET, ground=FAULT, shots__every=3)
# How near a modeling's whole time lies to its parts' sum (s): exact but for float's last digits.
DURATION_MARGIN_S = 1e-9


@stubbed
def test_the_same_records_on_one_worker_and_four() -> None:
    one, four = model_profile(FIVE, workers=1), model_profile(FIVE, workers=4)

    assert list(one.records) == list(four.records) and len(one.records) == 5
    for name, stream in one.records.items():
        np.testing.assert_array_equal(stream.amplitudes, four.records[name].amplitudes)
    assert one.drew == four.drew


@stubbed
def test_progress_counts_every_run() -> None:
    seen: list[tuple[int, int]] = []

    model_profile(FIVE, workers=2, on_progress=lambda done, total: seen.append((done, total)))

    assert seen == [(done, 5) for done in range(6)]


@stubbed
def test_a_stop_set_before_stops_the_profile() -> None:
    stop = threading.Event()
    stop.set()

    with pytest.raises(Stopped):
        model_profile(FIVE, workers=2, stop=stop)


@pytest.mark.parametrize(
    ("changes", "said"),
    [
        pytest.param({"receivers": None}, "Place the receivers first", id="no receivers"),
        pytest.param({"shots": Shots(positions_m=())}, "Place a shot first", id="no shot"),
    ],
)
def test_a_profile_without_receivers_or_shots_is_not_modeled(
    changes: dict[str, Any], said: str
) -> None:
    with pytest.raises(ValueError, match=said):
        model_profile(changed(FIVE, **changes), workers=1)


def test_a_profile_is_checked_and_timed_on_the_runs_of_model_profile(
    specfem_runs: list[runs.Run], monkeypatch: pytest.MonkeyPatch
) -> None:
    timed: list[runs.Run] = []

    def time_runs(
        given: list[runs.Run],
        workers: int = 1,
        on_progress: ProgressCallback | None = None,
        stop: threading.Event | None = None,  # noqa: ARG001
    ) -> ModelingTime:
        timed.extend(given)
        if on_progress is not None:
            on_progress(0, 1)
            on_progress(1, 1)
        return runs.modeling_time(workers, len(given), 0, [], mpi=False)

    monkeypatch.setattr(checks, "time_runs", time_runs)
    meshing: list[tuple[int, int]] = []
    timing: list[tuple[int, int]] = []

    checked = check_profile(
        FIVE,
        2,
        on_progress=lambda done, total: meshing.append((done, total)),
        on_timing=lambda done, total: timing.append((done, total)),
        frame_count=4,
    )
    model_profile(FIVE, 2, frame_count=4, on_waves=lambda _run, _waves: None)

    assert [run.key for run in timed] == [run.key for run in specfem_runs]
    assert [check.name for check in checked.checks] == [
        "Mesh resolution", "Element shapes", "Time step", "Edges", "Time to model",
    ]  # fmt: skip
    modeling_time = checked.modeling_time
    assert modeling_time is not None and (modeling_time.cores, modeling_time.run_count) == (2, 5)
    assert modeling_time.preparing_s > 0.0
    assert abs(modeling_time.duration_s - modeling_time.preparing_s) < DURATION_MARGIN_S
    # Its meshing told over its five runs, then its timing over its trials.
    assert meshing == [(done, 5) for done in range(6)] and timing == [(0, 1), (1, 1)]


def test_a_profile_checked_untimed_is_meshed_and_checked_its_modeling_never_tried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def time_runs(*_: object) -> ModelingTime:
        raise AssertionError("tried")

    monkeypatch.setattr(checks, "time_runs", time_runs)

    checked = check_profile(FIVE, 1, timed=False)

    assert checked.modeling_time is None
    assert [check.name for check in checked.checks] == [
        "Mesh resolution",
        "Element shapes",
        "Time step",
        "Edges",
    ]


def test_a_drawing_with_cells_of_no_ground_is_checked_by_its_grid_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A background whose ground lies 2 m under the drawing's top leaves the cells above it empty:
    # its Ground check fails, and nothing is meshed.
    def meshed_runs(*_: object) -> None:
        raise AssertionError("meshed")

    monkeypatch.setattr(checks, "meshed_runs", meshed_runs)
    drawing = Drawing(span_m=(-20.0, 40.0), depth_m=20.0, cell_m=(0.5, 0.25),
                      background=GridFile(path=Path("under.hdf5")))  # fmt: skip
    sunken = SOFT.replace(position=Coordinate(x_m=0.0, y_m=0.0, z_m=-2.0))
    ground_grid(sunken, axes(drawing)[0], 0.25, 20.0).save(tmp_path / "under.hdf5")
    drawing.save(tmp_path / "drawing.json")

    checked = check_profile(changed(FIVE, ground=DrawingFile(path=tmp_path / "drawing.json")), 1)

    assert checked.modeling_time is None
    assert [(check.name, check.verdict) for check in checked.checks] == [("Ground", "fails")]
    assert re.fullmatch(
        r"\d+ grid cells have no ground \(x -20 to 40 m, depth 0 to 1\.75 m\)\. Cover them with a "
        r"shape\. The meshes are checked once this is fixed\.",
        checked.checks[0].found,
    ), checked.checks[0].found
    # Covered: the drawing's Ground holds, first among its checks.
    rock = Elastic(shear_velocity_m_per_s=300.0, compressional_velocity_m_per_s=600.0,
                   density_kg_per_m3=1_900.0)  # fmt: skip
    drawing.replace(background=None, layers=(Layer(name="rock", material=rock),)).save(
        tmp_path / "drawing.json"
    )
    monkeypatch.undo()
    one_shot = changed(
        FIVE, ground=DrawingFile(path=tmp_path / "drawing.json"), shots__every=None,
        shots__positions_m=(2.0,),
    )  # fmt: skip
    whole = check_profile(one_shot, 1, timed=False)
    assert [check.name for check in whole.checks] == [
        "Ground", "Mesh resolution", "Element shapes", "Time step", "Edges",
    ]  # fmt: skip
    assert whole.checks[0].verdict == "holds"


@pytest.mark.parametrize(
    ("changes", "said"),
    [
        pytest.param({"receivers": None}, "Place the receivers first", id="no receivers"),
        pytest.param({"shots": Shots(positions_m=())}, "Place a shot first", id="no shot"),
    ],
)
def test_a_profile_without_receivers_or_shots_is_refused_its_check_as_its_modeling(
    changes: dict[str, Any], said: str
) -> None:
    with pytest.raises(ValueError, match=said):
        check_profile(changed(FIVE, **changes), 1)


def test_a_stop_set_midway_stops_the_profile_before_its_last_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The stub's second run, where it begins before the stop is heard, ends once the first one's
    # progress has set it (a run is quicker than the thread that hears it): none begins after it.
    stop = threading.Event()
    seen: list[int] = []
    began: list[runs.Run] = []

    def progress(done: int, total: int) -> None:  # noqa: ARG001
        seen.append(done)
        if done == 1:
            stop.set()

    def held(run: runs.Run) -> np.ndarray:
        began.append(run)
        if len(began) > 1:
            stop.wait(10.0)
        return stub_seismograms(run)

    def simulate(
        given: list[runs.Run],
        workers: int = 1,
        on_progress: ProgressCallback | None = None,
        stop: threading.Event | None = None,
        on_frames: object = None,  # noqa: ARG001
    ) -> list[np.ndarray]:
        return threaded(held, given, workers, on_progress, stop)

    monkeypatch.setattr(shots, "simulate", simulate)
    with pytest.raises(Stopped):
        model_profile(FIVE, workers=1, on_progress=progress, stop=stop)

    assert len(began) <= 2 and max(seen) <= 2


def _modeled_with_waves(
    description: ProfileDescription, frame_count: int = 5
) -> tuple[ModeledProfile, list[tuple[MeshedRun, Wavefield]]]:
    """The profile `description` describes modeled with its runs' waves, `frame_count` frames each,
    and those waves, each with its run's mesh, as the modeling hands them over."""
    handed: list[tuple[MeshedRun, Wavefield]] = []
    profile = model_profile(
        description,
        workers=1,
        frame_count=frame_count,
        on_waves=lambda run, waves: handed.append((run, waves)),
    )
    return profile, handed


TWO_SHOTS = changed(QUIET, shots__every=None, shots__positions_m=(-2.0, 13.0))


@stubbed
@pytest.mark.parametrize("ground", [BASE.ground, FAULT], ids=["same_all_along", "changing"])
def test_a_profile_hands_each_runs_waves_over_with_its_mesh_its_records_unchanged(
    ground: ColumnGround | ChangingGround,
) -> None:
    description = changed(TWO_SHOTS, ground=ground)

    profile, handed = _modeled_with_waves(description)

    assert [run for run, _ in handed] == list(profile.meshes)
    assert all(waves.times_s.size == 5 for _, waves in handed)
    assert profile.records == model_profile(description, workers=1).records


@stubbed
@pytest.mark.parametrize(
    ("ground", "folded"), [(BASE.ground, True), (FAULT, False)], ids=["same_all_along", "changing"]
)
def test_a_shots_waves_are_its_runs_dumps_over_the_section_at_its_times_in_its_record(
    ground: ColumnGround | ChangingGround, folded: bool
) -> None:
    # The second of two shots, at 13 m, its trigger error its time in its record: a ground the
    # same all along runs one side of it, joined to its mirror; one that changes, its section. Its
    # run modeled alone is the profile's modeling's own run, its waves the same.
    description = changed(TWO_SHOTS, ground=ground)
    profile, handed = _modeled_with_waves(description)

    run, run_waves = shot_run_waves(description, 1, 5)

    assert (run, run_waves) in handed and 1 in run.shot_indices and run.folded == folded
    shot = profile.drew.shots[1]
    wavefield = shot_waves(run_waves, shot.position_m, shot.time_s, description.source.wavelet)
    positions_m = wavefield.positions_m
    assert positions_m[0] < 0.0 and positions_m[-1] > 11.0 + 2.0  # past the receivers
    assert np.allclose(positions_m - 13.0, 13.0 - positions_m[::-1]) == folded
    assert wavefield.elevations_m[0] == pytest.approx(0.0, abs=1e-9)  # the surface, then down
    times_s = wavefield.times_s
    assert times_s.size == 5 and np.all(np.diff(times_s) > 0)
    steps_apart_s = np.diff(times_s)
    np.testing.assert_allclose(steps_apart_s, steps_apart_s[0])  # the run's steps over the count
    first_s = times_s[0] - shot_times_s(description)[1]  # a band's lead is 0: from the shot
    assert 0 < steps_apart_s[0] - first_s < 0.01 * steps_apart_s[0]  # a time step before
    surface = wavefield.vertical_amplitudes[:3, 0, :]  # its ring inside the mesh
    assert np.isfinite(surface).all()
    np.testing.assert_allclose(
        np.abs(positions_m - 13.0)[np.argmax(-surface, axis=1)],
        STUB_RING_VELOCITY_M_PER_S * (times_s[:3] - shot_times_s(description)[1]),
        atol=STUB_RING_WIDTH_M,
    )  # the ring, downward positive


def test_a_shots_run_refuses_a_shot_the_profile_does_not_hold() -> None:
    with pytest.raises(ValueError, match="one of the 2 shots'"):
        shot_run_waves(TWO_SHOTS, 2, 5)


# By SPECFEM2D itself (slow; skipped without it).


@pytest.mark.slow
@pytest.mark.parametrize("geometry", ["axisymmetric", "plane_strain"])
def test_a_profile_is_the_same_from_its_cache_and_run_again(
    tmp_path: Path, specfem2d_cache: Path, geometry: Literal["axisymmetric", "plane_strain"]
) -> None:
    description = changed(FILE, specfem2d=Specfem2D(geometry=geometry, source_type="vertical"))
    folders = [tmp_path / name for name in ("run", "cached", "again")]
    for folder in folders:
        if folder.name == "again":
            shutil.rmtree(specfem2d_cache)
        write_modeled_profile(model_profile(description, workers=1), folder)
    written = [
        {
            path.relative_to(folder): path.read_bytes()
            for path in folder.rglob("*")
            if path.is_file()
        }
        for folder in folders
    ]
    assert written[0] == written[1] == written[2]


# A layer over a half-space: its Rayleigh waves' mode 0 by sigpipe's dispersion forward, which an
# elastic run of SPECFEM2D must image where three wavelengths fit the profile (the physics test's,
# axisymmetric: no frequency beyond MODE_0_TOLERANCE).
LAYER = layered((5.0, 1_000.0), (150.0, 450.0), (300.0, 900.0), (1_800.0, 2_000.0))


@pytest.mark.slow
@pytest.mark.usefixtures("specfem2d_cache")
def test_a_small_elastic_profile_images_its_columns_mode_0() -> None:
    receiver_count, spacing_m = 48, 1.0
    description = ProfileDescription(
        ground=ColumnGround(column=LAYER),
        quality_factor=None,
        receivers=Receivers(count=receiver_count, spacing_m=spacing_m),
        shots=Shots(positions_m=(-5.0,)),
        record=Recording(duration_s=1.5, sampling_frequency_hz=1_000.0, quantity="displacement"),
        source=ShotSource(wavelet=BandWavelet(min_frequency_hz=5.0, max_frequency_hz=50.0)),
        noise=ProfileNoise(clean=True),
        specfem2d=AXISYMMETRIC,
    )

    profile = model_profile(description, workers=1)

    (stream,) = profile.records.values()
    image = dispersion_phase_shift(
        stream,
        wave_type="rayleigh",
        min_frequency_hz=5.0,
        max_frequency_hz=50.0,
        min_velocity_m_per_s=80.0,
        max_velocity_m_per_s=700.0,
        velocity_count=400,
    )
    (true_velocities_m_per_s,) = mode_velocities(
        LAYER, image.frequencies_hz, wave_type="rayleigh", velocity_type="phase", mode_count=1
    )
    spread_m = (receiver_count - 1) * spacing_m
    fit = true_velocities_m_per_s / image.frequencies_hz <= spread_m / 3  # three wavelengths fit
    error = ridge_error(
        image.energies,
        image.velocities_m_per_s,
        receiver_count,
        np.where(fit, true_velocities_m_per_s, np.nan),
        MODE_0_TOLERANCE,
    )
    assert fit.sum() == 55 and error == 0.0


@pytest.mark.slow
@pytest.mark.usefixtures("specfem2d_cache")
@pytest.mark.parametrize("geometry", ["axisymmetric", "plane_strain"])
def test_a_small_profiles_wavefield_leaves_its_shot(
    geometry: Literal["axisymmetric", "plane_strain"],
) -> None:
    # LAYER's waves from a shot 2 m before 12 receivers, 20 frames of the run (a frame every
    # 28 ms), modeled with the profile: in the first, none past where its fastest wave could be (the
    # half-space's P, 900 m/s, 25 m from the shot); then they reach farther from frame to frame.
    # The profile's record modeled with them is its record modeled without: the dumps change no run.
    description = ProfileDescription(
        ground=ColumnGround(column=LAYER),
        quality_factor=30.0,
        receivers=Receivers(count=12, spacing_m=1.0),
        shots=Shots(positions_m=(-2.0,)),
        record=Recording(duration_s=0.5, sampling_frequency_hz=1_000.0, quantity="velocity"),
        source=ShotSource(wavelet=BandWavelet(min_frequency_hz=10.0, max_frequency_hz=30.0)),
        noise=ProfileNoise(clean=True),
        specfem2d=Specfem2D(geometry=geometry, source_type="vertical"),
    )

    profile, ((_, run_waves),) = _modeled_with_waves(description, 20)

    shot = profile.drew.shots[0]
    wavefield = shot_waves(run_waves, shot.position_m, shot.time_s, description.source.wavelet)
    (waves_record,) = profile.records.values()
    (profile_record,) = model_profile(description, workers=1).records.values()
    peak = float(np.abs(profile_record.amplitudes).max())
    np.testing.assert_allclose(waves_record.amplitudes, profile_record.amplitudes, atol=1e-6 * peak)
    motions = np.nan_to_num(
        np.hypot(wavefield.vertical_amplitudes, wavefield.horizontal_amplitudes)
    )
    distances_m = np.abs(wavefield.positions_m + 2.0)
    assert wavefield.times_s[0] < 0.03 and distances_m.max() > 40.0
    first = motions[0]
    near, far = (
        np.sqrt((first[:, held] ** 2).mean()) for held in (distances_m <= 5.0, distances_m >= 30.0)
    )
    assert far < 1e-5 * near
    reaches_m = [
        distances_m[(motion >= 1e-4 * motions.max()).any(axis=0)].max() for motion in motions[:5]
    ]
    assert reaches_m[0] < reaches_m[1] < reaches_m[2] <= reaches_m[3] <= reaches_m[4]
