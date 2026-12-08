"""A line whose shots SPECFEM2D makes: the same runs for its clean line and its other noise draws,
what of the description reaches the runs, a line written and read back; the stub standing for
SPECFEM2D's seismograms (conftest's specfem_runs) and, by SPECFEM2D itself (slow), the same line
from its cache and run again, and a small elastic line imaging its column's mode 0."""

import shutil
import threading
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from described_lines import BASE, FAULT, QUIET, SOFT, changed, clean_twin, modeled
from layered_grounds import layered
from ridges import MODE_0_TOLERANCE, ridge_error
from specfem2d_settings import AXISYMMETRIC

from sigpipe.algorithms.dispersion.imaging.phase_shift import dispersion_phase_shift
from sigpipe.algorithms.forward.dispersion.seismic import mode_velocities
from sigpipe.algorithms.forward.waveform.fullwave import runs
from sigpipe.applications.line.modelling import (
    ColumnGround,
    LineDescription,
    LineNoise,
    Receivers,
    Recording,
    Shots,
    ShotSource,
    model_line,
    read_line_files,
    write_line,
)
from sigpipe.objects.forward.modeling import Specfem2D
from sigpipe.objects.forward.wavelet import BandWavelet, Ricker
from sigpipe.running.tasks import Stopped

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


def test_a_line_its_clean_line_and_its_other_noise_read_the_same_runs(
    specfem_runs: list[runs.Run],
) -> None:
    asked: list[list[str]] = []
    late = changed(FILE, noise__min_trigger_error_s=0.005, noise__max_trigger_error_s=0.02)
    for description in (late, clean_twin(late), changed(late, noise__draw=1)):
        model_line(description, workers=1)
        asked.append([run.key for run in specfem_runs])
        specfem_runs.clear()
    assert asked[0] == asked[1] == asked[2] and len(asked[0]) == 1  # one ground: one run


@stubbed
def test_a_line_on_uneven_receivers_hears_each_at_its_distance() -> None:
    # The stub's wave peaks 60 ms after the shot and travels at 200 m/s: each trace's peak is at
    # its receiver's distance from the shot (axisymmetric: a section's record, turned into a
    # point source's, peaks later).
    placed_m = (0.0, 1.0, 2.5, 4.0, 6.0, 7.0, 9.5, 12.0)
    line = modeled(
        clean_twin(
            changed(
                FILE,
                receivers=Receivers(positions_m=placed_m),
                shots=Shots(positions_m=(-3.0, 15.0)),
                specfem2d=AXISYMMETRIC,
            )
        )
    )
    for shot in line.drew.shots:
        stream = line.records[shot.record]
        assert [receiver.x_m for receiver in stream.acquisition.receivers] == list(placed_m)
        peaks_s = stream.times_s[np.argmax(np.abs(stream.amplitudes), axis=1)]
        np.testing.assert_allclose(
            peaks_s, 0.06 + np.abs(np.array(placed_m) - shot.position_m) / 200.0, atol=1.5e-3
        )


@stubbed
def test_a_line_is_written_and_its_description_read_back(tmp_path: Path) -> None:
    line = modeled(changed(FILE, specfem2d=AXISYMMETRIC))
    write_line(line, tmp_path / "out")
    description, drew = read_line_files(tmp_path / "out")
    assert description.model_dump_json() == line.description.model_dump_json()
    assert drew == line.drew
    assert sorted(path.name for path in (tmp_path / "out").glob("*.mseed")) == [
        "1.mseed",
        "2.mseed",
        "3.mseed",
    ]


def test_a_line_without_a_quality_factor_is_elastic(specfem_runs: list[runs.Run]) -> None:
    # SPECFEM2D's Q of none (9999) for its runs: the line's quality factor is the attenuation's.
    model_line(changed(FILE, quality_factor=None), workers=1)
    assert specfem_runs and all(
        "ATTENUATION_VISCOELASTIC = .false." in run.files["DATA/Par_file"].decode()
        for run in specfem_runs
    )
    specfem_runs.clear()
    model_line(FILE, workers=1)
    assert all(
        "ATTENUATION_VISCOELASTIC = .true." in run.files["DATA/Par_file"].decode()
        for run in specfem_runs
    )


def test_a_lines_quantity_needs_no_runs_of_its_own(specfem_runs: list[runs.Run]) -> None:
    # Its velocity and acceleration are its displacement's derivatives: the same runs hold them.
    keys = []
    for quantity in ("displacement", "velocity", "acceleration"):
        specfem_runs.clear()
        model_line(changed(FILE, record__quantity=quantity), workers=1)
        keys.append({run.key for run in specfem_runs})
    assert keys[0] == keys[1] == keys[2]


def test_the_descriptions_source_ground_and_settings_reach_the_runs(
    specfem_runs: list[runs.Run],
) -> None:
    def keys_of(description: LineDescription) -> set[str]:
        specfem_runs.clear()
        model_line(description, workers=1)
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
    model_line(changed(QUIET, ground=FAULT), workers=1)
    assert specfem_runs and all(
        "AXISYM = .false." in run.files["DATA/Par_file"].decode() for run in specfem_runs
    )
    with pytest.raises(ValueError, match="the same all along"):
        model_line(changed(QUIET, ground=FAULT, specfem2d=AXISYMMETRIC), workers=1)


# Five shots (the two ends and one every three receivers inside) on a ground that changes: one run
# each.
FIVE = changed(QUIET, ground=FAULT, shots__every=3)


@stubbed
def test_the_same_records_on_one_worker_and_four() -> None:
    one, four = model_line(FIVE, workers=1), model_line(FIVE, workers=4)

    assert list(one.records) == list(four.records) and len(one.records) == 5
    for name, stream in one.records.items():
        np.testing.assert_array_equal(stream.amplitudes, four.records[name].amplitudes)
    assert one.drew == four.drew


@stubbed
def test_progress_counts_every_run() -> None:
    seen: list[tuple[int, int]] = []

    model_line(FIVE, workers=2, on_progress=lambda done, total: seen.append((done, total)))

    assert seen == [(done, 5) for done in range(6)]


@stubbed
def test_a_stop_set_before_stops_the_line() -> None:
    stop = threading.Event()
    stop.set()

    with pytest.raises(Stopped):
        model_line(FIVE, workers=2, stop=stop)


@stubbed
def test_a_stop_set_midway_stops_the_line_before_its_last_runs() -> None:
    stop = threading.Event()
    seen: list[int] = []

    def progress(done: int, total: int) -> None:  # noqa: ARG001
        seen.append(done)
        if done == 1:
            stop.set()

    with pytest.raises(Stopped):
        model_line(FIVE, workers=1, on_progress=progress, stop=stop)

    assert max(seen) < 5


# By SPECFEM2D itself (slow; skipped without it).


@pytest.mark.slow
@pytest.mark.parametrize("geometry", ["axisymmetric", "plane_strain"])
def test_a_line_is_the_same_from_its_cache_and_run_again(
    tmp_path: Path, specfem2d_cache: Path, geometry: Literal["axisymmetric", "plane_strain"]
) -> None:
    description = changed(FILE, specfem2d=Specfem2D(geometry=geometry, source_type="vertical"))
    folders = [tmp_path / name for name in ("run", "cached", "again")]
    for folder in folders:
        if folder.name == "again":
            shutil.rmtree(specfem2d_cache)
        write_line(model_line(description, workers=1), folder)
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
# elastic run of SPECFEM2D must image where three wavelengths fit the line (the physics test's,
# axisymmetric: no frequency beyond MODE_0_TOLERANCE).
LAYER = layered((5.0, 1_000.0), (150.0, 450.0), (300.0, 900.0), (1_800.0, 2_000.0))


@pytest.mark.slow
@pytest.mark.usefixtures("specfem2d_cache")
def test_a_small_elastic_line_images_its_columns_mode_0() -> None:
    receiver_count, spacing_m = 48, 1.0
    description = LineDescription(
        ground=ColumnGround(column=LAYER),
        quality_factor=None,
        receivers=Receivers(count=receiver_count, spacing_m=spacing_m),
        shots=Shots(positions_m=(-5.0,)),
        record=Recording(duration_s=1.5, sampling_frequency_hz=1_000.0, quantity="displacement"),
        source=ShotSource(wavelet=BandWavelet(min_frequency_hz=5.0, max_frequency_hz=50.0)),
        noise=LineNoise(clean=True),
        specfem2d=AXISYMMETRIC,
    )

    line = model_line(description, workers=1)

    (stream,) = line.records.values()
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
