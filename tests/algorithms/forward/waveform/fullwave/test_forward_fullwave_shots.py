"""The full-wave shots (shots): a shot's sides, each run on its own ground, or its
section, run whole and its line source turned into a point source; the runs a line's shots share,
the record scaled to the modal shot's level and delayed by its time, the truth from the ground; a
stub standing for SPECFEM2D's seismograms."""

import io
from collections.abc import Callable

import numpy as np
import pytest
from layered_grounds import layered
from scipy.special import hankel2

from sigpipe.algorithms.forward.waveform.fullwave import runs, shots
from sigpipe.algorithms.forward.waveform.modal.shots import (
    body_arrivals,
    derivative,
    modal_shot,
    surface_level,
)
from sigpipe.algorithms.grounds.sections.velocity import ground_grid
from sigpipe.objects.forward.modeling import (
    ModeExcitation,
    MotionQuantity,
    ShotContent,
    ShotTruth,
    Specfem2D,
)
from sigpipe.objects.forward.wavelet import BandWavelet, Ricker, Wavelet
from sigpipe.objects.grounds.ground import AnyGround, LateralChange, LineGround
from sigpipe.objects.grounds.velocity_model import VelocityGrid

LAYER = layered(
    thicknesses_m=(5.0, 1_000.0),
    shear_velocities_m_per_s=(150.0, 450.0),
    compressional_velocities_m_per_s=(300.0, 900.0),
    densities_kg_per_m3=(1_800.0, 2_000.0),
)
THICKER = layered(
    thicknesses_m=(7.0, 1_000.0),
    shear_velocities_m_per_s=(170.0, 450.0),
    compressional_velocities_m_per_s=(340.0, 900.0),
    densities_kg_per_m3=(1_800.0, 2_000.0),
)
WAVELET = BandWavelet(min_frequency_hz=10.0, max_frequency_hz=40.0)
SAMPLING_FREQUENCY_HZ = 1_000.0
# Mode 0 only, no body wave.
CONTENT = ShotContent(
    mode_excitations=(
        ModeExcitation(mode=0, strength=1.0, min_frequency_hz=1.0, max_frequency_hz=100.0),
    )
)
RECEIVER_POSITIONS_M = np.arange(12) * 1.0
AXISYMMETRIC, PLANE = Specfem2D(geometry="axisymmetric"), Specfem2D(geometry="plane_strain")


def _station_positions(run: runs.Run) -> np.ndarray:
    rows = run.files["DATA/STATIONS"].decode().splitlines()
    return np.array([float(row.split()[2]) for row in rows])


def _node_positions(run: runs.Run) -> np.ndarray:
    return np.loadtxt(io.BytesIO(run.files["DATA/nodes_coords_file"]), skiprows=1)


def _materials(run: runs.Run) -> set[tuple[float, ...]]:
    """The density, Vp and Vs the run's points hold (its model's files)."""
    properties = [np.frombuffer(run.files[f"DATA/proc000000_{name}.bin"][4:-4], dtype="<f4")
                  for name in ("rho", "vp", "vs")]  # fmt: skip
    return set(zip(*(values.tolist() for values in properties), strict=True))


def _flat() -> LineGround:
    column = LAYER.column(0.0)
    return LineGround(
        change=LateralChange.NONE, left=column, right=column, change_start_m=0.0, change_end_m=0.0
    )


def _shot(ground: AnyGround, x: float, shot_time_s: float) -> tuple[np.ndarray, ShotTruth]:
    (made,) = shots.synthesize_shots(
        ground,
        [x],
        RECEIVER_POSITIONS_M,
        SAMPLING_FREQUENCY_HZ,
        0.5,
        WAVELET,
        CONTENT,
        [shot_time_s],
        AXISYMMETRIC,
        quantity="displacement",
    )
    return made


@pytest.mark.usefixtures("specfem_runs")
def test_a_full_wave_shot_takes_its_truth_from_the_ground() -> None:
    traces, truth = _shot(_flat(), -2.0, 0.01)
    _, modal = modal_shot(
        _flat(),
        -2.0,
        RECEIVER_POSITIONS_M,
        SAMPLING_FREQUENCY_HZ,
        0.5,
        WAVELET,
        CONTENT,
        0.01,
        quantity="displacement",
    )
    np.testing.assert_array_equal(truth.surface_window_s, modal.surface_window_s)
    expected = {  # every body wave, whatever the content: the physics excites them all
        name: 0.01 + onset
        for name, onset in body_arrivals(LAYER.column(0.0), RECEIVER_POSITIONS_M + 2.0).items()
        if name != "air"
    }
    assert truth.arrival_times_s.keys() == expected.keys() and not modal.arrival_times_s
    for name, onset in expected.items():
        np.testing.assert_array_equal(truth.arrival_times_s[name], onset)
    assert truth.surface.shape == truth.body.shape == traces.shape
    assert np.isnan(truth.surface).all() and np.isnan(truth.body).all()


@pytest.mark.usefixtures("specfem_runs")
def test_a_full_wave_record_is_scaled_to_the_modal_shots_level_and_delayed_by_its_shot_time() -> (
    None
):
    _, modal = modal_shot(
        _flat(),
        -2.0,
        RECEIVER_POSITIONS_M,
        SAMPLING_FREQUENCY_HZ,
        0.5,
        WAVELET,
        CONTENT,
        0.012,
        quantity="displacement",
    )
    later, truth = _shot(_flat(), -2.0, 0.012)
    level = surface_level(modal.surface, modal.surface_window_s, SAMPLING_FREQUENCY_HZ)
    assert surface_level(later, truth.surface_window_s, SAMPLING_FREQUENCY_HZ) == pytest.approx(
        level, rel=1e-12
    )
    at_zero, _ = _shot(_flat(), -2.0, 0.0)
    assert not later[:, :12].any()  # nothing before the shot
    # The same run, delayed, at one scale from it: each is at its own modal shot's level, within
    # its own surface windows. Mode 0's excitation steps up 70 times between 11.5 and 13.7 Hz on
    # this ground (its swing from the half-space's velocity to the layer's), which rings for
    # seconds: a record's end cuts its own share of that, and its windows move with it.
    peak = float(np.abs(at_zero).max())
    scale = float(np.sum(later[:, 12:] * at_zero[:, :-12]) / np.sum(at_zero[:, :-12] ** 2))
    np.testing.assert_allclose(later[:, 12:], scale * at_zero[:, :-12], rtol=0, atol=1e-9 * peak)
    assert scale == pytest.approx(1, abs=1e-2)
    between, _ = _shot(_flat(), -2.0, 0.0123)  # a delay between samples: its phase
    frequencies_hz = np.fft.rfftfreq(2_048, 1 / SAMPLING_FREQUENCY_HZ)
    cross_spectrum = (np.fft.rfft(between, 2_048) * np.conj(np.fft.rfft(at_zero, 2_048))).sum(
        axis=0
    )
    band = (frequencies_hz >= WAVELET.min_frequency_hz) & (
        frequencies_hz <= WAVELET.max_frequency_hz
    )
    slope = np.polyfit(frequencies_hz[band], np.unwrap(np.angle(cross_spectrum[band])), 1)[0]
    assert -slope / (2 * np.pi) == pytest.approx(0.0123, abs=2e-5)


def test_a_shots_parts_are_its_sides_or_its_section() -> None:
    receiver_positions_m = np.arange(6) * 1.0
    sides = shots.shot_parts([-2.0, 3.0], receiver_positions_m, axisymmetric=True)
    assert [(part.shot_index, part.side) for part in sides] == [(0, 1), (1, 1), (1, -1)]
    np.testing.assert_array_equal(sides[0].receiver_indices, range(6))
    np.testing.assert_allclose(sides[0].station_positions_m, [2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    np.testing.assert_array_equal(sides[1].receiver_indices, [3, 4, 5])
    np.testing.assert_allclose(
        sides[1].station_positions_m, [0.5, 1.0, 2.0]
    )  # at the shot: half a gap
    np.testing.assert_array_equal(sides[2].receiver_indices, [0, 1, 2])
    np.testing.assert_allclose(sides[2].station_positions_m, [3.0, 2.0, 1.0])
    (section,) = shots.shot_parts([3.0], receiver_positions_m, axisymmetric=False)
    assert (section.shot_index, section.side) == (0, 0)
    np.testing.assert_array_equal(section.receiver_indices, range(6))
    np.testing.assert_allclose(section.station_positions_m, [-3.0, -2.0, -1.0, 0.5, 1.0, 2.0])


def _grid() -> VelocityGrid:
    return ground_grid(LAYER, np.arange(-5.0, 20.0), 0.1, 12.0)


@pytest.mark.parametrize("settings", [AXISYMMETRIC, PLANE], ids=["axisymmetric", "plane_strain"])
@pytest.mark.parametrize("ground", [_flat, lambda: LAYER, _grid], ids=["line", "column", "grid"])
def test_an_unchanged_ground_is_run_once_for_all_its_shots(
    specfem_runs: list[runs.Run], ground: Callable[[], AnyGround], settings: Specfem2D
) -> None:
    source_positions_m = [-2.0, 4.0, 13.0]
    made = shots.synthesize_shots(
        ground(),
        source_positions_m,
        RECEIVER_POSITIONS_M,
        SAMPLING_FREQUENCY_HZ,
        0.5,
        WAVELET,
        CONTENT,
        [0.0, 0.01, 0.02],
        settings,
        quantity="displacement",
    )
    assert len(made) == 3 and len(specfem_runs) == 1
    needed_distances_m = np.abs(
        RECEIVER_POSITIONS_M[None, :] - np.array(source_positions_m)[:, None]
    ).ravel()
    np.testing.assert_allclose(
        _station_positions(specfem_runs[0]), np.unique(np.maximum(needed_distances_m, 0.5))
    )


def test_each_side_of_a_shot_runs_on_its_own_ground(
    specfem_runs: list[runs.Run], specfem_stub: Callable[[runs.Run], np.ndarray]
) -> None:
    fault = LineGround(change=LateralChange.FAULT, left=LAYER.column(0.0),
                       right=THICKER.column(0.0), change_start_m=8.0, change_end_m=8.0)  # fmt: skip
    traces, _ = _shot(fault, 4.0, 0.0)
    assert len(specfem_runs) == 2
    left, right = sorted(specfem_runs, key=lambda run: _station_positions(run).size)
    np.testing.assert_allclose(_station_positions(left), [1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(
        _station_positions(right), [0.5, *range(1, 8)]
    )  # at the shot: half a gap
    layer = {(1_800.0, 300.0, 150.0), (2_000.0, 900.0, 450.0)}
    assert _materials(left) == layer
    assert (1_800.0, 340.0, 170.0) in _materials(right) and layer & _materials(right)
    # Each receiver's trace is its side's station's, all scaled alike.
    distances_m = np.maximum(np.abs(RECEIVER_POSITIONS_M - 4.0), 0.5)
    stations_text = "".join(
        f"S{i} PA {r!r} 0.0 0.0 0.0\n" for i, r in enumerate(distances_m.tolist())
    )
    stub = specfem_stub(
        right.replace(files={**right.files, "DATA/STATIONS": stations_text.encode()})
    )
    early = slice(0, 100)
    scale = traces[:, early].ravel() @ stub[:, early].ravel() / (stub[:, early] ** 2).sum()
    np.testing.assert_allclose(traces[:, early], scale * stub[:, early], atol=1e-6 * scale)


def test_a_ground_whose_surface_moves_runs_shot_by_shot(specfem_runs: list[runs.Run]) -> None:
    # LAYER under each column's own surface, a cell (0.25 m) lower every fourth column (every
    # 0.25 m, as the mesh probes a ground): the columns' layers alike, their elevations not.
    positions_m = np.arange(0.0, 20.25, 0.25)
    surface_elevations_m = -0.25 * (np.arange(positions_m.size) // 4)
    level = ground_grid(LAYER, positions_m, 0.25, 50.0)
    depths_m = (
        surface_elevations_m[:, None] - level.elevations_m[None, :]
    )  # each cell's depth under the surface

    def by_depth(top: float, below: float) -> np.ndarray:
        return np.where(depths_m < 0, np.nan, np.where(depths_m < 5.0, top, below))

    moving = level.replace(
        shear_velocities_m_per_s=by_depth(150.0, 450.0),
        compressional_velocities_m_per_s=by_depth(300.0, 900.0),
        densities_kg_per_m3=by_depth(1_800.0, 2_000.0),
        ground_elevations_m=surface_elevations_m,
    )
    shots.synthesize_shots(
        moving,
        [3.0, 8.0],
        RECEIVER_POSITIONS_M,
        SAMPLING_FREQUENCY_HZ,
        0.5,
        WAVELET,
        CONTENT,
        [0.0, 0.0],
        AXISYMMETRIC,
        quantity="displacement",
    )
    assert len(specfem_runs) == 4  # each side of each shot


def test_the_correction_turns_a_line_sources_surface_waves_into_a_point_sources() -> None:
    # A half-space's Rayleigh wave at 200 m/s from a 20 Hz Ricker wavelet: a point source's,
    # -i·k·W·H0⁽²⁾(kr) (near field and all), and a line source's, the point source's summed
    # across the line: -2i·W·e^(-ikr). Corrected, the line source's is the point source's to 1 %
    # of its peak past a wavelength at 10 Hz (20 m), to 3.5 % at a quarter of one.
    sampling_frequency_hz, sample_count, velocity_m_per_s = 1_000.0, 4_096, 200.0
    frequencies_hz = np.fft.rfftfreq(sample_count, 1 / sampling_frequency_hz)
    wavenumbers_rad_per_m = 2 * np.pi * frequencies_hz / velocity_m_per_s
    wavelet_spectrum = (
        frequencies_hz**2
        / 20.0**3
        * np.exp(-((frequencies_hz / 20.0) ** 2))
        * np.exp(-2j * np.pi * frequencies_hz * 0.15)
    )
    r = np.array([5.0, 10.0, 20.0, 40.0, 80.0])
    line = np.fft.irfft(
        -2j * wavelet_spectrum * np.exp(-1j * wavenumbers_rad_per_m * r[:, None]), sample_count
    )
    with np.errstate(invalid="ignore"):  # H0 at k = 0, where the wavelet is 0
        exact = np.where(
            frequencies_hz > 0,
            -1j
            * wavenumbers_rad_per_m
            * wavelet_spectrum
            * hankel2(0, wavenumbers_rad_per_m * r[:, None]),
            0.0,
        )
    point = np.fft.irfft(exact, sample_count)
    slownesses_s_per_m = np.full((r.size, 1), 1 / velocity_m_per_s)  # held at every frequency
    corrected = shots.point_source(
        line, r, sampling_frequency_hz, np.array([20.0]), slownesses_s_per_m
    )
    errors = np.abs(corrected - point).max(axis=1) / np.abs(point).max(axis=1)
    assert (errors[r >= 20.0] <= 0.01).all() and (errors <= 0.035).all()


def test_a_plane_strain_shot_is_one_run_over_the_section(
    specfem_runs: list[runs.Run],
) -> None:
    fault = LineGround(change=LateralChange.FAULT, left=LAYER.column(0.0),
                       right=THICKER.column(0.0), change_start_m=8.0, change_end_m=8.0)  # fmt: skip
    source_positions_m = [-2.0, 4.0, 13.0]
    made = shots.synthesize_shots(
        fault,
        source_positions_m,
        RECEIVER_POSITIONS_M,
        SAMPLING_FREQUENCY_HZ,
        0.5,
        WAVELET,
        CONTENT,
        [0.0, 0.0, 0.0],
        PLANE,
        quantity="displacement",
    )
    assert len(made) == 3 and len(specfem_runs) == 3  # one run a shot
    for run, x_m in zip(specfem_runs, source_positions_m, strict=True):
        offsets_m = RECEIVER_POSITIONS_M - x_m
        station_positions_m = np.where(
            np.abs(offsets_m) < 0.5, np.where(offsets_m < 0, -0.5, 0.5), offsets_m
        )
        np.testing.assert_allclose(_station_positions(run), np.unique(station_positions_m))
        assert "AXISYM = .false." in run.files["DATA/Par_file"].decode()
        node_positions_m = _node_positions(run)[:, 0]
        assert node_positions_m.min() < min(
            station_positions_m.min(), 0
        ) and node_positions_m.max() > max(station_positions_m.max(), 0)
    layer = {(1_800.0, 300.0, 150.0), (2_000.0, 900.0, 450.0)}
    assert layer < _materials(specfem_runs[1]) and (1_800.0, 340.0, 170.0) in _materials(
        specfem_runs[1]
    )  # the section of the shot at 4 m crosses the fault


@pytest.mark.usefixtures("specfem_runs")
def test_a_plane_strain_record_is_its_line_source_turned_into_a_point_sources() -> None:
    # On one ground every trace is turned alike but for its distance: its peak, against the
    # axisymmetric shot's on the same stub, falls as 1/√r.
    (plane, _), (axisymmetric, _) = (
        shots.synthesize_shots(
            _flat(),
            [-2.0],
            RECEIVER_POSITIONS_M,
            SAMPLING_FREQUENCY_HZ,
            0.5,
            WAVELET,
            CONTENT,
            [0.0],
            settings,
            quantity="displacement",
        )[0]
        for settings in (PLANE, AXISYMMETRIC)
    )
    ratio = np.abs(plane).max(axis=1) / np.abs(axisymmetric).max(axis=1)
    r_m = RECEIVER_POSITIONS_M + 2.0
    np.testing.assert_allclose(ratio * np.sqrt(r_m), ratio[0] * np.sqrt(r_m[0]), rtol=1e-2)


def test_a_run_whose_waves_outlast_the_record_runs_on_over_its_taper(
    specfem_runs: list[runs.Run],
) -> None:
    # The surface waves outlast a record of 0.1 s: its run lasts it and TAPER_FRACTION of it more
    # (here MIN_TAPER_SAMPLE_COUNT, more than TAPER_FRACTION of 100), over which its waves are
    # tapered out, so that they end at 0 before they are turned, differentiated and delayed.
    for shot_position_m, duration_s, more_samples in (
        (-2.0, 0.1, shots.MIN_TAPER_SAMPLE_COUNT),
        (-100.0, 1.0, shots.TAPER_FRACTION * 1_000),
    ):
        shots.synthesize_shots(
            _flat(),
            [shot_position_m],
            RECEIVER_POSITIONS_M,
            SAMPLING_FREQUENCY_HZ,
            duration_s,
            WAVELET,
            CONTENT,
            [0.0],
            PLANE,
            quantity="displacement",
        )
        assert specfem_runs[-1].sample_count == round(
            duration_s * SAMPLING_FREQUENCY_HZ + more_samples
        )


@pytest.mark.usefixtures("specfem_runs")
@pytest.mark.parametrize("settings", [AXISYMMETRIC, PLANE], ids=["axisymmetric", "plane_strain"])
def test_a_records_velocity_is_its_displacements_derivative_to_its_end(
    settings: Specfem2D,
) -> None:
    # The stub's waves still arrive at the end of a record of 0.1 s: its velocity is the
    # derivative of its displacement there too, that of a record long enough for them to pass
    # (to its level, the modal shot's in velocity: within 0.1 % of its peak), but in its first
    # samples, where a plane-strain record's correction (point_source: mode 0's slowness held past
    # the band) has a precursor of 0.2 % that wraps round its run's padded record.
    def shot(duration_s: float, quantity: MotionQuantity) -> np.ndarray:
        ((record, _),) = shots.synthesize_shots(
            _flat(), [-2.0], RECEIVER_POSITIONS_M, SAMPLING_FREQUENCY_HZ, duration_s, WAVELET,
            CONTENT, [0.0], settings, quantity=quantity,
        )  # fmt: skip
        return record

    derived = derivative(shot(0.5, "displacement"), 1, SAMPLING_FREQUENCY_HZ)[:, :100]
    velocity_m_per_s = shot(0.1, "velocity")
    scale = float((velocity_m_per_s * derived).sum() / (derived**2).sum())
    np.testing.assert_allclose(
        velocity_m_per_s[:, 5:], scale * derived[:, 5:], atol=1e-3 * np.abs(velocity_m_per_s).max()
    )


@pytest.mark.usefixtures("specfem_runs")
def test_a_zero_phase_wavelet_s_run_starts_at_its_onset_and_its_record_at_its_time_zero() -> None:
    # The stub's waves stand at the same times from every run's start: a Ricker's run starts at
    # its onset, lead_time_s before its time zero, so they come lead_time_s sooner in its record.
    ricker = Ricker(peak_frequency_hz=25.0)

    def peaks(wavelet: Wavelet) -> np.ndarray:
        ((record, _),) = shots.synthesize_shots(
            _flat(),
            [-2.0],
            RECEIVER_POSITIONS_M,
            SAMPLING_FREQUENCY_HZ,
            0.5,
            wavelet,
            CONTENT,
            [0.0],
            AXISYMMETRIC,
            quantity="displacement",
        )
        return np.argmax(np.abs(record), axis=1) / SAMPLING_FREQUENCY_HZ

    np.testing.assert_allclose(
        peaks(ricker), peaks(WAVELET) - ricker.lead_time_s, rtol=0, atol=1.5 / SAMPLING_FREQUENCY_HZ
    )
