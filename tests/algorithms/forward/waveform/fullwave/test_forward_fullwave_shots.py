"""The full-wave shots (shots): a shot's section, run whole (plane strain), or its ground spun
round it (axisymmetric, a ground the same all along only); the runs a line's shots share, the
record SPECFEM2D's own, delayed by its time; each run's waves with its mesh, and one shot's run
alone with its waves; a stub standing for SPECFEM2D's seismograms and dumps."""

import io
import re
import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from conftest import STUB_RING_VELOCITY_M_PER_S, STUB_RING_WIDTH_M
from layered_grounds import ABRUPT_GROUNDS, layered, varying
from specfem2d_settings import AXISYMMETRIC, PLANE_STRAIN

from sigpipe.algorithms.forward.waveform.fullwave import runs, shots
from sigpipe.algorithms.forward.waveform.fullwave.mesh import mesh_layout
from sigpipe.algorithms.grounds.drawing.ground import drawn_ground
from sigpipe.algorithms.grounds.sections.velocity import ground_grid
from sigpipe.objects.coordinate import POSITION_MARGIN_M, Coordinate
from sigpipe.objects.forward.mesh import MeshedRun, RunPlan
from sigpipe.objects.forward.modeling import AbsorbingBoundary, MakingTime, SourceType, Specfem2D
from sigpipe.objects.forward.wavefield import Wavefield
from sigpipe.objects.forward.wavelet import BandWavelet, Ricker, Wavelet
from sigpipe.objects.grounds.drawing import (
    AnyShape,
    Drawing,
    DrawnGround,
    Interface,
    Layer,
    Rectangle,
)
from sigpipe.objects.grounds.ground import AnyGround, LateralChange, LineGround
from sigpipe.objects.grounds.velocity_model import Elastic, VelocityGrid, VelocitySection
from sigpipe.objects.records.stream import MotionQuantity
from sigpipe.running.tasks import ProgressCallback, Stopped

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
QUALITY_FACTOR = 30.0
RECEIVER_POSITIONS_M = np.arange(12) * 1.0
# How near a making's whole time lies to its parts' sum (s): exact but for float's last digits.
DURATION_MARGIN_S = 1e-9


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


def _fault() -> LineGround:
    return LineGround(change=LateralChange.FAULT, left=LAYER.column(0.0),
                      right=THICKER.column(0.0), change_start_m=8.0, change_end_m=8.0)  # fmt: skip


def _shot(
    ground: AnyGround, x: float, shot_time_s: float, settings: Specfem2D = AXISYMMETRIC
) -> np.ndarray:
    (made,), _ = shots.synthesize_shots(
        ground,
        [x],
        [0.0],
        RECEIVER_POSITIONS_M,
        np.zeros(len(RECEIVER_POSITIONS_M)),
        SAMPLING_FREQUENCY_HZ,
        0.5,
        WAVELET,
        QUALITY_FACTOR,
        [shot_time_s],
        settings,
        quantity="displacement",
    )
    return made


def test_a_full_wave_record_is_the_runs_own_delayed_by_its_shot_time(
    specfem_runs: list[runs.Run], specfem_stub: Callable[[runs.Run], np.ndarray]
) -> None:
    at_zero = _shot(_flat(), -2.0, 0.0)
    peak = float(np.abs(at_zero).max())
    # SPECFEM2D's own amplitude: the run's seismograms at the stations, 2 to 13 m from the shot,
    # nothing scaled.
    np.testing.assert_allclose(
        at_zero[:, :150], specfem_stub(specfem_runs[0])[:, :150], rtol=0, atol=1e-6 * peak
    )
    later = _shot(_flat(), -2.0, 0.012)
    assert not later[:, :12].any()  # nothing before the shot
    np.testing.assert_allclose(later[:, 12:], at_zero[:, :-12], rtol=0, atol=1e-9 * peak)
    between = _shot(_flat(), -2.0, 0.0123)  # a delay between samples: its phase
    frequencies_hz = np.fft.rfftfreq(2_048, 1 / SAMPLING_FREQUENCY_HZ)
    cross_spectrum = (np.fft.rfft(between, 2_048) * np.conj(np.fft.rfft(at_zero, 2_048))).sum(
        axis=0
    )
    band = (frequencies_hz >= WAVELET.min_frequency_hz) & (
        frequencies_hz <= WAVELET.max_frequency_hz
    )
    slope = np.polyfit(frequencies_hz[band], np.unwrap(np.angle(cross_spectrum[band])), 1)[0]
    assert -slope / (2 * np.pi) == pytest.approx(0.0123, abs=2e-5)


def test_a_receiver_reads_the_station_at_its_offset_from_the_shot() -> None:
    receiver_positions_m = np.arange(6) * 1.0
    np.testing.assert_allclose(
        shots.station_positions(-2.0, receiver_positions_m), [2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    )
    np.testing.assert_allclose(
        shots.station_positions(3.0, receiver_positions_m), [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0]
    )  # signed across a section, each where it is


def test_a_receiver_at_the_shots_point_is_left_out_every_other_recorded_where_it_is() -> None:
    # The fourth receiver at the shot's place, to rounding (a position summed from spacings), and
    # depth: left out (the waves are singular there); 2 m below it, recorded where it is.
    receiver_positions_m = np.array([0.0, 1.0, 2.0, 0.1 + 0.2 + 2.7, 4.0, 5.0])
    depths_m = np.zeros(6)
    np.testing.assert_array_equal(
        shots.recorded(3.0, 0.0, receiver_positions_m, depths_m), [1, 1, 1, 0, 1, 1]
    )
    depths_m[3] = 2.0
    assert shots.recorded(3.0, 0.0, receiver_positions_m, depths_m).all()


def test_a_shots_record_leaves_out_the_receiver_at_its_point(
    specfem_runs: list[runs.Run],
) -> None:
    # A shot on the sixth receiver, in plane strain: no station at its point, the others at their
    # offsets; its record a trace each other receiver.
    record = _shot(_fault(), 5.0, 0.0, PLANE_STRAIN)

    assert record.shape[0] == RECEIVER_POSITIONS_M.size - 1
    offsets_m = np.delete(RECEIVER_POSITIONS_M, 5) - 5.0
    np.testing.assert_allclose(_station_positions(specfem_runs[0]), offsets_m)


def test_a_receiver_straight_above_a_buried_shot_is_meshed_and_recorded(
    specfem_runs: list[runs.Run],
) -> None:
    # A shot 2 m under the sixth receiver, in plane strain: that receiver is off the source's
    # point (2 m above it), so the section's mesh holds its station, straight above the source,
    # and the record a trace each receiver.
    (record,), _ = shots.synthesize_shots(
        _fault(), [5.0], [2.0], RECEIVER_POSITIONS_M, np.zeros(RECEIVER_POSITIONS_M.size),
        SAMPLING_FREQUENCY_HZ, 0.5, WAVELET, QUALITY_FACTOR, [0.0], PLANE_STRAIN,
        quantity="displacement",
    )  # fmt: skip

    assert record.shape[0] == RECEIVER_POSITIONS_M.size
    np.testing.assert_allclose(
        _station_positions(specfem_runs[0]), RECEIVER_POSITIONS_M - 5.0, atol=POSITION_MARGIN_M
    )


def test_a_receiver_at_the_sources_point_is_left_out_and_its_station_refused() -> None:
    # The source 2 m down at 5 m along the line, a receiver at its point up to rounding (its place
    # summed from spacings): left out of the shot's record, and its station refused by the
    # section's mesh, which names the rule both follow.
    at_source_m = 0.1 + 0.2 + 4.7
    assert not shots.recorded(5.0, 2.0, np.array([at_source_m]), np.array([2.0])).any()
    with pytest.raises(ValueError, match="off the source's point"):
        mesh_layout(
            _fault(), 5.0, 2.0, np.array([at_source_m - 5.0, 1.0, 3.0]), np.array([2.0, 0.0, 0.0]),
            WAVELET.highest_frequency_hz, WAVELET.min_frequency_hz, axisymmetric=False,
        )  # fmt: skip


def _grid() -> VelocityGrid:
    return ground_grid(LAYER, np.arange(-5.0, 20.0), 0.1, 12.0)


@pytest.mark.parametrize(
    "settings", [AXISYMMETRIC, PLANE_STRAIN], ids=["axisymmetric", "plane_strain"]
)
@pytest.mark.parametrize("ground", [_flat, lambda: LAYER, _grid], ids=["line", "column", "grid"])
def test_an_unchanged_ground_is_run_once_for_all_its_shots(
    specfem_runs: list[runs.Run], ground: Callable[[], AnyGround], settings: Specfem2D
) -> None:
    source_positions_m = [-2.0, 4.0, 13.0]
    made, _ = shots.synthesize_shots(
        ground(),
        source_positions_m,
        [0.0] * len(source_positions_m),
        RECEIVER_POSITIONS_M,
        np.zeros(len(RECEIVER_POSITIONS_M)),
        SAMPLING_FREQUENCY_HZ,
        0.5,
        WAVELET,
        QUALITY_FACTOR,
        [0.0, 0.01, 0.02],
        settings,
        quantity="displacement",
    )
    assert len(made) == 3 and len(specfem_runs) == 1
    needed_distances_m = np.abs(
        RECEIVER_POSITIONS_M[None, :] - np.array(source_positions_m)[:, None]
    ).ravel()
    # Every distance a receiver reads, but the shot's own point (the receiver at 4 m, left out).
    np.testing.assert_allclose(
        _station_positions(specfem_runs[0]), np.unique(needed_distances_m[needed_distances_m > 0])
    )
    assert [one.shape[0] for one in made] == [12, 11, 12]


@pytest.mark.parametrize(
    "ground",
    [*ABRUPT_GROUNDS.values(), varying(LAYER, (2.0, 10.0))],
    ids=[*ABRUPT_GROUNDS, "a smooth change"],
)
def test_an_axisymmetric_run_is_refused_on_a_ground_that_changes_before_any_run(
    specfem_runs: list[runs.Run], ground: AnyGround
) -> None:
    with pytest.raises(ValueError, match="plane strain"):
        _shot(ground, 4.0, 0.0)
    assert not specfem_runs
    _shot(ground, 4.0, 0.0, PLANE_STRAIN)  # there it runs
    assert specfem_runs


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
    made, _ = shots.synthesize_shots(
        moving,
        [3.0, 8.0],
        [0.0, 0.0],
        RECEIVER_POSITIONS_M,
        np.zeros(len(RECEIVER_POSITIONS_M)),
        SAMPLING_FREQUENCY_HZ,
        0.5,
        WAVELET,
        QUALITY_FACTOR,
        [0.0, 0.0],
        PLANE_STRAIN,
        quantity="displacement",
    )
    assert len(made) == 2 and len(specfem_runs) == 2  # the section of each shot


def test_a_plane_strain_shot_is_one_run_over_the_section(
    specfem_runs: list[runs.Run],
) -> None:
    source_positions_m = [-2.0, 4.0, 13.0]
    made, _ = shots.synthesize_shots(
        _fault(),
        source_positions_m,
        [0.0] * len(source_positions_m),
        RECEIVER_POSITIONS_M,
        np.zeros(len(RECEIVER_POSITIONS_M)),
        SAMPLING_FREQUENCY_HZ,
        0.5,
        WAVELET,
        QUALITY_FACTOR,
        [0.0, 0.0, 0.0],
        PLANE_STRAIN,
        quantity="displacement",
    )
    assert len(made) == 3 and len(specfem_runs) == 3  # one run a shot
    for run, x_m in zip(specfem_runs, source_positions_m, strict=True):
        offsets_m = RECEIVER_POSITIONS_M - x_m
        station_positions_m = offsets_m[offsets_m != 0]  # the receiver at the shot left out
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
def test_a_plane_strain_record_is_a_line_sources_with_the_runs_own_amplitude() -> None:
    # Nothing turns it into a point source's by its distance: on one ground it is the
    # axisymmetric shot's on the same stub, its peak falling as the stub's 1/√r.
    plane, axisymmetric = (
        _shot(_flat(), -2.0, 0.0, settings) for settings in (PLANE_STRAIN, AXISYMMETRIC)
    )
    np.testing.assert_array_equal(plane, axisymmetric)
    r_m = RECEIVER_POSITIONS_M + 2.0
    peaks = np.abs(plane).max(axis=1)
    np.testing.assert_allclose(peaks * np.sqrt(r_m), peaks[0] * np.sqrt(r_m[0]), rtol=1e-2)


@pytest.mark.parametrize("ground", [_flat(), _fault()], ids=["a flat ground", "a fault"])
def test_a_run_lasts_the_record_and_its_taper_whatever_the_ground(
    specfem_runs: list[runs.Run], ground: AnyGround
) -> None:
    # A record of 0.1 s: its run lasts it and TAPER_FRACTION of it more (here
    # MIN_TAPER_SAMPLE_COUNT, more than TAPER_FRACTION of 100), over which its waves are tapered
    # out, so that they end at 0 before they are differentiated and delayed; no window of surface
    # waves says it ends sooner.
    for duration_s, more_samples in (
        (0.1, shots.MIN_TAPER_SAMPLE_COUNT),
        (1.0, shots.TAPER_FRACTION * 1_000),
    ):
        shots.synthesize_shots(
            ground,
            [4.0],
            [0.0],
            RECEIVER_POSITIONS_M,
            np.zeros(len(RECEIVER_POSITIONS_M)),
            SAMPLING_FREQUENCY_HZ,
            duration_s,
            WAVELET,
            QUALITY_FACTOR,
            [0.0],
            PLANE_STRAIN,
            quantity="displacement",
        )
        assert specfem_runs[-1].sample_count == round(
            duration_s * SAMPLING_FREQUENCY_HZ + more_samples
        )


@pytest.mark.usefixtures("specfem_runs")
@pytest.mark.parametrize(
    "settings", [AXISYMMETRIC, PLANE_STRAIN], ids=["axisymmetric", "plane_strain"]
)
def test_a_records_velocity_is_its_displacements_derivative_to_its_end(
    settings: Specfem2D,
) -> None:
    # The stub's waves still arrive at the end of a record of 0.1 s: its velocity is the
    # derivative of its displacement there too, that of a record long enough for them to pass
    # (within 0.1 % of its peak).
    def shot(duration_s: float, quantity: MotionQuantity) -> np.ndarray:
        (record,), _ = shots.synthesize_shots(
            _flat(), [-2.0], [0.0], RECEIVER_POSITIONS_M, np.zeros(RECEIVER_POSITIONS_M.size),
            SAMPLING_FREQUENCY_HZ, duration_s, WAVELET, QUALITY_FACTOR, [0.0], settings,
            quantity=quantity,
        )  # fmt: skip
        return record

    velocity_m_per_s = shot(0.1, "velocity")
    derived = shots.derivative(shot(0.5, "displacement"), 1, SAMPLING_FREQUENCY_HZ)
    np.testing.assert_allclose(
        velocity_m_per_s,
        derived[:, : velocity_m_per_s.shape[1]],
        rtol=0,
        atol=1e-3 * np.abs(velocity_m_per_s).max(),
    )


@pytest.mark.usefixtures("specfem_runs")
def test_a_zero_phase_wavelet_s_run_starts_at_its_onset_and_its_record_at_its_time_zero() -> None:
    # The stub's waves stand at the same times from every run's start: a Ricker's run starts at
    # its onset, lead_time_s before its time zero, so they come lead_time_s sooner in its record.
    ricker = Ricker(peak_frequency_hz=25.0)

    def peaks(wavelet: Wavelet) -> np.ndarray:
        (record,), _ = shots.synthesize_shots(
            _flat(),
            [-2.0],
            [0.0],
            RECEIVER_POSITIONS_M,
            np.zeros(len(RECEIVER_POSITIONS_M)),
            SAMPLING_FREQUENCY_HZ,
            0.5,
            wavelet,
            QUALITY_FACTOR,
            [0.0],
            AXISYMMETRIC,
            quantity="displacement",
        )
        return np.argmax(np.abs(record), axis=1) / SAMPLING_FREQUENCY_HZ

    np.testing.assert_allclose(
        peaks(ricker), peaks(WAVELET) - ricker.lead_time_s, rtol=0, atol=1.5 / SAMPLING_FREQUENCY_HZ
    )


@pytest.mark.parametrize(
    "ground",
    [
        LAYER,
        _flat(),
        _grid(),
        VelocitySection(
            models=(LAYER, LAYER.replace(position=Coordinate(x_m=10.0, y_m=0.0, z_m=0.0)))
        ),
    ],
    ids=[
        "a column",
        "a line that does not change",
        "a grid of equal columns",
        "a section of equal columns",
    ],
)
def test_a_ground_the_same_all_along_is_unchanged(ground: AnyGround) -> None:
    assert shots.unchanged(ground)


def test_a_ground_level_up_to_rounding_is_unchanged() -> None:
    # Its second column's ground summed from spacings: at the first's, up to rounding.
    rounded = LAYER.replace(position=Coordinate(x_m=10.0, y_m=0.0, z_m=0.1 + 0.2 - 0.3))
    assert shots.unchanged(VelocitySection(models=(LAYER, rounded)))
    # Its layer as thick as the first's up to rounding: one floating-point step thicker.
    thickness_m = np.nextafter(LAYER.thicknesses_m[0], np.inf)
    thicker = rounded.replace(
        position=rounded.position.replace(z_m=0.0),
        thicknesses_m=np.array([thickness_m, *LAYER.thicknesses_m[1:]]),
    )
    assert shots.unchanged(VelocitySection(models=(LAYER, thicker)))


def test_a_ground_varying_smoothly_is_not_unchanged() -> None:
    assert not shots.unchanged(varying(LAYER, (2.0, 10.0)))


@pytest.mark.parametrize("name", list(ABRUPT_GROUNDS))
def test_a_ground_that_changes_abruptly_is_not_unchanged(name: str) -> None:
    assert not shots.unchanged(ABRUPT_GROUNDS[name])


SLOW = Elastic(
    shear_velocity_m_per_s=150.0, compressional_velocity_m_per_s=300.0, density_kg_per_m3=1_800.0
)
FAST = Elastic(
    shear_velocity_m_per_s=450.0, compressional_velocity_m_per_s=900.0, density_kg_per_m3=2_000.0
)
SHOT_POSITIONS_M = (0.0, 6.0, 11.0)
# A drawing around the receivers and the shots and a tenth of their length past them, half of
# it deep, its cells half a metre across and 0.25 m down: a fast half-space.
BLANK = Drawing(
    span_m=(-1.1, 12.1),
    depth_m=5.5,
    cell_m=(0.5, 0.25),
    layers=(Layer(name="half-space", material=FAST),),
)
START_M, END_M = BLANK.span_m


def _drawing(interface: Interface, *shapes: AnyShape) -> DrawnGround:
    """BLANK with a slow layer down to `interface`, under `shapes`."""
    layers = (Layer(name="top", material=SLOW), *BLANK.layers)
    return drawn_ground(
        BLANK.replace(interfaces=(interface,), layers=layers, shapes=shapes), Path()
    )


def test_a_drawing_level_all_along_spun_about_its_shots_is_run_once_as_it_is_drawn() -> None:
    # Its line at 2.1 m is painted at 2.25 m on its 0.25 m cells: its one run, spun about each
    # shot (axisymmetric), meshes the drawing, not its painted column.
    ground = _drawing(Interface(points_m=((START_M, 2.1),)))

    plans, _ = shots.shot_runs(
        ground,
        SHOT_POSITIONS_M,
        [0.0] * len(SHOT_POSITIONS_M),
        RECEIVER_POSITIONS_M,
        np.zeros(len(RECEIVER_POSITIONS_M)),
        AXISYMMETRIC,
    )

    assert shots.unchanged(ground)
    assert len(plans) == 1 and plans[0].ground == ground


@pytest.mark.parametrize(
    ("interface", "shapes"),
    [
        # Under the cells' centers at 2.125 m all along, over those at 2.375 m.
        (Interface(points_m=((START_M, 2.15), (END_M, 2.35))), ()),
        (
            Interface(points_m=((START_M, 2.1),)),
            (Rectangle(name="small", center_m=(5.1, 1.1), size_m=(0.05, 0.05), material=FAST),),
        ),
    ],
    ids=["a line off level by less than a cell", "a shape smaller than a cell"],
)
def test_a_drawing_that_changes_within_its_cells_is_not_unchanged(
    interface: Interface, shapes: tuple[AnyShape, ...]
) -> None:
    # Its picture's columns are the same all along: what it draws is not.
    ground = _drawing(interface, *shapes)

    assert len({tuple(ground.grid.column(x).thicknesses_m) for x in (START_M, 5.1, END_M)}) == 1
    assert not shots.unchanged(ground)


# A frame far wider than the line (-40 to 50 m) and deeper (60 m) than a wave at the band's lowest
# frequency needs in its fast half-space (45 m): the model each of the drawing's runs covers.
WIDE = BLANK.replace(span_m=(-40.0, 50.0), depth_m=60.0, cell_m=(1.0, 1.0))


@pytest.mark.parametrize(
    ("interface", "settings"),
    [
        (Interface(points_m=((-40.0, 2.0),)), PLANE_STRAIN),
        (Interface(points_m=((-40.0, 2.0),)), AXISYMMETRIC),
        (Interface(points_m=((-40.0, 1.0), (50.0, 4.0))), PLANE_STRAIN),
    ],
    ids=["level, plane strain", "level, axisymmetric", "sloping, plane strain"],
)
def test_a_drawings_runs_cover_its_frame_whole_their_pml_around_it(
    interface: Interface, settings: Specfem2D
) -> None:
    # The line far inside the frame: each run's PML begins at the frame's sides and bottom, never
    # inside it. In plane strain each shot is a run over the frame, its PML at the frame's sides,
    # the ground the same all along or not; a run spun about its shot (axisymmetric) makes every
    # shot, out to the frame's end farthest from any of them (11 m from its start: 51 m).
    layers = (Layer(name="top", material=SLOW), *BLANK.layers)
    ground = drawn_ground(WIDE.replace(interfaces=(interface,), layers=layers), Path())
    (start_m, end_m), depth_m = WIDE.span_m, WIDE.depth_m

    plans, _ = shots.shot_runs(
        ground,
        SHOT_POSITIONS_M,
        [0.0] * len(SHOT_POSITIONS_M),
        RECEIVER_POSITIONS_M,
        np.zeros(len(RECEIVER_POSITIONS_M)),
        settings,
    )

    axisymmetric = settings.geometry == "axisymmetric"
    assert len(plans) == (1 if axisymmetric else len(SHOT_POSITIONS_M))
    for plan in plans:
        layout = shots.run_layout(plan, WAVELET, settings)
        assert layout.pml_top_m == pytest.approx(-depth_m)
        assert plan.folded is axisymmetric
        if axisymmetric:
            assert layout.right_pml_m == pytest.approx(51.0)
        else:
            assert (layout.left_pml_m, layout.right_pml_m) == pytest.approx(
                (start_m - plan.shot_position_m, end_m - plan.shot_position_m)
            )


@pytest.mark.parametrize(
    "settings",
    [
        PLANE_STRAIN.replace(absorbing_boundary="stacey"),
        PLANE_STRAIN.replace(absorbing_boundary="none"),
        AXISYMMETRIC.replace(absorbing_boundary="none"),
    ],
    ids=["stacey", "free, plane strain", "free, axisymmetric"],
)
def test_stacey_and_free_edges_lie_where_the_c_pml_would_begin(settings: Specfem2D) -> None:
    # No absorbing layer: the domain's edges are the model's sides and the bottom the depth rule
    # gives (a wave of the band's lowest frequency in the fast half-space, 45 m, deeper than the
    # model's 5.5 m), where C-PML would begin, no margin of plain elements beyond them.
    layers = (Layer(name="top", material=SLOW), *BLANK.layers)
    drawing = WIDE.replace(
        depth_m=5.5, interfaces=(Interface(points_m=((-40.0, 2.0),)),), layers=layers
    )
    ground = drawn_ground(drawing, Path())

    plans, _ = shots.shot_runs(
        ground,
        SHOT_POSITIONS_M,
        [0.0] * len(SHOT_POSITIONS_M),
        RECEIVER_POSITIONS_M,
        np.zeros(len(RECEIVER_POSITIONS_M)),
        settings,
    )

    for plan in plans:
        layout = shots.run_layout(plan, WAVELET, settings)
        pml = shots.run_layout(plan, WAVELET, settings.replace(absorbing_boundary="c-pml"))
        assert pml.pml_top_m < -drawing.depth_m - 30.0
        assert (layout.right_m, layout.right_pml_m) == pytest.approx((pml.right_pml_m,) * 2)
        assert (layout.bottom_m, layout.pml_top_m) == pytest.approx((pml.pml_top_m,) * 2)
        if settings.geometry == "plane_strain":
            assert (layout.left_m, layout.right_m) == pytest.approx(
                (drawing.span_m[0] - plan.shot_position_m, drawing.span_m[1] - plan.shot_position_m)
            )
            assert layout.left_pml_m == pytest.approx(layout.left_m)


def test_free_edges_spun_about_a_shot_stand_at_the_frames_end_farthest_from_it() -> None:
    # Free edges reflect where they stand: each shot spun about its axis is a disc out to the
    # frame's end farthest from it, a shot and its mirror across the frame's middle (5 m) sharing
    # theirs: 0 and 10 m (50 m), 6 m (46 m), 11 m (51 m). C-PML, which absorbs as the ground going
    # on would, makes them all from one run, out to 51 m.
    layers = (Layer(name="top", material=SLOW), *BLANK.layers)
    ground = drawn_ground(
        WIDE.replace(interfaces=(Interface(points_m=((-40.0, 2.0),)),), layers=layers), Path()
    )
    positions_m = (0.0, 6.0, 10.0, 11.0)
    places = (ground, positions_m, [0.0] * len(positions_m), RECEIVER_POSITIONS_M,
              np.zeros(len(RECEIVER_POSITIONS_M)))  # fmt: skip
    free = AXISYMMETRIC.replace(absorbing_boundary="none")

    plans, run_rows = shots.shot_runs(*places, free)
    absorbed, _ = shots.shot_runs(*places, AXISYMMETRIC)

    assert [run_index for run_index, _ in run_rows] == [0, 1, 0, 2]
    assert [shots.run_layout(plan, WAVELET, free).right_m for plan in plans] == pytest.approx(
        [50.0, 46.0, 51.0]
    )
    assert len(absorbed) == 1
    assert shots.run_layout(absorbed[0], WAVELET, AXISYMMETRIC).right_pml_m == pytest.approx(51.0)


@pytest.mark.parametrize("absorbing_boundary", ["stacey", "none"])
def test_a_ground_the_same_all_along_is_folded_only_where_c_pml_absorbs_at_its_shot(
    absorbing_boundary: AbsorbingBoundary,
) -> None:
    # A folded run's other side is its C-PML, from an element past its shot, which absorbs there
    # as the ground going on would. Stacey's condition or a free edge there would send the shot's
    # waves back: each shot is its own run, its edges an element (the half-space's Vs, 450 m/s)
    # past its stations on each side.
    settings = PLANE_STRAIN.replace(absorbing_boundary=absorbing_boundary)
    places = (_flat(), SHOT_POSITIONS_M, [0.0] * len(SHOT_POSITIONS_M), RECEIVER_POSITIONS_M,
              np.zeros(len(RECEIVER_POSITIONS_M)))  # fmt: skip

    plans, _ = shots.shot_runs(*places, settings)
    absorbed, _ = shots.shot_runs(*places, PLANE_STRAIN)

    assert len(absorbed) == 1 and absorbed[0].folded
    assert len(plans) == len(SHOT_POSITIONS_M) and not any(plan.folded for plan in plans)
    for plan, x in zip(plans, SHOT_POSITIONS_M, strict=True):
        layout = shots.run_layout(plan, WAVELET, settings)
        element_m = layout.size_per_velocity_s * 450.0
        assert (layout.left_m, layout.right_m) == pytest.approx(
            (
                RECEIVER_POSITIONS_M.min() - x - element_m,
                RECEIVER_POSITIONS_M.max() - x + element_m,
            )
        )


def test_a_ground_along_the_whole_line_is_cut_an_element_past_the_stations() -> None:
    # A fault (no frame: the ground goes on past the line): each shot's PML one element (the
    # half-space's Vs, 450 m/s) past its farthest station on each side.
    plans, _ = shots.shot_runs(
        _fault(),
        SHOT_POSITIONS_M,
        [0.0] * len(SHOT_POSITIONS_M),
        RECEIVER_POSITIONS_M,
        np.zeros(len(RECEIVER_POSITIONS_M)),
        PLANE_STRAIN,
    )

    for plan in plans:
        layout = shots.run_layout(plan, WAVELET, PLANE_STRAIN)
        element_m = layout.size_per_velocity_s * 450.0
        reach_left_m = max(-float(plan.station_positions_m.min()), 0.0)
        reach_right_m = max(float(plan.station_positions_m.max()), 0.0)
        assert (layout.left_pml_m, layout.right_pml_m) == pytest.approx(
            (-(reach_left_m + element_m), reach_right_m + element_m)
        )


@pytest.mark.parametrize(
    ("source_type", "sign"), [("vertical", 1.0), ("explosion", 1.0), ("horizontal", -1.0)]
)
def test_across_the_shot_a_receiver_reads_its_twins_motion_as_the_source_mirrors_it(
    specfem_runs: list[runs.Run], source_type: SourceType, sign: float
) -> None:
    # A ground the same all along is run once, the receivers either side of the shot reading the
    # stations at their distances: a vertical force's or an explosion's vertical motion is the same
    # 3 m left and right of the shot, a horizontal force's turned over (the receiver at the shot
    # left out: the one 3 m right its record's eighth trace).
    record = _shot(LAYER, 5.0, 0.0, PLANE_STRAIN.replace(source_type=source_type))

    assert len(specfem_runs) == 1
    np.testing.assert_array_equal(record[2], sign * record[7])
    assert np.abs(record[7]).max() > 0


def _two_shots(
    ground: AnyGround, **asked: object
) -> tuple[list[MeshedRun], list[tuple[MeshedRun, Wavefield]]]:
    """The shots at -2 and 13 m, 10 ms apart in their records, over `ground` in plane strain, their
    velocity asked of `asked`: their runs' meshes, and each run's waves handed over with its mesh
    where `asked` asks for them (frame_count, and on_waves where it does not say it)."""
    handed: list[tuple[MeshedRun, Wavefield]] = []

    def hand(run: MeshedRun, waves: Wavefield) -> None:
        handed.append((run, waves))

    if "frame_count" in asked:
        asked.setdefault("on_waves", hand)
    _, meshed = shots.synthesize_shots(
        ground, [-2.0, 13.0], [0.0, 0.0], RECEIVER_POSITIONS_M,
        np.zeros(len(RECEIVER_POSITIONS_M)), SAMPLING_FREQUENCY_HZ, 0.5, WAVELET, QUALITY_FACTOR,
        [0.0, 0.01], PLANE_STRAIN, quantity="velocity", **asked,  # pyright: ignore[reportArgumentType]
    )  # fmt: skip
    return meshed, handed


@pytest.mark.parametrize("ground", [_flat, _fault], ids=["same_all_along", "changing"])
def test_each_runs_waves_are_handed_over_with_its_mesh_from_its_shot_and_start(
    specfem_runs: list[runs.Run], ground: Callable[[], AnyGround]
) -> None:
    # A ground the same all along is one run, folded: its side joined to its mirror about its shot;
    # one that changes, a run around each shot. Each run's waves are its dumps' (the stub's: a ring
    # leaving the source), at their times from its start.
    meshed, handed = _two_shots(ground(), frame_count=5)

    assert [run for run, _ in handed] == meshed and len(specfem_runs) == len(meshed)
    for (run, waves), asked in zip(handed, specfem_runs, strict=True):
        assert waves.quantity == "velocity"
        np.testing.assert_allclose(
            waves.times_s, (np.array(asked.frame_steps) - 1) * asked.time_step_s
        )
        positions_m = waves.positions_m
        assert positions_m[0] < 0.0 < positions_m[-1]
        assert np.allclose(positions_m, -positions_m[::-1]) == run.folded
        surface = waves.vertical_amplitudes[1:3, 0, :]  # its ring inside the mesh
        np.testing.assert_allclose(
            np.abs(positions_m)[np.argmax(-surface, axis=1)],
            STUB_RING_VELOCITY_M_PER_S * waves.times_s[1:3],
            atol=STUB_RING_WIDTH_M,
        )  # the ring, downward positive


def test_waves_are_asked_by_their_frame_count_and_where_they_go_together(
    specfem_runs: list[runs.Run],
) -> None:
    with pytest.raises(ValueError, match="frame_count and on_waves"):
        _two_shots(_flat(), frame_count=5, on_waves=None)
    with pytest.raises(ValueError, match="frame_count and on_waves"):
        _two_shots(_flat(), on_waves=print)
    assert not specfem_runs


@pytest.mark.parametrize("ground", [_flat, _fault], ids=["same_all_along", "changing"])
def test_a_shots_run_alone_is_its_making_with_its_waves(
    specfem_runs: list[runs.Run], ground: Callable[[], AnyGround]
) -> None:
    # The run that makes the second shot, made alone: the run the shots' making makes with their
    # waves, its mesh and its waves the same.
    meshed, handed = _two_shots(ground(), frame_count=5)
    made = list(specfem_runs)
    specfem_runs.clear()

    alone = shots.shot_run_waves(
        ground(), [-2.0, 13.0], [0.0, 0.0], RECEIVER_POSITIONS_M,
        np.zeros(len(RECEIVER_POSITIONS_M)), SAMPLING_FREQUENCY_HZ, 0.5, WAVELET, QUALITY_FACTOR,
        PLANE_STRAIN, 1, quantity="velocity", frame_count=5,
    )  # fmt: skip

    index = next(index for index, run in enumerate(meshed) if 1 in run.shot_indices)
    assert [run.key for run in specfem_runs] == [made[index].key]
    assert alone == handed[index]
    with pytest.raises(ValueError, match="one of the 2 shots'"):
        shots.shot_run_waves(
            ground(), [-2.0, 13.0], [0.0, 0.0], RECEIVER_POSITIONS_M,
            np.zeros(len(RECEIVER_POSITIONS_M)), SAMPLING_FREQUENCY_HZ, 0.5, WAVELET,
            QUALITY_FACTOR, PLANE_STRAIN, 2, quantity="velocity", frame_count=5,
        )  # fmt: skip


def _fault_runs() -> tuple[list[RunPlan], list[tuple[int, np.ndarray]]]:
    """The runs of three shots over _fault in plane strain: a run around each."""
    return shots.shot_runs(
        _fault(), [-2.0, 5.0, 13.0], [0.0] * 3, RECEIVER_POSITIONS_M,
        np.zeros(len(RECEIVER_POSITIONS_M)), PLANE_STRAIN,
    )  # fmt: skip


def test_the_runs_meshed_on_several_cores_are_those_meshed_one_by_one() -> None:
    plans, run_rows = _fault_runs()
    seen: list[tuple[int, int]] = []

    one_by_one = shots.meshed_runs(plans, run_rows, WAVELET, PLANE_STRAIN)
    together = shots.meshed_runs(
        plans, run_rows, WAVELET, PLANE_STRAIN, workers=3,
        on_progress=lambda done, total: seen.append((done, total)),
    )  # fmt: skip

    assert len(plans) == 3
    assert seen == [(0, 3), (1, 3), (2, 3), (3, 3)]
    for alone, pooled, plan in zip(one_by_one, together, plans, strict=True):
        assert alone.shot_indices == pooled.shot_indices
        np.testing.assert_array_equal(alone.mesh.node_positions_m, pooled.mesh.node_positions_m)
        np.testing.assert_array_equal(alone.mesh.element_nodes, pooled.mesh.element_nodes)
        keys = [
            shots._prepared(  # pyright: ignore[reportPrivateUsage]
                plan, meshed.mesh, WAVELET, QUALITY_FACTOR, SAMPLING_FREQUENCY_HZ, 0.5,
                PLANE_STRAIN, None,
            ).key
            for meshed in (alone, pooled)
        ]  # fmt: skip
        assert keys[0] == keys[1]


@pytest.mark.parametrize("workers", [1, 2])
def test_a_stop_set_before_the_meshing_meshes_nothing(workers: int) -> None:
    plans, run_rows = _fault_runs()
    stop = threading.Event()
    stop.set()
    seen: list[tuple[int, int]] = []

    with pytest.raises(Stopped):
        shots.meshed_runs(
            plans, run_rows, WAVELET, PLANE_STRAIN, workers=workers,
            on_progress=lambda done, total: seen.append((done, total)), stop=stop,
        )  # fmt: skip

    assert seen == []


@pytest.mark.usefixtures("specfem_runs")
def test_a_shots_waves_take_the_cores_given(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[int] = []
    stub = shots.simulate  # specfem_runs'

    def simulate(given: list[runs.Run], workers: int = 1, **rest: object) -> list[np.ndarray]:
        asked.append(workers)
        return stub(given, workers, **rest)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(shots, "simulate", simulate)
    shots.shot_run_waves(
        _flat(), [-2.0, 13.0], [0.0, 0.0], RECEIVER_POSITIONS_M,
        np.zeros(len(RECEIVER_POSITIONS_M)), SAMPLING_FREQUENCY_HZ, 0.5, WAVELET, QUALITY_FACTOR,
        PLANE_STRAIN, 1, quantity="velocity", frame_count=5, workers=6,
    )  # fmt: skip

    assert asked == [6]


def test_a_lines_making_time_holds_its_meshing(monkeypatch: pytest.MonkeyPatch) -> None:
    def time_runs(
        given: list[runs.Run],
        workers: int = 1,
        on_progress: ProgressCallback | None = None,
        stop: threading.Event | None = None,  # noqa: ARG001
    ) -> MakingTime:
        assert on_progress is not None
        on_progress(0, 1)
        on_progress(1, 1)
        return runs.making_time(workers, len(given), 0, [])

    monkeypatch.setattr(shots, "time_runs", time_runs)
    seen: list[tuple[int, int]] = []

    making = shots.time_shots(
        _fault(), [-2.0, 5.0, 13.0], [0.0] * 3, RECEIVER_POSITIONS_M,
        np.zeros(len(RECEIVER_POSITIONS_M)), SAMPLING_FREQUENCY_HZ, 0.5, WAVELET, QUALITY_FACTOR,
        PLANE_STRAIN, quantity="displacement", workers=2,
        on_progress=lambda done, total: seen.append((done, total)),
    )  # fmt: skip

    assert (making.cores, making.run_count, making.kept_count) == (2, 3, 0)
    assert making.preparing_s > 0.0
    assert abs(making.duration_s - making.preparing_s) < DURATION_MARGIN_S
    assert seen == [(0, 5), (1, 5), (2, 5), (3, 5), (3, 4), (4, 4)]


def test_fewer_than_one_core_is_refused_before_any_meshing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    meshings: list[tuple[object, ...]] = []

    def meshed_runs(*arguments: object) -> None:
        meshings.append(arguments)

    monkeypatch.setattr(shots, "meshed_runs", meshed_runs)
    line = (
        _flat(), [4.0], [0.0], RECEIVER_POSITIONS_M, np.zeros(len(RECEIVER_POSITIONS_M)),
        SAMPLING_FREQUENCY_HZ, 0.5, WAVELET, QUALITY_FACTOR,
    )  # fmt: skip
    refused = re.escape("workers must be at least 1. Got 0.")

    with pytest.raises(ValueError, match=refused):
        shots.synthesize_shots(*line, [0.0], PLANE_STRAIN, quantity="displacement", workers=0)
    with pytest.raises(ValueError, match=refused):
        shots.time_shots(*line, PLANE_STRAIN, quantity="displacement", workers=0)
    assert not meshings


def test_a_derivative_is_the_spectrum_times_i2pi_f_to_the_order() -> None:
    # A sine of 20 whole periods: exact to the rounding of the transform.
    times_s = np.arange(1_000) / SAMPLING_FREQUENCY_HZ
    angular_frequency_rad_per_s = 2 * np.pi * 20.0
    wave = np.sin(angular_frequency_rad_per_s * times_s)[None, :]

    np.testing.assert_array_equal(shots.derivative(wave, 0, SAMPLING_FREQUENCY_HZ), wave)
    np.testing.assert_allclose(
        shots.derivative(wave, 1, SAMPLING_FREQUENCY_HZ),
        angular_frequency_rad_per_s * np.cos(angular_frequency_rad_per_s * times_s)[None, :],
        rtol=0,
        atol=1e-9 * angular_frequency_rad_per_s,
    )
    np.testing.assert_allclose(
        shots.derivative(wave, 2, SAMPLING_FREQUENCY_HZ),
        -(angular_frequency_rad_per_s**2) * wave,
        rtol=0,
        atol=1e-9 * angular_frequency_rad_per_s**2,
    )
