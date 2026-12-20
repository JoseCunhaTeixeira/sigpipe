"""The full-wave shots: SPECFEM2D's (runs) for a line's shots, made together, their runs at once: the
records, and each run's mesh placed along the line with the shots it makes (meshed_runs: each
meshed once), and where asked each run's waves (the last point says how); or the run that makes one
shot, made alone with its waves (shot_run_waves). SPECFEM2D is sigpipe's one waveform forward
model, active shots only.

- A shot and each receiver stand at their depths below the ground's surface where they are (0: on
  it). A receiver reads the station at its offset from the shot and at its depth, where it is; one
  at the source's point (mesh.at_source_point: its place and depth within POSITION_MARGIN_M),
  where the waves are singular, is left out of that shot's record (`recorded`), whose acquisition
  then lacks it. One above or below a buried shot records, in plane strain: the axisymmetric mesh
  takes no station on its axis.
- Axisymmetric (the settings' geometry), a shot is a point source on the axis of one mesh
  (mesh.side_mesh), its ground spun round it: the line's, which must be the same all along
  (`unchanged`). A ground that changes along the line is refused before any run: it is run in
  plane strain.
- In plane strain, a shot is one run over the section around it (mesh.section_mesh), its source a
  force per metre across the section: its record is a line source's, and its waves spread less
  than a point source's (body waves as 1/√r, not 1/r; surface waves not at all, not as 1/√r: they
  fall by attenuation alone).
- A ground that is one column all along the line (`unchanged`: its columns the same and every
  boundary its mesh follows level, which columns probed along the line miss between them) is run
  once for the shots at each depth, on its column (a drawing on itself, its lines where they are
  drawn): one run holds every distance and depth those shots' receivers need (a run
  `folded`: a receiver read by its distance from the shot, either side, the motion across the shot
  its mirror's, as the source's waves mirror: MIRROR_SIGNS). Spun about its shot, as far as the
  shot farthest from its frame's end (a drawing's), or under free edges, which reflect where they
  stand, a run for the shots as far from it. In plane strain, a ground along the whole line under
  C-PML alone: a folded run's other side is C-PML's layer, from an element past its shot, which
  absorbs there as the ground going on would; a drawing's shots, each over its frame, and those
  under Stacey's condition or free edges, which would send the shot's waves back, are each a run.
- A run starts at the wavelet's onset, lead_time_s before its time zero (a band's: at it), and
  lasts the record's length from the time zero (run_duration). Then TAPER_FRACTION of that more
  (MIN_TAPER_SAMPLE_COUNT samples at least), over which its waves are tapered out: they end at 0
  before they are differentiated and delayed, whether the record ends after them or not. A line's
  clean twin, its other noise draws and its other quantities read the same runs.
- The record is the run's vertical displacement at the receivers, or its velocity or acceleration
  (the record's quantity): the displacement differentiated there once or twice (`derivative`). It
  is delayed by the shot's time less the wavelet's lead (its spectrum shifted; nothing before the
  onset, what comes before the record's start dropped). Its amplitude is SPECFEM2D's own for a
  vertical force of 1 N (runs.AXISYMMETRIC_FORCE_FACTOR).
- Waves are asked by a frame count and where they go (on_waves): the runs then dump their
  wavefield that many times, of the record's quantity (runs.Frames), and once they are made each
  run's waves are handed over with its mesh, its dumps on a grid over its section from its shot, at
  their times from its start (wavefields.run_wavefield; a shot's, at its place and time in its
  record: wavefields.shot_waves). A run with frames is another run than one without them (its
  files differ): asked with waves, a line's runs are run again once."""

import math
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from sigpipe.algorithms.forward.waveform.fullwave.mesh import (
    at_source_point,
    mesh_layout,
    section_mesh,
    side_mesh,
)
from sigpipe.algorithms.forward.waveform.fullwave.runs import (
    MAX_TRIAL_COUNT,
    Frames,
    Run,
    check_cores,
    making_time,
    prepare,
    run_places,
    simulate,
    time_runs,
)
from sigpipe.algorithms.forward.waveform.fullwave.wavefields import run_wavefield
from sigpipe.algorithms.grounds.regions import boundaries
from sigpipe.algorithms.grounds.surface import depth_below_surface
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import POSITION_MARGIN_M, same_points
from sigpipe.objects.forward.mesh import Mesh, MeshedRun, MeshLayout, RunPlan
from sigpipe.objects.forward.modeling import (
    MIRROR_SIGNS,
    TIME_DERIVATIVE_ORDERS,
    MakingTime,
    SourceType,
    Specfem2D,
)
from sigpipe.objects.forward.wavefield import Wavefield
from sigpipe.objects.forward.wavelet import AnyWavelet, Wavelet
from sigpipe.objects.grounds.boundaries import VERTEX_TOLERANCE_M
from sigpipe.objects.grounds.drawing import DrawnGround, ModeledGround
from sigpipe.objects.grounds.velocity_model import VelocityModel
from sigpipe.objects.records.stream import (
    MotionQuantity,
    Stream,
    record_stream,
    span_sample_count,
    time_margin_s,
)
from sigpipe.running.stopping import finished
from sigpipe.running.tasks import ProgressCallback, check
from sigpipe.running.workers import one_thread_each

# A run is tapered out over TAPER_FRACTION of the record's length after it, MIN_TAPER_SAMPLE_COUNT
# of the record's samples at least.
TAPER_FRACTION = 0.1
MIN_TAPER_SAMPLE_COUNT = 64
# Distances are rounded to this many decimals (m) to be read as one station.
_DISTANCE_DECIMAL_COUNT = 9
# The step (m) a ground is probed at to tell whether it is one column all along the line.
_PROBE_STEP_M = 0.25

# A column's layers, what its waves depend on (not its position nor its spread): their thicknesses,
# shear and compressional velocities and densities (None: not known), a value that tells columns
# apart.
type _Materials = tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...] | None]


def full_wave_shots(
    acquisitions: Sequence[LinearAcquisition],
    ground: ModeledGround,
    sampling_frequency_hz: float,
    duration_s: float,
    wavelet: AnyWavelet,
    quality_factor: float | None,
    settings: Specfem2D,
    shot_times_s: tuple[float, ...],
    quantity: MotionQuantity,
    workers: int = 1,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
    frame_count: int | None = None,
    on_waves: Callable[[MeshedRun, Wavefield], None] | None = None,
) -> tuple[list[Stream], list[MeshedRun]]:
    """Each acquisition's shot over `ground` as its record (synthesize_shots, at the acquisitions'
    places: shot_places), at its time in it (`shot_times_s`, one an acquisition), the ground's
    motion `quantity` from `wavelet`'s force, `duration_s` (s) long at `sampling_frequency_hz`
    (Hz), its receivers those that record it (shot_stream); and the runs' meshes, each placed along
    the line with the shots it makes; each run's waves, `frame_count` frames, handed to `on_waves`
    where asked (synthesize_shots). ValueError for acquisitions that do not share their receivers,
    a place above the ground's surface, and synthesize_shots'."""
    if len(shot_times_s) != len(acquisitions):
        raise ValueError(f"{len(shot_times_s)} shot times for {len(acquisitions)} acquisitions")
    if not acquisitions:
        return [], []
    places = shot_places(ground, acquisitions)
    made, meshed = synthesize_shots(
        ground,
        *places,
        sampling_frequency_hz,
        duration_s,
        wavelet,
        quality_factor,
        shot_times_s,
        settings,
        quantity=quantity,
        frame_count=frame_count,
        on_waves=on_waves,
        workers=workers,
        on_progress=on_progress,
        stop=stop,
    )
    return [
        shot_stream(traces, acquisition, depth_m, places[3], sampling_frequency_hz, quantity)
        for traces, acquisition, depth_m in zip(made, acquisitions, places[1], strict=True)
    ], meshed


def full_wave_run_waves(
    acquisitions: Sequence[LinearAcquisition],
    shot_index: int,
    frame_count: int,
    ground: ModeledGround,
    sampling_frequency_hz: float,
    duration_s: float,
    wavelet: AnyWavelet,
    quality_factor: float | None,
    settings: Specfem2D,
    quantity: MotionQuantity,
    stop: threading.Event | None = None,
    workers: int = 1,
) -> tuple[MeshedRun, Wavefield]:
    """The run that makes the shot of `acquisitions`' acquisition `shot_index` (from 0), as
    full_wave_shots makes it of the other arguments, made alone with its waves, `frame_count`
    frames, on the `workers` cores (shot_run_waves, at the acquisitions' places: shot_places).
    `stop`, once set, ends it (sigpipe.running.tasks.Stopped)."""
    return shot_run_waves(
        ground,
        *shot_places(ground, acquisitions),
        sampling_frequency_hz,
        duration_s,
        wavelet,
        quality_factor,
        settings,
        shot_index,
        quantity=quantity,
        frame_count=frame_count,
        stop=stop,
        workers=workers,
    )


def shot_places(
    ground: ModeledGround, acquisitions: Sequence[LinearAcquisition]
) -> tuple[list[float], list[float], np.ndarray, np.ndarray]:
    """The shots' positions along `ground` and depths below its surface there (m), and their
    receivers', which the `acquisitions` share as a line's do (depth_below_surface: ValueError for
    a place above the surface; ValueError for acquisitions that do not share their receivers)."""
    receivers = acquisitions[0].receivers if acquisitions else ()
    if any(not same_points(acquisition.receivers, receivers) for acquisition in acquisitions):
        raise ValueError("SPECFEM2D's shots of a line share their receivers: these do not")
    return (
        [acquisition.source.x_m for acquisition in acquisitions],
        [depth_below_surface(ground, acquisition.source) for acquisition in acquisitions],
        np.array([receiver.x_m for receiver in receivers]),
        np.array([depth_below_surface(ground, receiver) for receiver in receivers]),
    )


def shot_stream(
    traces: np.ndarray,
    acquisition: LinearAcquisition,
    source_depth_m: float,
    receiver_depths_m: np.ndarray,
    sampling_frequency_hz: float,
    quantity: MotionQuantity,
) -> Stream:
    """The record of `acquisition`'s shot, `source_depth_m` below the surface, its receivers
    `receiver_depths_m` below it: its `traces` (those that record it: recorded) of the motion
    `quantity` from time 0, on the acquisition's receivers that record it."""
    kept = recorded(
        acquisition.source.x_m,
        source_depth_m,
        np.array([receiver.x_m for receiver in acquisition.receivers]),
        receiver_depths_m,
    )
    receivers = tuple(
        receiver for receiver, keep in zip(acquisition.receivers, kept, strict=True) if keep
    )
    return record_stream(
        traces,
        sampling_frequency_hz,
        acquisition.replace(receivers=receivers),
        quantity=quantity,
    )


def recorded(
    source_position_m: float,
    source_depth_m: float,
    receiver_positions_m: np.ndarray,
    receiver_depths_m: np.ndarray,
) -> np.ndarray:
    """Which receivers (at `receiver_positions_m` along the line and `receiver_depths_m` below the
    surface, m) record the shot at `source_position_m` and `source_depth_m`: all but one at the
    source's point (at_source_point), where the waves are singular."""
    return ~at_source_point(
        source_position_m, source_depth_m, receiver_positions_m, receiver_depths_m
    )


def synthesize_shots(
    ground: ModeledGround,
    source_positions_m: Sequence[float],
    source_depths_m: Sequence[float],
    receiver_positions_m: np.ndarray,
    receiver_depths_m: np.ndarray,
    sampling_frequency_hz: float,
    duration_s: float,
    wavelet: Wavelet,
    quality_factor: float | None,
    shot_times_s: Sequence[float],
    settings: Specfem2D,
    *,
    quantity: MotionQuantity,
    frame_count: int | None = None,
    on_waves: Callable[[MeshedRun, Wavefield], None] | None = None,
    workers: int = 1,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
) -> tuple[list[np.ndarray], list[MeshedRun]]:
    """The records (receivers, samples; float64) of the shots at `source_positions_m` (m along
    `ground`) and `source_depths_m` (m below its surface there) at their `shot_times_s` (s), read
    by the receivers at `receiver_positions_m` and `receiver_depths_m` that record each (recorded:
    one at the source's point left out), each `duration_s` (s) long
    at `sampling_frequency_hz`, their waves SPECFEM2D's by the `settings` (the module says how) and
    damped by `quality_factor` (None: elastic; runs.prepare), their runs made on the `workers`
    cores, their progress told and a stop heard (runs.simulate); and their runs' meshes, each
    meshed once, on the `workers` cores too (meshed_runs). Where `frame_count` is given, each
    run's waves, that many frames of the records' `quantity`, handed to `on_waves(run, waves)`
    with its mesh once the runs are made (the module says how; the stop heard between them).
    ValueError before any run for an axisymmetric geometry on a ground that changes along the
    line, for fewer than one core, and for a frame count without on_waves or on_waves without
    one."""
    if (frame_count is None) != (on_waves is None):
        raise ValueError(
            "Waves are asked with frame_count and on_waves together: give both, or neither"
        )
    plans, run_rows, meshed, runs = _line_runs(
        ground,
        source_positions_m,
        source_depths_m,
        receiver_positions_m,
        receiver_depths_m,
        sampling_frequency_hz,
        duration_s,
        wavelet,
        quality_factor,
        settings,
        None if frame_count is None else Frames(frame_count=frame_count, quantity=quantity),
        workers,
        None,
        stop,
    )
    seismograms = simulate(
        runs,
        workers,
        on_progress,
        stop,
        on_frames=None
        if on_waves is None
        else _waves_handed(on_waves, runs, meshed, settings.source_type, quantity),
    )
    receiver_positions_m = np.asarray(receiver_positions_m)
    records = [
        shot_record(
            seismograms[run_index][rows],
            plans[run_index].folded,
            float(x),
            receiver_positions_m[
                recorded(float(x), float(depth_m), receiver_positions_m, receiver_depths_m)
            ],
            float(shot_time_s),
            sampling_frequency_hz,
            duration_s,
            wavelet,
            settings.source_type,
            quantity,
        )
        for x, depth_m, shot_time_s, (run_index, rows) in zip(
            source_positions_m, source_depths_m, shot_times_s, run_rows, strict=True
        )
    ]
    return records, meshed


def time_shots(
    ground: ModeledGround,
    source_positions_m: Sequence[float],
    source_depths_m: Sequence[float],
    receiver_positions_m: np.ndarray,
    receiver_depths_m: np.ndarray,
    sampling_frequency_hz: float,
    duration_s: float,
    wavelet: Wavelet,
    quality_factor: float | None,
    settings: Specfem2D,
    *,
    quantity: MotionQuantity,
    frame_count: int | None = None,
    workers: int = 1,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
) -> MakingTime:
    """How long synthesize_shots takes to make the shots of the same arguments (their waves'
    `frame_count` frames where given) on the `workers` cores: their runs meshed and prepared as it
    does them, timed (the making's preparing), then their making tried (runs.time_runs);
    `on_progress(done, total)` told over the meshes (the trials yet to come counted at their
    most, MAX_TRIAL_COUNT), then the trials. `stop`, once set, ends it: Stopped. ValueError for
    fewer than one core, before any meshing."""

    def meshed(done: int, total: int) -> None:
        if on_progress is not None:
            on_progress(done, total + MAX_TRIAL_COUNT)

    started_s = time.perf_counter()
    plans, _, _, runs = _line_runs(
        ground,
        source_positions_m,
        source_depths_m,
        receiver_positions_m,
        receiver_depths_m,
        sampling_frequency_hz,
        duration_s,
        wavelet,
        quality_factor,
        settings,
        None if frame_count is None else Frames(frame_count=frame_count, quantity=quantity),
        workers,
        meshed,
        stop,
    )
    preparing_s = time.perf_counter() - started_s

    def tried(done: int, total: int) -> None:
        if on_progress is not None:
            on_progress(len(plans) + done, len(plans) + total)

    timed = time_runs(runs, workers, tried, stop)
    return making_time(timed.cores, timed.run_count, timed.kept_count, timed.rounds, preparing_s)


def shot_run_waves(
    ground: ModeledGround,
    source_positions_m: Sequence[float],
    source_depths_m: Sequence[float],
    receiver_positions_m: np.ndarray,
    receiver_depths_m: np.ndarray,
    sampling_frequency_hz: float,
    duration_s: float,
    wavelet: Wavelet,
    quality_factor: float | None,
    settings: Specfem2D,
    shot_index: int,
    *,
    quantity: MotionQuantity,
    frame_count: int,
    stop: threading.Event | None = None,
    workers: int = 1,
) -> tuple[MeshedRun, Wavefield]:
    """The run that makes shot `shot_index` (from 0) of the shots synthesize_shots makes of the same
    arguments, made alone with its waves, `frame_count` frames of the records' `quantity`, on the
    `workers` cores (runs.simulate): its mesh placed along the line and its waves, as
    synthesize_shots hands them over (the module says how). ValueError for a shot the shots do not
    hold, and synthesize_shots' and runs.prepare's; `stop`, once set, ends the run
    (sigpipe.running.tasks.Stopped)."""
    if not 0 <= shot_index < len(source_positions_m):
        raise ValueError(
            f"shot_index must be one of the {len(source_positions_m)} shots' (from 0), got "
            f"{shot_index}"
        )
    plans, run_rows = shot_runs(
        ground,
        source_positions_m,
        source_depths_m,
        receiver_positions_m,
        receiver_depths_m,
        settings,
    )
    run_index, _ = run_rows[shot_index]
    meshed = _meshed_run(plans[run_index], _shot_indices(run_rows, run_index), wavelet, settings)
    run = _prepared(
        plans[run_index], meshed.mesh, wavelet, quality_factor, sampling_frequency_hz, duration_s,
        settings, Frames(frame_count=frame_count, quantity=quantity),
    )  # fmt: skip
    made: list[tuple[MeshedRun, Wavefield]] = []
    simulate(
        [run],
        workers,
        stop=stop,
        on_frames=_waves_handed(
            lambda one, waves: made.append((one, waves)),
            [run],
            [meshed],
            settings.source_type,
            quantity,
        ),
    )
    return made[0]


def _line_runs(
    ground: ModeledGround,
    source_positions_m: Sequence[float],
    source_depths_m: Sequence[float],
    receiver_positions_m: np.ndarray,
    receiver_depths_m: np.ndarray,
    sampling_frequency_hz: float,
    duration_s: float,
    wavelet: Wavelet,
    quality_factor: float | None,
    settings: Specfem2D,
    frames: Frames | None,
    workers: int,
    on_meshed: ProgressCallback | None,
    stop: threading.Event | None,
) -> tuple[list[RunPlan], list[tuple[int, np.ndarray]], list[MeshedRun], list[Run]]:
    """The runs synthesize_shots makes of the same arguments: their plans and each shot's run and
    rows (shot_runs), their meshes on the `workers` cores (meshed_runs, telling `on_meshed` and
    hearing `stop`), and the runs prepared, dumping their wavefield as `frames` say. ValueError
    for fewer than one core, before any meshing."""
    check_cores(workers)
    plans, run_rows = shot_runs(
        ground,
        source_positions_m,
        source_depths_m,
        receiver_positions_m,
        receiver_depths_m,
        settings,
    )
    meshed = meshed_runs(plans, run_rows, wavelet, settings, workers, on_meshed, stop)
    runs = [
        _prepared(
            plan, run.mesh, wavelet, quality_factor, sampling_frequency_hz, duration_s, settings,
            frames,
        )
        for plan, run in zip(plans, meshed, strict=True)
    ]  # fmt: skip
    return plans, run_rows, meshed, runs


def _prepared(
    plan: RunPlan,
    mesh: Mesh,
    wavelet: Wavelet,
    quality_factor: float | None,
    sampling_frequency_hz: float,
    duration_s: float,
    settings: Specfem2D,
    frames: Frames | None,
) -> Run:
    """The run of `plan` on its `mesh` (runs.prepare) for records `duration_s` (s) long at
    `sampling_frequency_hz` (run_duration: from the wavelet's onset, its end tapered out), dumping
    its wavefield as `frames` say (None: never)."""
    return prepare(
        mesh,
        plan.source_depth_m,
        plan.station_positions_m,
        plan.station_depths_m,
        wavelet,
        quality_factor,
        sampling_frequency_hz,
        run_duration(wavelet, duration_s, sampling_frequency_hz),
        settings,
        frames,
    )


def _waves_handed(
    on_waves: Callable[[MeshedRun, Wavefield], None],
    runs: Sequence[Run],
    meshed: Sequence[MeshedRun],
    source_type: SourceType,
    quantity: MotionQuantity,
) -> Callable[[int, np.ndarray, np.ndarray], None]:
    """What hands the frames of each of `runs` (runs.simulate's on_frames) to `on_waves` as its
    waves, with its mesh (`meshed`'s at its index): its dumps on a grid over its section from its
    shot, at their times from its start, of the records' `quantity`, a folded run's side joined to
    its mirror as `source_type`'s waves mirror (wavefields.run_wavefield)."""

    def on_frames(index: int, points_m: np.ndarray, frames: np.ndarray) -> None:
        run, placed = runs[index], meshed[index]
        on_waves(
            placed,
            run_wavefield(
                points_m,
                frames,
                placed.mesh.surface_points_m,
                (np.asarray(run.frame_steps) - 1) * run.time_step_s,
                folded=placed.folded,
                source_type=source_type,
                quantity=quantity,
            ),
        )

    return on_frames


def shot_record(
    seismograms: np.ndarray,
    folded: bool,
    source_position_m: float,
    receiver_positions_m: np.ndarray,
    shot_time_s: float,
    sampling_frequency_hz: float,
    duration_s: float,
    wavelet: Wavelet,
    source_type: SourceType,
    quantity: MotionQuantity,
) -> np.ndarray:
    """The record (receivers, samples; float64) of the shot at `source_position_m` (m along the
    line) at `shot_time_s` (s) in it, from 0 to `duration_s` (s, its last sample's time, as a
    read record's) at `sampling_frequency_hz`, of its run's `seismograms` at its receivers (at
    `receiver_positions_m`, in their order; runs.simulate's, of `wavelet`'s force): those across
    the shot their mirror's motion as `source_type`'s waves mirror it where the run is `folded`
    (MIRROR_SIGNS), the run's end tapered out, the ground's `quantity`, delayed to the shot's
    time."""
    traces = seismograms.astype(np.float64)
    if folded:  # the receivers across the shot read their mirror's motion
        vertical_sign, _ = MIRROR_SIGNS[source_type]
        traces[station_positions(source_position_m, receiver_positions_m) < 0] *= vertical_sign
    traces *= _taper(
        traces.shape[1],
        (wavelet.lead_time_s + duration_s) * sampling_frequency_hz,
        _taper_duration(duration_s, sampling_frequency_hz) * sampling_frequency_hz,
    )
    return _delayed(
        derivative(traces, TIME_DERIVATIVE_ORDERS[quantity], sampling_frequency_hz),
        shot_time_s - wavelet.lead_time_s,
        span_sample_count(duration_s, sampling_frequency_hz),
        sampling_frequency_hz,
    )


def shot_runs(
    ground: ModeledGround,
    source_positions_m: Sequence[float],
    source_depths_m: Sequence[float],
    receiver_positions_m: np.ndarray,
    receiver_depths_m: np.ndarray,
    settings: Specfem2D,
) -> tuple[list[RunPlan], list[tuple[int, np.ndarray]]]:
    """The runs that make the shots at `source_positions_m` (m along `ground`) and
    `source_depths_m` (m below its surface there) read at `receiver_positions_m` and
    `receiver_depths_m`, and for each shot the run it is made by and the rows of that run's
    stations its receivers read (those that record it: recorded). In plane strain, each shot of a
    drawing, of a ground that changes along the line, or of any ground under Stacey's condition or
    free edges, is one run over the section around it, a drawing's covering its frame whole, its
    PML at the frame's sides and bottom. A run spun about its shot (axisymmetric), or under C-PML
    one of a ground along the whole line that is one column all along, makes the shots at each
    depth (within POSITION_MARGIN_M), its stations every distance and depth those shots need
    (folded), a drawing's out to the frame's end farthest from any of them: a folded run's other
    side is its C-PML from an element past its shot, which absorbs there as the ground going on
    would. Free edges reflect where they stand: spun about its shot, a drawing's run then makes the
    shots at a depth as far from that end (a shot and its mirror across the frame's middle).
    ValueError for an axisymmetric geometry on a ground that changes along the line: it is run in
    plane strain (the settings' geometry)."""
    receiver_positions_m = np.asarray(receiver_positions_m)
    receiver_depths_m = np.asarray(receiver_depths_m, dtype=float)
    axisymmetric = settings.geometry == "axisymmetric"
    if axisymmetric and not unchanged(ground):
        raise ValueError(
            "An axisymmetric run spins the ground around the shot, so the ground must be the same "
            "all along. A ground that changes needs plane strain."
        )
    # A drawing's model is its frame, which every run covers whole.
    drawing = ground.drawing if isinstance(ground, DrawnGround) else None
    frame_depth_m = None if drawing is None else drawing.depth_m
    stations_m = []
    for x, depth_m in zip(source_positions_m, source_depths_m, strict=True):
        kept = recorded(float(x), float(depth_m), receiver_positions_m, receiver_depths_m)
        stations_m.append(
            np.column_stack(
                (
                    station_positions(float(x), receiver_positions_m[kept]),
                    receiver_depths_m[kept],
                )
            )
        )
    # Plane strain: one run over the section around each shot, a drawing's over its frame; folded
    # only under C-PML, whose layer alone absorbs at the shot as the ground going on would.
    if not axisymmetric and (
        drawing is not None or settings.absorbing_boundary != "c-pml" or not unchanged(ground)
    ):
        plans: list[RunPlan] = []
        run_rows: list[tuple[int, np.ndarray]] = []
        for x, depth_m, shot_stations_m in zip(
            source_positions_m, source_depths_m, stations_m, strict=True
        ):
            needed_m, rows = np.unique(shot_stations_m, axis=0, return_inverse=True)
            run_rows.append((len(plans), rows.ravel()))
            frame_span_m = (
                None
                if drawing is None
                else (drawing.span_m[0] - float(x), drawing.span_m[1] - float(x))
            )
            plans.append(
                _plan(
                    ground,
                    float(x),
                    float(depth_m),
                    needed_m,
                    folded=False,
                    frame_span_m=frame_span_m,
                    frame_depth_m=frame_depth_m,
                )
            )
        return plans, run_rows
    # One ground: a run for the shots at each depth, its stations every distance and depth needed,
    # a drawing's out to its frame's end farthest from any of them (each shot's reach); under free
    # edges, which reflect where they stand, for the shots at a depth that reach as far.
    reaches_m = [
        0.0 if drawing is None else max(drawing.span_m[1] - float(x), float(x) - drawing.span_m[0])
        for x in source_positions_m
    ]
    reflected = settings.absorbing_boundary == "none"
    groups: list[list[int]] = []
    for i, depth_m in enumerate(source_depths_m):
        group = next(
            (
                group
                for group in groups
                if abs(float(source_depths_m[group[0]]) - float(depth_m)) <= POSITION_MARGIN_M
                and not (reflected and abs(reaches_m[group[0]] - reaches_m[i]) > POSITION_MARGIN_M)
            ),
            None,
        )
        if group is None:
            groups.append([i])
        else:
            group.append(i)
    plans, rows_by_shot = [], dict[int, tuple[int, np.ndarray]]()
    for shots in groups:
        depth_m = float(source_depths_m[shots[0]])
        folded_m = [
            np.column_stack((np.abs(stations_m[i][:, 0]), stations_m[i][:, 1])) for i in shots
        ]
        needed_m, rows = np.unique(np.concatenate(folded_m), axis=0, return_inverse=True)
        bounds = np.cumsum([len(one_m) for one_m in folded_m])[:-1]
        for i, shot_rows in zip(shots, np.split(rows.ravel(), bounds), strict=True):
            rows_by_shot[i] = (len(plans), shot_rows)
        frame_span_m = None if drawing is None else (0.0, max(reaches_m[i] for i in shots))
        plans.append(
            _plan(
                _one_column(ground),
                0.0,
                depth_m,
                needed_m,
                folded=True,
                frame_span_m=frame_span_m,
                frame_depth_m=frame_depth_m,
            )
        )
    return plans, [rows_by_shot[i] for i in range(len(stations_m))]


def _plan(
    ground: ModeledGround,
    shot_position_m: float,
    source_depth_m: float,
    stations_m: np.ndarray,
    *,
    folded: bool,
    frame_span_m: tuple[float, float] | None,
    frame_depth_m: float | None,
) -> RunPlan:
    """The run of the shot at `shot_position_m` and `source_depth_m` over `ground`, recording at
    `stations_m` (n, 2: m from the shot and below the surface), `folded` or not, around the
    model's frame `frame_span_m` (m from the shot) and `frame_depth_m` deep (None: none)."""
    return RunPlan(
        ground=ground,
        shot_position_m=shot_position_m,
        source_depth_m=source_depth_m,
        station_positions_m=stations_m[:, 0],
        station_depths_m=stations_m[:, 1],
        folded=folded,
        frame_span_m=frame_span_m,
        frame_depth_m=frame_depth_m,
    )


def station_positions(source_position_m: float, receiver_positions_m: np.ndarray) -> np.ndarray:
    """The station each receiver at `receiver_positions_m` (m along the line) reads for the shot at
    `source_position_m` (m): its offset from the shot (m, signed: across a section, distances
    on a side), where it is, rounded to be read as one station."""
    offsets_m = np.asarray(receiver_positions_m, dtype=float) - source_position_m
    return np.round(offsets_m, _DISTANCE_DECIMAL_COUNT)


def run_mesh(plan: RunPlan, wavelet: Wavelet, settings: Specfem2D) -> Mesh:
    """The mesh of the run `plan` for the `wavelet`'s band: the shot's ground spun round it
    (mesh.side_mesh, free-form) in the settings' axisymmetric geometry, else its section
    (section_mesh) meshed as the settings say (free-form or in rows), its PML as thick as they say
    (pml_element_count)."""
    places = (
        plan.ground, plan.shot_position_m, plan.source_depth_m, plan.station_positions_m,
        plan.station_depths_m, wavelet.highest_frequency_hz, wavelet.min_frequency_hz,
    )  # fmt: skip
    if settings.geometry == "axisymmetric":
        return side_mesh(
            *places,
            points_per_wavelength=settings.points_per_wavelength,
            pml_element_count=pml_element_count(settings),
            frame_span_m=plan.frame_span_m,
            frame_depth_m=plan.frame_depth_m,
        )
    return section_mesh(
        *places,
        points_per_wavelength=settings.points_per_wavelength,
        pml_element_count=pml_element_count(settings),
        meshing=settings.meshing,
        frame_span_m=plan.frame_span_m,
        frame_depth_m=plan.frame_depth_m,
    )


def meshed_runs(
    plans: Sequence[RunPlan],
    run_rows: Sequence[tuple[int, np.ndarray]],
    wavelet: Wavelet,
    settings: Specfem2D,
    workers: int = 1,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
) -> list[MeshedRun]:
    """Each run of `plans` meshed (run_mesh) and placed along the line: its shot's position, its
    source and stations where the run places them (runs.run_places), the shots it makes (those
    `run_rows`, shot_runs' for each shot, give it), whether it is folded (its plan's) and the
    settings' absorbing boundary; meshed `workers` at once, each in a process of its own where
    more than one (Gmsh's meshes the same as one by one), `on_progress(done, total)` told first
    and as each is meshed. `stop`, once set, ends the meshing (the processes killed at once):
    Stopped."""
    check(stop)
    shot_indices = [_shot_indices(run_rows, index) for index in range(len(plans))]
    if on_progress is not None:
        on_progress(0, len(plans))
    if workers <= 1 or len(plans) <= 1:
        meshed: list[MeshedRun] = []
        for plan, shots in zip(plans, shot_indices, strict=True):
            check(stop)
            meshed.append(_meshed_run(plan, shots, wavelet, settings))
            if on_progress is not None:
                on_progress(len(meshed), len(plans))
        return meshed
    one_thread_each()  # a mesh a core
    by_index: dict[int, MeshedRun] = {}
    with ProcessPoolExecutor(max_workers=min(workers, len(plans))) as executor:
        futures = {
            executor.submit(_meshed_run, plan, shots, wavelet, settings): index
            for index, (plan, shots) in enumerate(zip(plans, shot_indices, strict=True))
        }
        try:
            for future in finished(executor, futures, stop):
                by_index[futures[future]] = future.result()
                if on_progress is not None:
                    on_progress(len(by_index), len(plans))
        except BaseException:
            executor.shutdown(wait=False, cancel_futures=True)  # none of the others begun
            raise
    return [by_index[index] for index in range(len(plans))]


def _shot_indices(run_rows: Sequence[tuple[int, np.ndarray]], index: int) -> tuple[int, ...]:
    """The shots run `index` makes, those `run_rows` (shot_runs' for each shot) give it."""
    return tuple(shot for shot, (run_index, _) in enumerate(run_rows) if run_index == index)


def _meshed_run(
    plan: RunPlan, shot_indices: tuple[int, ...], wavelet: Wavelet, settings: Specfem2D
) -> MeshedRun:
    """The run of `plan`, which makes the shots `shot_indices`, meshed and placed along the line
    (meshed_runs says how)."""
    mesh = run_mesh(plan, wavelet, settings)
    source_m, stations_m = run_places(
        mesh, plan.source_depth_m, plan.station_positions_m, plan.station_depths_m
    )
    return MeshedRun(
        mesh=mesh,
        shot_position_m=plan.shot_position_m,
        source_position_m=source_m,
        station_positions_m=stations_m,
        shot_indices=shot_indices,
        folded=plan.folded,
        absorbing_boundary=settings.absorbing_boundary,
    )


def run_layout(plan: RunPlan, wavelet: Wavelet, settings: Specfem2D) -> MeshLayout:
    """Where run_mesh's mesh of `plan` lies, without Gmsh (mesh.mesh_layout)."""
    return mesh_layout(
        plan.ground, plan.shot_position_m, plan.source_depth_m, plan.station_positions_m,
        plan.station_depths_m, wavelet.highest_frequency_hz, wavelet.min_frequency_hz,
        axisymmetric=settings.geometry == "axisymmetric",
        points_per_wavelength=settings.points_per_wavelength,
        pml_element_count=pml_element_count(settings),
        frame_span_m=plan.frame_span_m, frame_depth_m=plan.frame_depth_m,
    )  # fmt: skip


def pml_element_count(settings: Specfem2D) -> int:
    """How many elements thick a run's PML is under `settings`: theirs under C-PML; none under
    Stacey's condition or free edges, whose edges lie where it would begin (no margin of plain
    elements beyond them)."""
    return settings.pml_element_count if settings.absorbing_boundary == "c-pml" else 0


def run_duration(wavelet: Wavelet, duration_s: float, sampling_frequency_hz: float) -> float:
    """How long (s) the run of a record `duration_s` (s) long at `sampling_frequency_hz` lasts:
    from the `wavelet`'s onset (lead_time_s before its time zero), the record's length from the
    time zero and the taper's after it (the module says how)."""
    return wavelet.lead_time_s + duration_s + _taper_duration(duration_s, sampling_frequency_hz)


def unchanged(ground: ModeledGround) -> bool:
    """Whether `ground` is one column all along the line: everywhere (no span), or over the span
    it changes within and a step past its ends, its layers and its surface's elevation the same at
    every _PROBE_STEP_M (m) and every boundary a mesh of it follows level (none closed, none
    vertical): the columns probed miss what changes between them, a bump or a small shape."""
    span_m = ground.span_m
    if span_m is None:
        return True
    start_m, end_m = span_m
    bounds = boundaries(ground, start_m - _PROBE_STEP_M, end_m + _PROBE_STEP_M)
    if bounds.verticals_m.size or not all(
        not boundary.closed and np.ptp(boundary.points_m[:, 1]) <= VERTEX_TOLERANCE_M
        for boundary in (bounds.surface, *bounds.interfaces)
    ):
        return False
    positions_m = np.arange(start_m - _PROBE_STEP_M, end_m + 2 * _PROBE_STEP_M, _PROBE_STEP_M)

    first = ground.column(float(positions_m[0]))
    return all(
        _same_column(ground.column(float(position_m)), first) for position_m in positions_m[1:]
    )


def _one_column(ground: ModeledGround) -> ModeledGround:
    """What the run of `ground`, one column all along the line (unchanged), meshes: its column,
    whose layers the mesh follows, or a drawing itself, the mesh following its lines and reading a
    soil at each of its points (its column holds a soil as thin layers)."""
    return ground if isinstance(ground, DrawnGround) else ground.column(0.0)


def _same_column(one: VelocityModel, other: VelocityModel) -> bool:
    """Whether columns `one` and `other` are one: their layers of the same materials, as thick
    and their ground as high within POSITION_MARGIN_M."""
    return (
        _materials(one) == _materials(other)
        and bool(
            np.isclose(
                one.thicknesses_m, other.thicknesses_m, rtol=0.0, atol=POSITION_MARGIN_M
            ).all()
        )
        and abs(one.position.z_m - other.position.z_m) <= POSITION_MARGIN_M
    )


def _materials(column: VelocityModel) -> _Materials:
    """`column`'s layers' materials, as a value to compare."""
    return (
        tuple(column.shear_velocities_m_per_s.tolist()),
        tuple(column.compressional_velocities_m_per_s.tolist()),
        None if column.densities_kg_per_m3 is None else tuple(column.densities_kg_per_m3.tolist()),
    )


def derivative(traces: np.ndarray, order: int, sampling_frequency_hz: float) -> np.ndarray:
    """`traces` (receivers, samples at `sampling_frequency_hz`) differentiated `order` times in
    time, as a periodic record: their spectrum times (i2πf)^order; the traces themselves where order
    is 0."""
    if order == 0:
        return traces
    sample_count = traces.shape[1]
    frequencies_hz = np.fft.rfftfreq(sample_count, 1 / sampling_frequency_hz)
    spectrum = np.fft.rfft(traces, axis=1) * (2j * np.pi * frequencies_hz) ** order
    return np.fft.irfft(spectrum, sample_count, axis=1)


def _taper_duration(kept_duration_s: float, sampling_frequency_hz: float) -> float:
    """How long (s) a run's waves are tapered out over after the first `kept_duration_s` of it:
    TAPER_FRACTION of that, or MIN_TAPER_SAMPLE_COUNT of the record's samples if more, so that
    the record resolves the taper (its derivative and its delay would ring round a sharper
    one)."""
    return max(TAPER_FRACTION * kept_duration_s, MIN_TAPER_SAMPLE_COUNT / sampling_frequency_hz)


def _taper(sample_count: int, kept_sample_count: float, taper_sample_count: float) -> np.ndarray:
    """1 up to sample `kept_sample_count`, a half cosine down to 0 over the `taper_sample_count`
    samples after it, 0 then."""
    fractions = np.clip(
        (np.arange(sample_count) - kept_sample_count) / max(taper_sample_count, 1.0), 0.0, 1.0
    )
    return 0.5 * (1 + np.cos(np.pi * fractions))


def _delayed(
    traces: np.ndarray, delay_s: float, sample_count: int, sampling_frequency_hz: float
) -> np.ndarray:
    """`traces` (receivers, samples from its start) delayed by `delay_s` (s; below 0, advanced) into
    a record of sample_count samples: its spectrum shifted, nothing before its start, what is
    advanced before the record's start dropped, cut at the record's end; not shifted for a delay
    within time_margin_s of none."""
    record = np.zeros((traces.shape[0], sample_count))
    if abs(delay_s) <= time_margin_s(sampling_frequency_hz):
        kept_count = min(sample_count, traces.shape[1])
        record[:, :kept_count] = traces[:, :kept_count]
        return record
    # what is shifted past either end lands there
    room_count = math.ceil(abs(delay_s) * sampling_frequency_hz) + 1
    padded_sample_count = traces.shape[1] + room_count
    frequencies_hz = np.fft.rfftfreq(padded_sample_count, 1 / sampling_frequency_hz)
    spectrum = np.fft.rfft(traces, padded_sample_count, axis=1) * np.exp(
        -2j * np.pi * frequencies_hz * delay_s
    )
    shifted = np.fft.irfft(spectrum, padded_sample_count, axis=1)
    if delay_s > 0:
        shifted[:, : room_count - 1] = 0.0  # before its start
    else:
        shifted[:, traces.shape[1] + 1 :] = 0.0  # advanced before the record's start, wrapped round
    kept_count = min(sample_count, padded_sample_count)
    record[:, :kept_count] = shifted[:, :kept_count]
    return record
