"""A shot's waves over the section, frame by frame, with its record (shot_wavefield; of a line's
acquisitions, full_wave_wavefield): the run that makes its records (shots.shot_runs) dumping its
wavefield frame_count times (runs.Frames, runs.simulate_frames), SPECFEM2D's points' motion read
onto a regular grid over the run's section (run_wavefield, gridded), its seismograms made the
shot's record as the line's are (shots.shot_record).

- The grid holds as many points as the dumps over the section they span, its spacing the same
  along and down, its rows from the surface's top to the mesh's bottom; its values linear in the
  points' Delaunay triangles (exact at each point), NaN above the surface.
- A folded run (shots: a ground the same all along, one run for its shots, its stations on one
  side) holds the shot's one side, the other its mirror, its motion turned as the source's waves
  mirror (shots.mirror_signs: a vertical force's or an explosion's horizontal motion turned over,
  a horizontal force's vertical one).
- The vertical motion is downward positive, as the records' (SPECFEM2D's z points up); the
  horizontal one along the line, toward its increasing positions.
- A frame's time in the record is its time from the run's start ((its step - 1) time steps), plus
  the shot's time in its record less the wavelet's lead, as its records are delayed (shots)."""

import threading
from collections.abc import Sequence

import numpy as np
from scipy.spatial import Delaunay

from sigpipe.algorithms.forward.waveform.fullwave.runs import Frames, prepare, simulate_frames
from sigpipe.algorithms.forward.waveform.fullwave.shots import (
    mirror_signs,
    recorded,
    run_duration,
    run_mesh,
    shot_places,
    shot_record,
    shot_runs,
    shot_stream,
)
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.forward.modeling import SourceType, Specfem2D
from sigpipe.objects.forward.wavefield import Wavefield
from sigpipe.objects.forward.wavelet import AnyWavelet, Wavelet
from sigpipe.objects.grounds.drawing import ModeledGround
from sigpipe.objects.records.stream import MotionQuantity, Stream

# How far (m) above the surface a point of the grid may lie and still be read: SPECFEM2D writes
# its points in single precision.
_SURFACE_TOLERANCE_M = 1e-4


def full_wave_wavefield(
    acquisitions: Sequence[LinearAcquisition],
    shot_index: int,
    frame_count: int,
    ground: ModeledGround,
    sampling_frequency_hz: float,
    duration_s: float,
    wavelet: AnyWavelet,
    quality_factor: float | None,
    settings: Specfem2D,
    shot_times_s: tuple[float, ...],
    quantity: MotionQuantity,
    stop: threading.Event | None = None,
) -> tuple[Wavefield, Stream]:
    """The waves of the shot of `acquisitions`' acquisition `shot_index` (from 0) over the section,
    `frame_count` frames of the records' `quantity` at their times in its record, and its record,
    as shots.full_wave_shots makes it of the other arguments (shot_wavefield). `stop`, once set,
    ends it (sigpipe.running.tasks.Stopped)."""
    if len(shot_times_s) != len(acquisitions):
        raise ValueError(f"{len(shot_times_s)} shot times for {len(acquisitions)} acquisitions")
    places = shot_places(ground, acquisitions)
    waves, traces = shot_wavefield(
        ground,
        *places,
        sampling_frequency_hz,
        duration_s,
        wavelet,
        quality_factor,
        shot_times_s,
        settings,
        shot_index,
        quantity=quantity,
        frame_count=frame_count,
        stop=stop,
    )
    return waves, shot_stream(
        traces,
        acquisitions[shot_index],
        places[1][shot_index],
        places[3],
        sampling_frequency_hz,
        quantity,
    )


def shot_wavefield(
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
    shot_index: int,
    *,
    quantity: MotionQuantity,
    frame_count: int,
    stop: threading.Event | None = None,
) -> tuple[Wavefield, np.ndarray]:
    """The waves of shot `shot_index` (from 0) of the shots synthesize_shots makes of the same
    arguments, `frame_count` frames of its record's `quantity` over the section, and its record
    (the receivers that record it, samples), as synthesize_shots makes it: the run that makes its
    record, dumping its wavefield (the module says how). ValueError for a shot the shots do not
    hold, and synthesize_shots' and runs.prepare's; `stop`, once set, ends the run: Stopped."""
    if not 0 <= shot_index < len(source_positions_m):
        raise ValueError(
            f"shot_index must be one of the {len(source_positions_m)} shots' (from 0), got "
            f"{shot_index}"
        )
    if len(shot_times_s) != len(source_positions_m):
        raise ValueError(f"{len(shot_times_s)} shot times for {len(source_positions_m)} shots")
    plans, run_rows = shot_runs(
        ground,
        source_positions_m,
        source_depths_m,
        receiver_positions_m,
        receiver_depths_m,
        settings,
    )
    run_index, rows = run_rows[shot_index]
    plan = plans[run_index]
    mesh = run_mesh(plan, wavelet, settings)
    run = prepare(
        mesh,
        plan.source_depth_m,
        plan.station_positions_m,
        plan.station_depths_m,
        wavelet,
        quality_factor,
        sampling_frequency_hz,
        run_duration(wavelet, duration_s, sampling_frequency_hz),
        settings,
        Frames(frame_count=frame_count, quantity=quantity),
    )
    points_m, frames, seismograms = simulate_frames(run, stop)
    steps = np.asarray(run.frame_steps)
    shot_position_m, shot_depth_m, shot_time_s = (
        float(source_positions_m[shot_index]),
        float(source_depths_m[shot_index]),
        float(shot_times_s[shot_index]),
    )
    receiver_positions_m = np.asarray(receiver_positions_m)
    waves = run_wavefield(
        points_m,
        frames,
        mesh.surface_points_m,
        (steps - 1) * run.time_step_s + shot_time_s - wavelet.lead_time_s,
        shot_position_m,
        folded=plan.folded,
        source_type=settings.source_type,
        quantity=quantity,
    )
    return waves, shot_record(
        seismograms[rows],
        plan.folded,
        shot_position_m,
        receiver_positions_m[
            recorded(shot_position_m, shot_depth_m, receiver_positions_m, receiver_depths_m)
        ],
        shot_time_s,
        sampling_frequency_hz,
        duration_s,
        wavelet,
        settings.source_type,
        quantity,
    )


def run_wavefield(
    points_m: np.ndarray,
    frames: np.ndarray,
    surface_points_m: np.ndarray,
    times_s: np.ndarray,
    shot_position_m: float,
    *,
    folded: bool,
    source_type: SourceType,
    quantity: MotionQuantity,
) -> Wavefield:
    """A run's dumps, its `points_m` (n, 2: r or x from the shot, and z; m) and their motion
    `frames` (frames, n, 2: along r or x, and along z, up), on a regular grid over its section
    placed at `shot_position_m` along the line, its frames at `times_s` in the record, the mesh's
    surface `surface_points_m` (r or x increasing, and z), of the motion `quantity` its dumps
    hold: a `folded` run's side joined to its mirror, as `source_type`'s waves mirror (the module
    says how)."""
    left_m, right_m = float(points_m[:, 0].min()), float(points_m[:, 0].max())
    bottom_m, top_m = float(points_m[:, 1].min()), float(points_m[:, 1].max())
    spacing_m = float(np.sqrt((right_m - left_m) * (top_m - bottom_m) / len(points_m)))
    start_m = 0.0 if folded else left_m
    across_m = np.linspace(start_m, right_m, round((right_m - start_m) / spacing_m) + 1)
    if folded:
        across_m = np.concatenate((-across_m[:0:-1], across_m))  # the mirror on the left
    elevations_m = np.linspace(top_m, bottom_m, round((top_m - bottom_m) / spacing_m) + 1)
    motions = gridded(
        points_m, frames, np.abs(across_m) if folded else across_m, elevations_m, surface_points_m
    )
    vertical, horizontal = -motions[..., 1], motions[..., 0]
    if folded:
        vertical_sign, horizontal_sign = mirror_signs(source_type)
        mirrored = across_m < 0
        vertical[..., mirrored] *= vertical_sign
        horizontal[..., mirrored] *= horizontal_sign
    return Wavefield(
        positions_m=shot_position_m + across_m,
        elevations_m=elevations_m,
        times_s=times_s,
        vertical_amplitudes=vertical,
        horizontal_amplitudes=horizontal,
        quantity=quantity,
    )


def gridded(
    points_m: np.ndarray,
    frames: np.ndarray,
    positions_m: np.ndarray,
    elevations_m: np.ndarray,
    surface_points_m: np.ndarray,
) -> np.ndarray:
    """`frames` (frames, n, components) of the points `points_m` (n, 2: x and z; m) on the grid
    of `positions_m` (its columns' x) and `elevations_m` (its rows' z): (frames, rows, columns,
    components; float32), linear in the points' Delaunay triangles (exact at each point), NaN
    above the surface `surface_points_m` (x increasing, and z) and outside the points."""
    columns_m, rows_m = np.meshgrid(positions_m, elevations_m)
    queried_m = np.column_stack((columns_m.ravel(), rows_m.ravel()))
    triangles = Delaunay(points_m)
    simplices = triangles.find_simplex(queried_m)
    surface_m = np.interp(queried_m[:, 0], surface_points_m[:, 0], surface_points_m[:, 1])
    inside = (simplices >= 0) & (queried_m[:, 1] <= surface_m + _SURFACE_TOLERANCE_M)
    transforms = triangles.transform[simplices[inside]]
    barycentric = np.einsum("nij,nj->ni", transforms[:, :2], queried_m[inside] - transforms[:, 2])
    weights = np.column_stack((barycentric, 1.0 - barycentric.sum(axis=1)))
    vertices = triangles.simplices[simplices[inside]]
    values = np.full((len(frames), len(queried_m), frames.shape[2]), np.nan, dtype=np.float32)
    for index, frame in enumerate(frames):
        values[index, inside] = np.einsum("nkc,nk->nc", frame[vertices], weights)
    return values.reshape(len(frames), len(elevations_m), len(positions_m), frames.shape[2])
