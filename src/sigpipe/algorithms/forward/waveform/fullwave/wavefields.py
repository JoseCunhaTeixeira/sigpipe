"""A shot's waves over the section, frame by frame, from the dumps of the run that models its record
(runs.Frames; shots.synthesize_shots and shots.shot_run_waves): SPECFEM2D's points' motion read
onto a regular grid over the run's section, from its shot (run_wavefield, gridded), and a shot's
waves its run's at its place and time (shot_waves).

- The grid holds as many points as the dumps over the section they span, its spacing the same
  along and down, its rows from the surface's top to the mesh's bottom; its values linear in the
  points' Delaunay triangles (exact at each point), NaN above the surface.
- A folded run (shots: a ground the same all along, one run for its shots, its stations on one
  side) holds the shot's one side, the other its mirror, its motion turned as the source's waves
  mirror (MIRROR_SIGNS: a vertical force's or an explosion's horizontal motion turned over, a
  horizontal force's vertical one).
- The vertical motion is downward positive, as the records' (SPECFEM2D's z points up); the
  horizontal one along the profile, toward its increasing positions.
- A run's frames are at their times from its start ((their step - 1) time steps from the
  wavelet's onset); a shot's, in its record, those plus the shot's time there less the wavelet's
  lead, as its records are delayed (shots)."""

import numpy as np
from scipy.spatial import Delaunay

from sigpipe.objects.forward.modeling import MIRROR_SIGNS, SourceType
from sigpipe.objects.forward.wavefield import Wavefield
from sigpipe.objects.forward.wavelet import Wavelet
from sigpipe.objects.records.stream import MotionQuantity

# How far (m) above the surface a point of the grid may lie and still be read: SPECFEM2D writes
# its points in single precision.
_SURFACE_TOLERANCE_M = 1e-4


def run_wavefield(
    points_m: np.ndarray,
    frames: np.ndarray,
    surface_points_m: np.ndarray,
    times_s: np.ndarray,
    *,
    folded: bool,
    source_type: SourceType,
    quantity: MotionQuantity,
) -> Wavefield:
    """A run's dumps, its `points_m` (n, 2: r or x from the shot, and z; m) and their motion
    `frames` (frames, n, 2: along r or x, and along z, up), on a regular grid over its section, its
    positions from the shot, its frames at `times_s`, the mesh's surface `surface_points_m` (r or x
    increasing, and z), of the motion `quantity` its dumps hold: a `folded` run's side joined to its
    mirror, as `source_type`'s waves mirror (the module says how)."""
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
        vertical_sign, horizontal_sign = MIRROR_SIGNS[source_type]
        mirrored = across_m < 0
        vertical[..., mirrored] *= vertical_sign
        horizontal[..., mirrored] *= horizontal_sign
    return Wavefield(
        positions_m=across_m,
        elevations_m=elevations_m,
        times_s=times_s,
        vertical_amplitudes=vertical,
        horizontal_amplitudes=horizontal,
        quantity=quantity,
    )


def shot_waves(
    run_waves: Wavefield, shot_position_m: float, shot_time_s: float, wavelet: Wavelet
) -> Wavefield:
    """The waves of the shot at `shot_position_m` (m along the profile) and `shot_time_s` (s in its
    record) from its run's (run_wavefield's: from its shot, at their times from the run's start,
    `wavelet`'s onset): along the profile from the shot's position, at their times in its record
    (the module says how)."""
    return run_waves.replace(
        positions_m=run_waves.positions_m + shot_position_m,
        times_s=run_waves.times_s + shot_time_s - wavelet.lead_time_s,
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
