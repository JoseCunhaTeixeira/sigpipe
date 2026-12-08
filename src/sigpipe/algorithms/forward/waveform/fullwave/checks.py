"""A drawing's grid and a shot's mesh checked, what each found and whether it holds what
SPECFEM2D's validation held (docs/specfem2d.md): the mesh of the run that makes a shot, as the
runs mesh it (shots.shot_runs), and its points per wavelength, its time step and its absorbing
layers; a drawing's checks in one call (drawing_checks)."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from sigpipe.algorithms.forward.waveform.fullwave.mesh import COURANT_NUMBER, GLL_POINT_COUNT, Mesh
from sigpipe.algorithms.forward.waveform.fullwave.runs import pml_damping, steps_per_sample
from sigpipe.algorithms.forward.waveform.fullwave.shots import run_mesh, shot_runs
from sigpipe.algorithms.grounds.drawing import (
    background_cells,
    cells_grid,
    empty_cells,
    painted,
)
from sigpipe.objects.forward.checks import Check
from sigpipe.objects.forward.modeling import PML_ELEMENT_COUNT, POINTS_PER_WAVELENGTH, Specfem2D
from sigpipe.objects.forward.wavelet import Wavelet
from sigpipe.objects.grounds.drawing import Shapes
from sigpipe.objects.grounds.ground import AnyGround

# What a run costs on one core (s), an element and a time step (docs/specfem2d.md).
ELEMENT_STEP_COST_S = 3e-6


def drawing_checks(
    shapes: Shapes,
    folder: Path,
    source_positions_m: Sequence[float],
    receiver_positions_m: Sequence[float],
    wavelet: Wavelet,
    settings: Specfem2D,
    shot_index: int,
    sampling_frequency_hz: float,
    duration_s: float,
) -> list[Check]:
    """The checks of the drawing `shapes` (its background's file read in `folder` where its path
    is relative) as the ground of a line: the grid's (grid_check) and, where it holds, those of
    the mesh of shot `shot_index` (from 0) of the shots at `source_positions_m` read at
    `receiver_positions_m`, run by `settings` for records `duration_s` (s) long at
    `sampling_frequency_hz` (shot_mesh, mesh_checks). ValueError where the drawing's cells cannot
    be painted (drawing.painted, background_cells)."""
    cells = painted(shapes, background_cells(shapes, folder))
    grid = grid_check(shapes, cells)
    if not grid.holds:
        return [grid]
    mesh = shot_mesh(
        cells_grid(shapes, cells),
        source_positions_m,
        receiver_positions_m,
        wavelet,
        settings,
        shot_index,
    )
    return [grid, *mesh_checks(mesh, wavelet, settings, sampling_frequency_hz, duration_s)]


def shot_mesh(
    ground: AnyGround,
    source_positions_m: Sequence[float],
    receiver_positions_m: Sequence[float],
    wavelet: Wavelet,
    settings: Specfem2D,
    shot_index: int,
) -> Mesh:
    """The mesh of the run that makes shot `shot_index` (from 0) of the shots at
    `source_positions_m` (m along `ground`) read at `receiver_positions_m`, as the runs mesh it
    (shots.shot_runs: on a ground that is one column, one mesh serves all the shots, as far as the
    farthest)."""
    plans, run_rows = shot_runs(
        ground, source_positions_m, np.asarray(receiver_positions_m), settings
    )
    column_at, run_stations_m = plans[run_rows[shot_index][0]]
    return run_mesh(column_at, run_stations_m, wavelet, settings)


def grid_check(shapes: Shapes, cells: np.ndarray) -> Check:
    """Whether every cell of the drawing's grid (`cells`, drawing.painted's) holds a region or
    the background."""
    empty = empty_cells(shapes, cells)
    found = "every cell holds a region or the background" if empty is None else empty
    return Check(name="grid", found=found, holds=empty is None)


def mesh_checks(
    mesh: Mesh,
    wavelet: Wavelet,
    settings: Specfem2D,
    sampling_frequency_hz: float,
    duration_s: float,
) -> tuple[Check, Check, Check]:
    """The checks of a shot's `mesh` run by `settings` for records `duration_s` (s) long at
    `sampling_frequency_hz`:

    - the points per S wavelength at the wavelet's highest frequency, the least of the
      elements', (GLL_POINT_COUNT - 1)·Vs/(highest_frequency·size), its size the most an edge of
      it spans across or down: POINTS_PER_WAVELENGTH at least;
    - the run's time step, at or under the mesh's stable one, with the steps the record takes
      at most and what they cost (ELEMENT_STEP_COST_S an element and step);
    - the absorbing layers, PML_ELEMENT_COUNT elements thick at least: their thickness beside and
      below, and how they are damped and stretched."""
    highest_frequency_hz = wavelet.highest_frequency_hz
    least = _points_per_wavelength(mesh, highest_frequency_hz)
    points = Check(
        name="points per wavelength",
        found=f"{least:.2f} points per S wavelength at {highest_frequency_hz:.3g} Hz, the "
        f"least of the elements ({POINTS_PER_WAVELENGTH:g} validated)",
        holds=least >= POINTS_PER_WAVELENGTH * (1 - 1e-9),
    )
    try:
        steps_in_sample = steps_per_sample(mesh, sampling_frequency_hz, settings)
    except ValueError as error:
        step = Check(name="time step", found=str(error), holds=False)
    else:
        sample_count = round(duration_s * sampling_frequency_hz)
        cost_s = len(mesh.element_nodes) * steps_in_sample * sample_count * ELEMENT_STEP_COST_S
        step = Check(
            name="time step",
            found=f"{1 / (sampling_frequency_hz * steps_in_sample):.3g} s, the mesh's stable one "
            f"{mesh.max_time_step_s:.3g} s (Courant {COURANT_NUMBER:g}); "
            f"{sample_count * steps_in_sample:_} steps at most, about {_duration_text(cost_s)} on "
            "one core",
            holds=True,
        )
    beside_m, below_m = _pml_thickness_m(mesh)
    damping = pml_damping(mesh, settings)
    layers = Check(
        name="absorbing layers",
        found=f"C-PML {settings.pml_element_count} elements thick ({PML_ELEMENT_COUNT} validated): "
        f"{beside_m:.3g} m beside, {below_m:.3g} m below; damped {damping:.3g} times less than "
        f"SPECFEM2D damps it, stretched up to {settings.max_pml_stretching:g}",
        holds=settings.pml_element_count >= PML_ELEMENT_COUNT,
    )
    return points, step, layers


def _points_per_wavelength(mesh: Mesh, frequency_hz: float) -> float:
    """The least points per S wavelength at `frequency_hz` of `mesh`'s elements (mesh_checks)."""
    corners_m = mesh.node_positions_m[mesh.element_nodes]
    sizes_m = np.abs(corners_m - np.roll(corners_m, -1, axis=1)).max(axis=(1, 2))
    shear_velocities_m_per_s = mesh.shear_velocities_m_per_s.min(axis=(1, 2))
    return float(
        ((GLL_POINT_COUNT - 1) * shear_velocities_m_per_s / (frequency_hz * sizes_m)).min()
    )


def _pml_thickness_m(mesh: Mesh) -> tuple[float, float]:
    """How thick (m) `mesh`'s C-PML is beside the ground (the thinner side of a section) and
    below it."""
    corners_m = mesh.node_positions_m[mesh.element_nodes[mesh.pml_regions[:, 0]]]
    region = mesh.pml_regions[:, 1]
    r_m, z_m = mesh.node_positions_m[:, 0], mesh.node_positions_m[:, 1]
    across_m = corners_m[np.isin(region, (1, 3))][..., 0]
    right_m, left_m = across_m[across_m.mean(axis=1) > 0], across_m[across_m.mean(axis=1) < 0]
    beside_m = [float(r_m.max() - right_m.min())]
    if left_m.size:
        beside_m.append(float(left_m.max() - r_m.min()))
    below_m = corners_m[np.isin(region, (2, 3))][..., 1]
    return min(beside_m), float(below_m.max() - z_m.min())


def _duration_text(duration_s: float) -> str:
    """`duration_s` as a person reads a run's length."""
    if duration_s < 90:
        return f"{duration_s:.2g} s"
    if duration_s < 90 * 60:
        return f"{duration_s / 60:.2g} min"
    return f"{duration_s / 3_600:.2g} h"
