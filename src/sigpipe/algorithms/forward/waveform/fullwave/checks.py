"""A drawing's grid and a shot's mesh checked, what each found and whether it holds what
SPECFEM2D's validation held (docs/specfem2d.md): the mesh of the run that makes a shot, as the
runs mesh it (shots.shot_runs), and its points per wavelength, the shapes of its elements, what the
run costs (its elements, its C-PML's apart, its time step, its steps: run_cost_s) and its absorbing
layers; and what the line costs (in plane strain meshed either way, free-form or in rows), held
under LONG_LINE_S."""

from collections.abc import Sequence
from typing import Literal

import numpy as np

from sigpipe.algorithms.forward.waveform.fullwave.mesh import (
    GLL_POINT_COUNT,
    MIN_ELEMENT_QUALITY,
    STABLE_FRACTION,
    element_qualities,
)
from sigpipe.algorithms.forward.waveform.fullwave.runs import pml_damping, steps_per_sample
from sigpipe.algorithms.forward.waveform.fullwave.shots import run_duration, run_mesh, shot_runs
from sigpipe.algorithms.grounds.drawing.picture import empty_cells
from sigpipe.objects.forward.checks import Check
from sigpipe.objects.forward.mesh import Mesh
from sigpipe.objects.forward.modeling import (
    PML_ELEMENT_COUNT,
    POINTS_PER_WAVELENGTH,
    Meshing,
    Specfem2D,
)
from sigpipe.objects.forward.wavelet import Wavelet
from sigpipe.objects.grounds.drawing import Drawing, ModeledGround

# What a run costs on one core (s), an element and a time step, elastic or with attenuation (its
# standard linear solids' memory variables): a plain element's, then a C-PML element's, which
# updates memory variables of its own too (docs/specfem2d.md, measured).
ELEMENT_STEP_COSTS_S: dict[Literal["elastic", "viscoelastic"], tuple[float, float]] = {
    "elastic": (0.55e-6, 1.9e-6),
    "viscoelastic": (0.95e-6, 6.0e-6),
}
# A line that runs longer than this on one core (s) is told so (line_cost_check): an hour.
LONG_LINE_S = 3_600.0
# Each meshing as the checks name it.
_MESHINGS: dict[Meshing, str] = {"free": "free-form", "rows": "in rows"}


def shot_mesh(
    ground: ModeledGround,
    source_positions_m: Sequence[float],
    source_depths_m: Sequence[float],
    receiver_positions_m: Sequence[float],
    receiver_depths_m: Sequence[float],
    wavelet: Wavelet,
    settings: Specfem2D,
    shot_index: int,
) -> Mesh:
    """The mesh of the run that makes shot `shot_index` (from 0) of the shots at
    `source_positions_m` (m along `ground`) and `source_depths_m` (m below its surface there) read
    at `receiver_positions_m` and `receiver_depths_m`, as the runs mesh it (shots.shot_runs: on a
    ground that is one column, one mesh serves all the shots at a depth, as far as the
    farthest)."""
    plans, run_rows = shot_runs(
        ground,
        source_positions_m,
        source_depths_m,
        np.asarray(receiver_positions_m),
        np.asarray(receiver_depths_m),
        settings,
    )
    return run_mesh(plans[run_rows[shot_index][0]], wavelet, settings)


def grid_check(drawing: Drawing, cells: np.ndarray) -> Check:
    """Whether every cell of the drawing's grid under its surface (`cells`, picture.painted's)
    holds ground: a shape, a layer or the background."""
    empty = empty_cells(drawing, cells)
    found = "Every cell under the surface has ground." if empty is None else empty
    return Check(name="grid", found=found, holds=empty is None)


def mesh_checks(
    mesh: Mesh,
    wavelet: Wavelet,
    quality_factor: float | None,
    settings: Specfem2D,
    sampling_frequency_hz: float,
    duration_s: float,
) -> tuple[Check, Check, Check, Check]:
    """The checks of a shot's `mesh` run by `settings` for records `duration_s` (s) long at
    `sampling_frequency_hz`, with the line's `quality_factor` (None: elastic):

    - the points per S wavelength at the wavelet's highest frequency, the least of the
      elements', (GLL_POINT_COUNT - 1)·Vs/(highest_frequency·length), its length the longest
      edge of the element: POINTS_PER_WAVELENGTH at least;
    - the elements' shapes: none folded or degenerate, none with a corner of a quality under
      MIN_ELEMENT_QUALITY (mesh.element_qualities), a sentence for each problem found;
    - what the run costs, in one sentence: its elements, its time step (at or under the mesh's
      stable one), the steps the run takes (run_duration: the wavelet's lead, the record and the
      taper) and what they cost (run_cost_s);
    - the absorbing layers, PML_ELEMENT_COUNT elements thick at least: their thickness beside and
      below, and how C-PML damps and stretches them, or the plain elements Stacey's condition lies
      past; free edges hold, said so."""
    highest_frequency_hz = wavelet.highest_frequency_hz
    least = _points_per_wavelength(mesh, highest_frequency_hz)
    points = Check(
        name="points per wavelength",
        found=(
            f"{least:.2f} points per S wavelength at {highest_frequency_hz:.3g} Hz in the worst "
            f"element ({POINTS_PER_WAVELENGTH:g} validated)"
        ),
        holds=least >= POINTS_PER_WAVELENGTH * (1 - 1e-9),
    )
    qualities = element_qualities(mesh)
    folded, skewed = int((qualities <= 0).sum()), int((qualities < MIN_ELEMENT_QUALITY).sum())
    problems = [
        *([f"{folded} elements are folded or degenerate"] if folded else []),
        *(
            [
                (
                    f"{skewed - folded} elements have a corner with a quality under "
                    f"{MIN_ELEMENT_QUALITY:g}"
                )
            ]
            if skewed > folded
            else []
        ),
    ]
    drawing = Check(
        name="element shapes",
        found=(
            ". ".join(problems) + f". The least quality is {qualities.min():.3g}."
            if problems
            else (
                f"No element is folded or skewed under {MIN_ELEMENT_QUALITY:g}. The least quality "
                f"is {qualities.min():.2g}, the median {np.median(qualities):.2g}."
            )
        ),
        holds=not problems,
    )
    try:
        steps_in_sample, step_count, run_s = _run_steps(
            mesh, wavelet, settings, sampling_frequency_hz, duration_s
        )
    except ValueError as error:
        cost = Check(name="run cost", found=str(error), holds=False)
    else:
        cost_s = run_cost_s(mesh, step_count, quality_factor, settings)
        cost = Check(
            name="run cost",
            found=(
                f"{len(mesh.element_nodes):_} elements. The time step is "
                f"{1 / (sampling_frequency_hz * steps_in_sample):.3g} s, and the mesh's stable "
                f"time step is {mesh.max_time_step_s:.3g} s ({STABLE_FRACTION:g} of the critical "
                f"one). {step_count:_} steps cover the run's {run_s:.3g} s, the record's "
                f"{duration_s:.3g} s plus the wavelet's lead and the taper. About "
                f"{_duration_text(cost_s)} on one core."
            ),
            holds=True,
        )
    return points, drawing, cost, _absorbing_check(mesh, settings)


def _absorbing_check(mesh: Mesh, settings: Specfem2D) -> Check:
    """The check of how `mesh`'s sides and bottom absorb under `settings` (mesh_checks')."""
    if settings.absorbing_boundary == "none":
        return Check(
            name="absorbing layers",
            found="Free edges. Waves reflect off the domain's sides and bottom.",
            holds=True,
        )
    beside_m, below_m = _pml_thickness_m(mesh)
    thickness = (
        f"{settings.pml_element_count} elements thick ({PML_ELEMENT_COUNT} validated), "
        f"{beside_m:.3g} m at the sides and {below_m:.3g} m at the bottom"
    )
    found = (
        f"C-PML {thickness}. Its damping is {pml_damping(mesh, settings):.3g} times less than "
        f"SPECFEM2D's. Its stretch goes up to {settings.max_pml_stretching:g}."
        if settings.absorbing_boundary == "c-pml"
        else (
            "Stacey's condition at the domain's edges, beyond a margin of plain elements. The "
            f"margin is {thickness}."
        )
    )
    return Check(
        name="absorbing layers", found=found, holds=settings.pml_element_count >= PML_ELEMENT_COUNT
    )


def line_cost_check(
    mesh: Mesh,
    ground: ModeledGround,
    source_positions_m: Sequence[float],
    source_depths_m: Sequence[float],
    receiver_positions_m: Sequence[float],
    receiver_depths_m: Sequence[float],
    wavelet: Wavelet,
    quality_factor: float | None,
    settings: Specfem2D,
    sampling_frequency_hz: float,
    duration_s: float,
    shot_index: int,
) -> Check:
    """What the line of shot_mesh's arguments costs on one core for records `duration_s` (s) long at
    `sampling_frequency_hz`, with its `quality_factor` (None: elastic): its runs (shots.shot_runs)
    each as long as that of shot `shot_index`, whose `mesh` is the one the settings make
    (shot_mesh's), and in plane strain as long as it would be meshed the other way
    (Specfem2D.meshing), or why that way does not mesh this ground (an axisymmetric run is meshed
    free-form alone). It holds where the settings' line runs under LONG_LINE_S."""
    plans, run_rows = shot_runs(
        ground,
        source_positions_m,
        source_depths_m,
        np.asarray(receiver_positions_m),
        np.asarray(receiver_depths_m),
        settings,
    )
    count = len(plans)
    try:
        cost_s = count * _run_cost_s(
            mesh, wavelet, quality_factor, settings, sampling_frequency_hz, duration_s
        )
    except ValueError as error:
        return Check(name="line cost", found=str(error), holds=False)
    found = (
        f"About {_duration_text(cost_s)} on one core, meshed {_MESHINGS[settings.meshing]}. The "
        f"line takes {count} run{'s' if count > 1 else ''} as long as this shot's."
    )
    if settings.geometry == "plane_strain":
        other = settings.replace(meshing="rows" if settings.meshing == "free" else "free")
        try:
            other_mesh = run_mesh(plans[run_rows[shot_index][0]], wavelet, other)
            other_s = count * _run_cost_s(
                other_mesh, wavelet, quality_factor, other, sampling_frequency_hz, duration_s
            )
        except ValueError, ImportError:
            found += f" It cannot be meshed {_MESHINGS[other.meshing]}."
        else:
            found += f" Meshed {_MESHINGS[other.meshing]}, about {_duration_text(other_s)}."
    return Check(name="line cost", found=found, holds=cost_s <= LONG_LINE_S)


def run_cost_s(
    mesh: Mesh, step_count: int, quality_factor: float | None, settings: Specfem2D
) -> float:
    """What `step_count` time steps of the run of `mesh` by `settings` cost on one core (s), elastic
    where `quality_factor` is None, else with attenuation (ELEMENT_STEP_COSTS_S): its plain
    elements, and those of its absorbing layers (mesh.pml_regions) at a C-PML element's cost under
    the settings' C-PML; under Stacey's condition or with free edges, the layers are plain
    elements."""
    plain_s, pml_s = ELEMENT_STEP_COSTS_S["elastic" if quality_factor is None else "viscoelastic"]
    elements = len(mesh.element_nodes)
    layers = len(mesh.pml_regions) if settings.absorbing_boundary == "c-pml" else 0
    return step_count * ((elements - layers) * plain_s + layers * pml_s)


def _run_steps(
    mesh: Mesh,
    wavelet: Wavelet,
    settings: Specfem2D,
    sampling_frequency_hz: float,
    duration_s: float,
) -> tuple[int, int, float]:
    """The time steps in a sample of the run of `mesh`, the steps it takes and how long it runs
    (s: run_duration) for records `duration_s` (s) long at `sampling_frequency_hz`. ValueError
    where the settings' time step is above the mesh's stable one (steps_per_sample)."""
    steps_in_sample = steps_per_sample(mesh, sampling_frequency_hz, settings)
    run_s = run_duration(wavelet, duration_s, sampling_frequency_hz)
    return steps_in_sample, round(run_s * sampling_frequency_hz) * steps_in_sample, run_s


def _run_cost_s(
    mesh: Mesh,
    wavelet: Wavelet,
    quality_factor: float | None,
    settings: Specfem2D,
    sampling_frequency_hz: float,
    duration_s: float,
) -> float:
    """What the run of `mesh` costs on one core (s): run_cost_s of the steps it takes
    (_run_steps)."""
    step_count = _run_steps(mesh, wavelet, settings, sampling_frequency_hz, duration_s)[1]
    return run_cost_s(mesh, step_count, quality_factor, settings)


def _points_per_wavelength(mesh: Mesh, frequency_hz: float) -> float:
    """The least points per S wavelength at `frequency_hz` of `mesh`'s elements (mesh_checks)."""
    corners_m = mesh.node_positions_m[mesh.element_nodes]
    longest_m = np.linalg.norm(corners_m - np.roll(corners_m, -1, axis=1), axis=2).max(axis=1)
    shear_velocities_m_per_s = mesh.shear_velocities_m_per_s.min(axis=(1, 2))
    return float(
        ((GLL_POINT_COUNT - 1) * shear_velocities_m_per_s / (frequency_hz * longest_m)).min()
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
    """`duration_s` as a person reads a run's length: in s, min or h, two figures under ten and
    whole past it."""
    value, unit = (
        (duration_s, "s")
        if duration_s < 90
        else (duration_s / 60, "min")
        if duration_s < 90 * 60
        else (duration_s / 3_600, "h")
    )
    return f"{value:.2g} {unit}" if value < 10 else f"{value:.0f} {unit}"
