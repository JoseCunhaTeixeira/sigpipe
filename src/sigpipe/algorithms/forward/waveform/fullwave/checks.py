"""A profile's Check: a drawing's grid checked for ground under its surface (grid_check), the
profile's runs meshed as its modeling meshes them (shots.shot_runs, shots.meshed_runs) and checked
against what SPECFEM2D's validation held (docs/specfem2d.md: runs_checks), each check naming the
shots of the runs it fails in, then the modeling tried on the cores given (runs.time_runs) and told
against LONG_MODELING_S, with how much faster a run would be meshed the other way
(other_meshing_speedup): check_shots. And a shot's mesh, the one its run meshes (shot_mesh). The
texts say what was found in a person's words, what to change left to the program that shows them."""

import threading
import time
from collections.abc import Iterable, Sequence
from typing import Literal

import numpy as np

from sigpipe.algorithms.forward.waveform.fullwave.mesh import (
    GLL_POINT_COUNT,
    MIN_ELEMENT_QUALITY,
    element_qualities,
)
from sigpipe.algorithms.forward.waveform.fullwave.runs import (
    MAX_TRIAL_COUNT,
    Frames,
    check_cores,
    modeling_time,
    steps_per_sample,
    time_runs,
    time_step_stable,
)
from sigpipe.algorithms.forward.waveform.fullwave.shots import (
    meshed_runs,
    prepared_run,
    run_mesh,
    shot_runs,
)
from sigpipe.algorithms.grounds.drawing.picture import empty_cells
from sigpipe.objects.forward.checks import Check, ProfileCheck
from sigpipe.objects.forward.mesh import Mesh, MeshedRun, RunPlan
from sigpipe.objects.forward.modeling import (
    PML_ELEMENT_COUNT,
    POINTS_PER_WAVELENGTH,
    Meshing,
    ModelingTime,
    Specfem2D,
)
from sigpipe.objects.forward.wavelet import Wavelet
from sigpipe.objects.grounds.drawing import Drawing, ModeledGround
from sigpipe.objects.records.stream import MotionQuantity
from sigpipe.running.tasks import ProgressCallback

# What a run costs on one core (s), an element and a time step, elastic or with attenuation (its
# standard linear solids' memory variables): a plain element's, then a C-PML element's, which
# updates memory variables of its own too (docs/specfem2d.md, measured).
ELEMENT_STEP_COSTS_S: dict[Literal["elastic", "viscoelastic"], tuple[float, float]] = {
    "elastic": (0.55e-6, 1.9e-6),
    "viscoelastic": (0.95e-6, 6.0e-6),
}
# A modeling that lasts longer than this on the cores given (s) warns (modeling_time_check): an
# hour.
LONG_MODELING_S = 3_600.0
# The Time to model where the time step fails (check_shots): the runs would be unstable, their
# modeling not tried.
_UNTRIED_CHECK = Check(
    name="Time to model",
    found="Not measured: unstable runs are not tried.",
    verdict="warns",
    shot_indices=(),
)
# How many times faster the other meshing must run a run to be told (other_meshing_speedup).
FASTER_MESHING_RATIO = 1.1
# How far under POINTS_PER_WAVELENGTH a mesh still holds (relative): one made at exactly the
# points asked, but for float's last digits.
_RESOLUTION_MARGIN = 1e-9
# The most shots a check names (shots_text), more counted.
_NAMED_SHOT_COUNT = 4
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
    """The mesh of the run that models shot `shot_index` (from 0) of the shots at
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
    """The Ground check: whether every cell of the drawing's grid under its surface (`cells`,
    picture.painted's) holds ground, a shape, a layer or the background, the soils' velocities
    known (picture.empty_cells). Where one does not, the meshes are not made: they wait for it."""
    empty = empty_cells(drawing, cells)
    if empty is None:
        return _check("Ground", "The drawing has no gaps under the surface.", ())
    return Check(
        name="Ground",
        found=f"{empty} The meshes are checked once this is fixed.",
        verdict="fails",
        shot_indices=(),
    )


def check_shots(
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
    timed: bool,
    frame_count: int | None = None,
    workers: int = 1,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
) -> ProfileCheck:
    """The Check of the shots shots.synthesize_shots models from the same arguments: their runs
    meshed on the `workers` cores as it meshes them (meshed_runs) and checked (runs_checks); where
    `timed` and the time step holds, the runs prepared as it prepares them (their waves'
    `frame_count` frames where given), then their modeling tried (runs.time_runs): its time, the
    meshing and the preparing its preparing_s, checked (modeling_time_check) with the other
    meshing's speedup where it warns; where the time step fails, a Time to model saying it is not
    measured (the runs would be unstable). `on_progress(done, total)` told over the meshes (the
    trials yet to come counted at their most, MAX_TRIAL_COUNT, where timed), then the trials.
    `stop`, once set, ends it: Stopped. ValueError for fewer than one core, before any meshing."""
    check_cores(workers)
    plans, run_rows = shot_runs(
        ground,
        source_positions_m,
        source_depths_m,
        receiver_positions_m,
        receiver_depths_m,
        settings,
    )
    trial_count = MAX_TRIAL_COUNT if timed else 0

    def meshing(done: int, total: int) -> None:
        if on_progress is not None:
            on_progress(done, total + trial_count)

    started_s = time.perf_counter()
    meshed = meshed_runs(plans, run_rows, wavelet, settings, workers, meshing, stop)
    meshing_s = time.perf_counter() - started_s
    checks = runs_checks(meshed, wavelet, settings)
    _resolution, _shapes, time_step, _edges = checks
    if not timed:
        return ProfileCheck(checks=checks, modeling_time=None)
    if time_step.verdict == "fails":  # unstable runs are not modeled
        return ProfileCheck(checks=(*checks, _UNTRIED_CHECK), modeling_time=None)
    started_s = time.perf_counter()
    frames = None if frame_count is None else Frames(frame_count=frame_count, quantity=quantity)
    runs = [
        prepared_run(
            plan, run.mesh, wavelet, quality_factor, sampling_frequency_hz, duration_s, settings,
            frames,
        )
        for plan, run in zip(plans, meshed, strict=True)
    ]  # fmt: skip
    preparing_s = meshing_s + time.perf_counter() - started_s

    def trying(done: int, total: int) -> None:
        if on_progress is not None:
            on_progress(len(plans) + done, len(plans) + total)

    tried = time_runs(runs, workers, trying, stop)
    modeling = modeling_time(
        tried.cores, tried.run_count, tried.kept_count, tried.rounds, preparing_s, mpi=tried.mpi
    )
    speedup = (
        other_meshing_speedup(
            plans[0], meshed[0].mesh, wavelet, quality_factor, settings, sampling_frequency_hz
        )
        if modeling.duration_s > LONG_MODELING_S
        else None
    )
    return ProfileCheck(
        checks=(*checks, modeling_time_check(modeling, speedup)), modeling_time=modeling
    )


def runs_checks(
    meshed: Sequence[MeshedRun], wavelet: Wavelet, settings: Specfem2D
) -> tuple[Check, Check, Check, Check]:
    """The checks of a profile's `meshed` runs (meshed_runs') run by `settings`, each naming the
    shots of the runs it fails in:

    - Mesh resolution: the points per S wavelength at the wavelet's highest frequency, the least
      of the elements', (GLL_POINT_COUNT - 1)·Vs/(highest_frequency·length), its length the
      longest edge of the element: POINTS_PER_WAVELENGTH at least;
    - Element shapes: none folded or degenerate, none with a corner of a quality under
      MIN_ELEMENT_QUALITY (mesh.element_qualities);
    - Time step: the settings' at or under each mesh's stable one (runs.time_step_stable); none
      set, each run takes its mesh's;
    - Edges: C-PML's layers PML_ELEMENT_COUNT elements thick at least, the thinnest beside and
      below the ground said; Stacey's condition holds; free edges warn, the waves they reflect
      recorded."""
    return (
        _resolution_check(meshed, wavelet.highest_frequency_hz),
        _shapes_check(meshed),
        _time_step_check(meshed, settings),
        _edges_check(meshed, settings),
    )


def modeling_time_check(modeling: ModelingTime, speedup: tuple[Meshing, float] | None) -> Check:
    """The Time to model check of `modeling` (check_shots'): how long it lasts on its cores, warning
    past LONG_MODELING_S, with `speedup` (other_meshing_speedup's) where it warns; the runs already
    modeled (kept) counted apart; in more detail, how its runs share the cores (_rounds_text) and
    how long their meshing took."""
    meshing = f"Meshing took {_duration_text(modeling.preparing_s)}."
    if modeling.run_count == 0:
        return Check(
            name="Time to model",
            found="Nothing to run: every shot is already modeled.",
            details=meshing,
            verdict="holds",
            shot_indices=(),
        )
    long = modeling.duration_s > LONG_MODELING_S
    cores = "one core" if modeling.cores == 1 else f"{modeling.cores} cores"
    found = f"About {_duration_text(modeling.duration_s)} on {cores}."
    if long and speedup is not None:
        meshing, ratio = speedup
        found += (
            f" Meshed {_MESHINGS[meshing]}, each run would be about {_figures_text(ratio)} times "
            "faster."
        )
    if modeling.kept_count:
        found += (
            f" {modeling.kept_count} of {modeling.run_count + modeling.kept_count} runs are "
            "already modeled, so the time covers only the rest."
        )
    shared = _rounds_text(modeling)
    return Check(
        name="Time to model",
        found=found,
        details=f"{shared[0].upper()}{shared[1:]}. {meshing}",
        verdict="warns" if long else "holds",
        shot_indices=(),
    )


def other_meshing_speedup(
    plan: RunPlan,
    mesh: Mesh,
    wavelet: Wavelet,
    quality_factor: float | None,
    settings: Specfem2D,
    sampling_frequency_hz: float,
) -> tuple[Meshing, float] | None:
    """How many times faster the run of `plan`, meshed by `settings` as `mesh`, would run meshed
    the other way (Specfem2D.meshing), that meshing named: what a record's sample costs it
    (run_cost_s over its steps_per_sample), with the profile's `quality_factor` (None: elastic) at
    `sampling_frequency_hz`. None where it is not FASTER_MESHING_RATIO times faster, where that
    meshing cannot mesh the run's ground (or Gmsh is missing), and for an axisymmetric run
    (meshed free-form alone)."""
    if settings.geometry != "plane_strain":
        return None
    other = settings.replace(meshing="rows" if settings.meshing == "free" else "free")
    try:
        ratio = _sample_cost_s(mesh, quality_factor, settings, sampling_frequency_hz) / (
            _sample_cost_s(
                run_mesh(plan, wavelet, other), quality_factor, other, sampling_frequency_hz
            )
        )
    except ValueError, ImportError:
        return None
    return (other.meshing, ratio) if ratio > FASTER_MESHING_RATIO else None


def shots_text(shot_indices: Iterable[int]) -> str:
    """The shots `shot_indices` (from 0) as the checks name them, from 1: "shot 3", "shots 3 and
    7", "shots 3, 7 and 12"; past _NAMED_SHOT_COUNT, the first ones and how many more."""
    numbers = [str(index + 1) for index in shot_indices]
    if len(numbers) == 1:
        return f"shot {numbers[0]}"
    if len(numbers) > _NAMED_SHOT_COUNT:
        named = _NAMED_SHOT_COUNT - 1
        return f"shots {', '.join(numbers[:named])} and {len(numbers) - named} more"
    return f"shots {', '.join(numbers[:-1])} and {numbers[-1]}"


def run_cost_s(
    mesh: Mesh, step_count: int, quality_factor: float | None, settings: Specfem2D
) -> float:
    """What `step_count` time steps of the run of `mesh` by `settings` cost on one core (s), elastic
    where `quality_factor` is None, else with attenuation (ELEMENT_STEP_COSTS_S): its plain
    elements, and those of its absorbing layers (mesh.pml_regions) at a C-PML element's cost under
    the settings' C-PML; under Stacey's condition or with free edges, none is C-PML's."""
    plain_s, pml_s = ELEMENT_STEP_COSTS_S["elastic" if quality_factor is None else "viscoelastic"]
    elements = len(mesh.element_nodes)
    layers = len(mesh.pml_regions) if settings.absorbing_boundary == "c-pml" else 0
    return step_count * ((elements - layers) * plain_s + layers * pml_s)


def _resolution_check(meshed: Sequence[MeshedRun], frequency_hz: float) -> Check:
    """The Mesh resolution check of `meshed` at `frequency_hz` (runs_checks')."""
    leasts = [_points_per_wavelength(run.mesh, frequency_hz) for run in meshed]
    failing = _failing_shots(
        meshed, [least < POINTS_PER_WAVELENGTH * (1 - _RESOLUTION_MARGIN) for least in leasts]
    )
    worst = min(leasts)
    found = (
        f"In {shots_text(failing)}, the worst element has only {worst:.3g} points per shear "
        f"wavelength, and {POINTS_PER_WAVELENGTH:g} are needed."
        if failing
        else (
            f"The worst element has {worst:.3g} points per shear wavelength at the source's top "
            f"frequency, {frequency_hz:.3g} Hz. At least {POINTS_PER_WAVELENGTH:g} are needed."
        )
    )
    return _check("Mesh resolution", found, failing)


def _shapes_check(meshed: Sequence[MeshedRun]) -> Check:
    """The Element shapes check of `meshed` (runs_checks')."""
    qualities = [element_qualities(run.mesh) for run in meshed]
    failing = _failing_shots(
        meshed, [bool((each < MIN_ELEMENT_QUALITY).any()) for each in qualities]
    )
    if not failing:
        every = np.concatenate(qualities)
        return _check(
            "Element shapes",
            (
                "No element is folded or has a bad corner. Corner quality (0 is flat, 1 is "
                f"square): worst {every.min():.2g}, median {np.median(every):.2g}, minimum allowed "
                f"{MIN_ELEMENT_QUALITY:g}."
            ),
            (),
        )
    folded = sum(int((each <= 0).sum()) for each in qualities)
    cornered = sum(int(((each > 0) & (each < MIN_ELEMENT_QUALITY)).sum()) for each in qualities)
    parts = [
        *([f"{folded} element{' is' if folded == 1 else 's are'} folded"] if folded else []),
        *(
            [
                f"{cornered} element{' has' if cornered == 1 else 's have'} a corner of quality "
                f"under {MIN_ELEMENT_QUALITY:g}"
            ]
            if cornered
            else []
        ),
    ]
    return _check("Element shapes", f"In {shots_text(failing)}, {' and '.join(parts)}.", failing)


def _time_step_check(meshed: Sequence[MeshedRun], settings: Specfem2D) -> Check:
    """The Time step check of `meshed` run by `settings` (runs_checks')."""
    time_step_s = settings.time_step_s
    if time_step_s is None:
        return _check(
            "Time step",
            (
                "No time step is set, so each shot's step comes from its mesh and stays under "
                "that mesh's stable limit."
            ),
            (),
        )
    lowest_s = min(run.mesh.max_time_step_s for run in meshed)
    unstable = [not time_step_stable(run.mesh, settings) for run in meshed]
    failing = _failing_shots(meshed, unstable)
    found = (
        f"In {shots_text(failing)}, the time step of {time_step_s:.3g} s is over the stable limit "
        f"(lowest {lowest_s:.3g} s), so "
        + ("the run would" if sum(unstable) == 1 else "the runs would")
        + " be unstable."
        if failing
        else (
            f"{time_step_s:.3g} s is under the stable limit of {lowest_s:.3g} s (the lowest of all "
            "shots)."
        )
    )
    return _check("Time step", found, failing)


def _edges_check(meshed: Sequence[MeshedRun], settings: Specfem2D) -> Check:
    """The Edges check of `meshed` run by `settings` (runs_checks'): the settings' alone, no shot
    named."""
    if settings.absorbing_boundary == "none":
        return Check(
            name="Edges",
            found=(
                "Nothing absorbs waves at the sides and bottom, so they bounce back into the "
                "records."
            ),
            verdict="warns",
            shot_indices=(),
        )
    if settings.absorbing_boundary == "stacey":
        return _check(
            "Edges",
            "Stacey's condition absorbs waves at the sides and bottom, with no extra layer.",
            (),
        )
    count = settings.pml_element_count
    if count < PML_ELEMENT_COUNT:
        return Check(
            name="Edges",
            found=(
                f"The C-PML layers are only {count} elements thick, and {PML_ELEMENT_COUNT} or "
                "more are needed."
            ),
            verdict="fails",
            shot_indices=(),
        )
    thicknesses_m = np.array([_pml_thickness_m(run.mesh) for run in meshed])
    beside_m, below_m = thicknesses_m.min(axis=0)
    return _check(
        "Edges",
        (
            f"The C-PML layers are {count} elements thick ({PML_ELEMENT_COUNT} or more needed): "
            f"at least {beside_m:.3g} m at the sides and {below_m:.3g} m at the bottom."
        ),
        (),
    )


def _check(name: str, found: str, failing: tuple[int, ...]) -> Check:
    """The check `name` that found `found`: it fails in the shots `failing`, holds without one."""
    return Check(
        name=name, found=found, verdict="fails" if failing else "holds", shot_indices=failing
    )


def _failing_shots(meshed: Sequence[MeshedRun], fails: Sequence[bool]) -> tuple[int, ...]:
    """The shots the runs of `meshed` that `fails` model, in order."""
    return tuple(
        sorted(
            shot
            for run, failed in zip(meshed, fails, strict=True)
            if failed
            for shot in run.shot_indices
        )
    )


def _sample_cost_s(
    mesh: Mesh, quality_factor: float | None, settings: Specfem2D, sampling_frequency_hz: float
) -> float:
    """What a record's sample (at `sampling_frequency_hz`) of the run of `mesh` by `settings`
    costs on one core (s): run_cost_s over its steps_per_sample. ValueError where the settings'
    time step is above the mesh's stable one."""
    return run_cost_s(
        mesh, steps_per_sample(mesh, sampling_frequency_hz, settings), quality_factor, settings
    )


def _points_per_wavelength(mesh: Mesh, frequency_hz: float) -> float:
    """The least points per S wavelength at `frequency_hz` of `mesh`'s elements (runs_checks)."""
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


def _rounds_text(modeling: ModelingTime) -> str:
    """How `modeling`'s runs share the cores, in words: each round, its runs a core each or split
    over the cores (the last ones, after the others), round after round; without Open MPI, a core
    each, a run not split."""
    if not modeling.mpi:
        return "one core per run, because Open MPI is missing and a run cannot be split"
    said: list[str] = []
    for index, tried in enumerate(modeling.rounds):
        at_once = len(tried.processes)
        if all(processes == 1 for processes in tried.processes):
            said.append(f"{_runs_text(at_once)} at a time, one core each")
        else:
            last = "the last " if 0 < index == len(modeling.rounds) - 1 else ""
            said.append(
                f"{last}{_runs_text(at_once * tried.round_count)} split over the "
                f"{sum(tried.processes)} cores"
            )
    return ", then ".join(said)


def _runs_text(count: int) -> str:
    """`count` runs, in words."""
    return "1 run" if count == 1 else f"{count} runs"


def _duration_text(duration_s: float) -> str:
    """`duration_s` as a person reads a modeling's length: in s under 90 s, min under 90 min, h
    under 48 h, else days (_figures_text)."""
    value, unit = (
        (duration_s, "s")
        if duration_s < 90
        else (duration_s / 60, "min")
        if duration_s < 90 * 60
        else (duration_s / 3_600, "h")
        if duration_s < 48 * 3_600
        else (duration_s / 86_400, "days")
    )
    return f"{_figures_text(value)} {unit}"


def _figures_text(value: float) -> str:
    """`value` as the checks say it: two figures under ten, whole past it."""
    return f"{value:#.2g}".rstrip(".") if value < 10 else f"{value:.0f}"
