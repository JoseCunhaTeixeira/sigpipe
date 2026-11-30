"""A line's composite images, in PAC's layout: at every receiver a window position, its image the
blend of the images of the windows of every length on the ladder centred on it (blend), up to the
longest length its two halves see alike, that length's lower median along the line.

Made in two passes, each window's in worker processes: first every ladder window's image, in
memory as its pipeline makes it, scaled from its floor and kept in the run's scratch; then each
position's halves compared, its longest consistent rung settled along the line, and its blend saved
as the window's DispersionImage_0000.hdf5 (rescaled to its longest rung's floor, the scale every
check and PAC's picking read), its figure, the longest rung's window.json, and composite.json: the
rungs, their halves' agreement, each one's band and the line's reference velocity. The scratch is
removed after; the run's composite.json says the ladder, the rules and every position's longest
rung."""

import json
import math
import shutil
import threading
import time
import traceback
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from sigpipe.base.acquisition import LinearAcquisition
from sigpipe.base.coordinate import Coordinate
from sigpipe.base.dispersion_curve import VelocityType
from sigpipe.base.dispersion_image import DispersionImage
from sigpipe.masw.composite.blend import (
    blend,
    columns_agree,
    ladder,
    lateral_median,
    rung_weights,
    scaled,
    top_rung,
)
from sigpipe.masw.picks import save_curves
from sigpipe.masw.pipelines import image_of
from sigpipe.masw.presets import ActivePreset, PassivePreset, apply_overrides, resolve_preset
from sigpipe.masw.profiles import Profile
from sigpipe.masw.runs.models import WindowOutcome
from sigpipe.masw.runs.processing import GEOMETRIES, start_worker
from sigpipe.masw.runs.stopping import check, finished
from sigpipe.masw.runs.writing import write_atomic
from sigpipe.masw.windows import Exclusions, MASWParameters, MASWWindow, apply_exclusions
from sigpipe.masw.windows.building import build_windows
from sigpipe.transformers import Save
from sigpipe.workers import one_thread_each

type Preset = ActivePreset | PassivePreset
type ProgressCallback = Callable[[int, int], None]

COMPOSITE_FILE = "composite.json"  # the run's, and each window's
SCRATCH = "composite_rungs"  # in the run folder, while the line is composed


class CompositeRules(BaseModel):
    """How the composite is made: in window lengths, wavelengths and image scales, the same on
    every line."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_share: float = Field(
        default=0.5, gt=0, le=1, description="The ladder's longest window, a share of the line."
    )
    beta: float = Field(
        default=6.0, gt=0, description="A window is used where it is this many wavelengths long."
    )
    sigma: float = Field(default=0.35, gt=0, description="Its weight's width, in ln of the length.")
    rho: float = Field(
        default=0.8, gt=-1, le=1, description="Agreement a window's two halves must reach."
    )
    coherent_level: float = Field(
        default=0.3, gt=0, lt=1, description="Columns compared: their peak this far from the floor."
    )
    lateral_size: int = Field(
        default=5, ge=1, description="Positions over which the longest rung's lower median runs."
    )
    vmin: float = Field(default=30.0, ge=0, description="m/s: the halves compared from here up.")


class RungBand(BaseModel):
    """Where a rung leads the blend of a window: its frequencies."""

    model_config = ConfigDict(frozen=True)

    rung: int  # receivers
    length_m: float
    fmin: float
    fmax: float


class WindowComposite(BaseModel):
    """How a window's composite image was made."""

    model_config = ConfigDict(frozen=True)

    xmid: float
    rungs: tuple[int, ...]  # the ladder's windows that fit here, receivers
    top: int  # the longest used: its halves agree, as its neighbours' do
    agreements: dict[int, float]  # each rung's halves' agreement (none for the first)
    bands: tuple[RungBand, ...]
    v_ref: float  # m/s, the line's reference phase velocity


class LineComposite(BaseModel):
    """How a line's composite images were made."""

    model_config = ConfigDict(frozen=True)

    ladder: tuple[int, ...]
    rules: CompositeRules
    v_ref: float
    tops: dict[str, int]  # by window folder


@dataclass(frozen=True)
class Composed:
    outcomes: tuple[WindowOutcome, ...]
    line: LineComposite


def compose_line(
    profile: Profile,
    preset: Preset,
    records_folder: Path,
    run_folder: Path,
    rules: CompositeRules,
    *,
    rung_presets: Mapping[int, Preset] | None = None,
    exclusions: Exclusions | None = None,
    step: int = 1,
    workers: int = 1,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
) -> Composed:
    """Every `step`-th position of `profile`'s line (from its first) composed from the
    preprocessed records of `records_folder` into `run_folder`, with `preset` (each rung's own
    from `rung_presets`, a passive line's segments sized to its windows; else `preset` at that
    length) and without the records and traces of `exclusions`: the images of their windows and
    of their halves made, nothing else."""
    exclusions = exclusions or Exclusions()
    rungs = ladder(len(profile.receivers), rules.max_share)
    if not rungs:
        raise ValueError(f"profile '{profile.name}' has fewer than 5 receivers: no window to image")
    presets = {
        n: (rung_presets or {}).get(n)
        or resolve_preset(apply_overrides(preset, {"masw": {"length": n, "step": 1}}), profile)
        for n in rungs
    }
    windows = {n: _windows(profile, presets[n], exclusions) for n in rungs}
    positions = sorted(windows[rungs[0]])[:: max(step, 1)]
    spacing = _spacing(profile)
    scratch = run_folder / SCRATCH
    try:
        jobs = _needed(positions, rungs, windows, spacing)
        made = _run(
            [(_rung, (presets[n], windows[n][x], records_folder, scratch, n, x)) for n, x in jobs],
            run_folder,
            workers,
            on_progress,
            stop,
        )
        crests = [v for result in made.values() if isinstance(result, list) for v in result]
        v_ref = float(np.median(crests)) if crests else 300.0
        agreements = _run(
            [(_agreements, (scratch, rungs, x, spacing, rules)) for x in positions],
            run_folder,
            workers,
            None,
            stop,
        )
        present = {x: tuple(n for n in rungs if x in windows[n]) for x in positions}
        tops_found = [
            top_rung(present[x], _agreed(agreements.get(i)), rules.rho)
            for i, x in enumerate(positions)
        ]
        smoothed = lateral_median(tops_found, rules.lateral_size)
        tops = {x: min(top, max(present[x])) for x, top in zip(positions, smoothed, strict=True)}
        saved = _run(
            [
                (
                    _save,
                    (
                        scratch,
                        run_folder,
                        x,
                        tuple(n for n in present[x] if n <= tops[x]),
                        windows[tops[x]][x],
                        _agreed(agreements.get(i)),
                        spacing,
                        v_ref,
                        rules,
                    ),
                )
                for i, x in enumerate(positions)
            ],
            run_folder,
            workers,
            on_progress,
            stop,
        )
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    outcomes = tuple(_outcome(x, saved.get(i), run_folder) for i, x in enumerate(positions))
    line = LineComposite(
        ladder=rungs,
        rules=rules,
        v_ref=round(v_ref, 1),
        tops={_folder_name(x): tops[x] for x in positions},
    )
    write_atomic(run_folder / COMPOSITE_FILE, line.model_dump_json(indent=2))
    return Composed(outcomes=outcomes, line=line)


def _windows(profile: Profile, preset: Preset, exclusions: Exclusions) -> dict[float, MASWWindow]:
    """The windows of `preset`'s length at every receiver it fits, by xmid, the excluded records
    and traces left out (a window left with too little, none)."""
    masw = preset.masw
    built = build_windows(
        profile,
        MASWParameters(
            length=masw.length,
            step=1,
            distance_min=masw.distance_min,
            distance_max=masw.distance_max,
        ),
    )
    found: dict[float, MASWWindow] = {}
    for window in built:
        kept = apply_exclusions(window, exclusions, GEOMETRIES[preset.mode])
        if kept is not None:
            found[round(kept.xmid, 2)] = kept
    return found


def _needed(
    positions: Sequence[float],
    rungs: Sequence[int],
    windows: Mapping[int, Mapping[float, MASWWindow]],
    spacing: float,
) -> list[tuple[int, float]]:
    """The ladder windows the `positions` need, by rung and xmid: each one's own, and for each
    rung past the first, the rung below's centred on its two halves."""
    needed: set[tuple[int, float]] = set()
    for x in positions:
        for below, n in pairwise(rungs):
            if x not in windows[n]:
                break
            shift = round((n - 1) / 4 * spacing, 6)
            for half in (round(x - shift, 2), round(x + shift, 2)):
                if half in windows[below]:
                    needed.add((below, half))
        needed |= {(n, x) for n in rungs if x in windows[n]}
    return sorted(needed)


def _spacing(profile: Profile) -> float:
    xs = sorted(receiver.x for receiver in profile.receivers)
    return float(min(b - a for a, b in pairwise(xs) if b > a))


def _folder_name(x: float) -> str:
    return f"xmid_{x:.2f}"  # PAC's window folder name


def _scratch_path(scratch: Path, n: int, x: float) -> Path:
    return scratch / str(n) / f"{x:.2f}"


def _rung(
    preset: Preset, window: MASWWindow, records: Path, scratch: Path, n: int, x: float
) -> list[float]:
    """One ladder window's image, scaled from its floor, kept in the scratch with its axes and
    acquisition: the velocities of its coherent columns' crests, for the line's reference."""
    image = image_of(preset, window, records)
    values = scaled(image.fv_map, len(image.acquisition.receivers))
    path = _scratch_path(scratch, n, x)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path.with_suffix(".npy"), values.astype(np.float32))
    acquisition = image.acquisition
    meta = {
        "fs": image.fs.tolist(),
        "vs": image.vs.tolist(),
        "type": str(image.type),
        "source": acquisition.source.to_tuple(),
        "receivers": [receiver.to_tuple() for receiver in acquisition.receivers],
    }
    path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
    coherent = values.max(axis=1) > 0.3
    return [float(v) for v in image.vs[np.argmax(values[coherent], axis=1)]]


def _load(scratch: Path, n: int, x: float) -> tuple[np.ndarray, dict[str, Any]] | None:
    path = _scratch_path(scratch, n, x)
    if not path.with_suffix(".npy").exists():
        return None
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    return np.load(path.with_suffix(".npy")).astype(np.float64), meta


def _on_grid(values: np.ndarray, fs: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """`values` [n_f, n_v] at frequencies `fs`, linearly interpolated at `grid` (held past the
    ends)."""
    if fs.size == grid.size and np.allclose(fs, grid):
        return values
    upper = np.clip(np.searchsorted(fs, grid), 1, fs.size - 1)
    lower = upper - 1
    share = np.clip((grid - fs[lower]) / np.maximum(fs[upper] - fs[lower], 1e-12), 0, 1)
    return values[lower] * (1 - share)[:, None] + values[upper] * share[:, None]


def _agreements(
    scratch: Path, rungs: Sequence[int], x: float, spacing: float, rules: CompositeRules
) -> dict[int, float]:
    """Each rung's (past the first) agreement at `x`: the median, over the columns its image
    holds coherent, of the agreement of the images of the rung below centred on its two halves."""
    found: dict[int, float] = {}
    for below, n in pairwise(rungs):
        whole = _load(scratch, n, x)
        shift = round((n - 1) / 4 * spacing, 6)
        left, right = (
            _load(scratch, below, round(x - shift, 2)),
            _load(scratch, below, round(x + shift, 2)),
        )
        if whole is None or left is None or right is None:
            break
        grid = np.asarray(whole[1]["fs"])
        vs = np.asarray(whole[1]["vs"])
        a = _on_grid(left[0], np.asarray(left[1]["fs"]), grid)
        b = _on_grid(right[0], np.asarray(right[1]["fs"]), grid)
        coherent = whole[0].max(axis=1) > rules.coherent_level
        agree = columns_agree(a, b, vs, rules.vmin)[coherent]
        found[n] = float(np.median(agree)) if agree.size else -1.0
    return found


def _agreed(result: object) -> dict[int, float]:
    return result if isinstance(result, dict) else {}


def _save(
    scratch: Path,
    run_folder: Path,
    x: float,
    used: tuple[int, ...],
    window: MASWWindow,
    agreements: dict[int, float],
    spacing: float,
    v_ref: float,
    rules: CompositeRules,
) -> float:
    """One position's composite saved in its window folder: the blend of the rungs `used`, its
    figure, the longest rung's window and how the image was made. Its duration, s."""
    start = time.perf_counter()
    images = [_load(scratch, n, x) for n in used]
    loaded = [(n, one) for n, one in zip(used, images, strict=True) if one is not None]
    top, (_, meta) = loaded[-1]
    grid = np.asarray(meta["fs"], dtype=np.float64)
    vs = np.asarray(meta["vs"], dtype=np.float64)
    lengths = np.array([(n - 1) * spacing for n, _ in loaded])
    weights = rung_weights(grid, lengths, v_ref, rules.beta, rules.sigma)
    composite = blend(
        [_on_grid(values, np.asarray(m["fs"]), grid) for _, (values, m) in loaded], weights
    )
    acquisition = LinearAcquisition(
        source=Coordinate(*meta["source"]),
        receivers=tuple(Coordinate(*one) for one in meta["receivers"]),
    )
    floor = 1 / math.sqrt(len(acquisition.receivers))
    image = DispersionImage(
        fv_map=floor + (1 - floor) * composite,
        fs=grid,
        vs=vs,
        type=VelocityType(meta["type"]),
        acquisition=acquisition,
    )
    folder = run_folder / _folder_name(x)
    folder.mkdir(exist_ok=True)
    Save(folder_path=folder).transform([image])
    save_curves(folder, image, None)
    write_atomic(folder / "window.json", window.model_dump_json(indent=2))
    composite_record = WindowComposite(
        xmid=x,
        rungs=tuple(n for n, _ in loaded),
        top=top,
        agreements={n: round(value, 3) for n, value in agreements.items()},
        bands=_bands(grid, [n for n, _ in loaded], lengths, weights),
        v_ref=round(v_ref, 1),
    )
    write_atomic(folder / COMPOSITE_FILE, composite_record.model_dump_json(indent=2))
    return time.perf_counter() - start


def _bands(
    fs: np.ndarray, rungs: Sequence[int], lengths: np.ndarray, weights: np.ndarray
) -> tuple[RungBand, ...]:
    """Each rung's frequencies where its weight leads the blend, in runs from the lowest."""
    leading = np.argmax(weights, axis=0)
    bands: list[RungBand] = []
    start = 0
    for i in range(1, fs.size + 1):
        if i == fs.size or leading[i] != leading[start]:
            k = int(leading[start])
            bands.append(
                RungBand(
                    rung=rungs[k],
                    length_m=round(float(lengths[k]), 3),
                    fmin=round(float(fs[start]), 3),
                    fmax=round(float(fs[i - 1]), 3),
                )
            )
            start = i
    return tuple(bands)


def _outcome(x: float, result: object, run_folder: Path) -> WindowOutcome:
    name = _folder_name(x)
    if isinstance(result, float):
        return WindowOutcome(xmid=x, folder=name, status="succeeded", duration_s=result)
    error = result if isinstance(result, str) else "not composed"
    folder = run_folder / name
    folder.mkdir(exist_ok=True)
    (folder / "error.log").write_text(error + "\n", encoding="utf-8")
    return WindowOutcome(xmid=x, folder=name, status="failed", error=error.splitlines()[-1])


def _run(
    tasks: Sequence[tuple[Callable[..., Any], tuple[Any, ...]]],
    run_folder: Path,
    workers: int,
    on_progress: ProgressCallback | None,
    stop: threading.Event | None,
) -> dict[int, Any]:
    """Each task's result by its index (its traceback, as a string, when it failed), in up to
    `workers` processes (here, with one); stopped at once when `stop` is set."""
    results: dict[int, Any] = {}
    if workers <= 1:
        for i, (function, arguments) in enumerate(tasks):
            check(stop)
            results[i] = _called(function, arguments)
            if on_progress is not None:
                on_progress(len(results), len(tasks))
        return results
    one_thread_each()
    with ProcessPoolExecutor(
        max_workers=workers, initializer=start_worker, initargs=(run_folder,)
    ) as executor:
        futures: dict[Future[Any], int] = {
            executor.submit(_called, function, arguments): i
            for i, (function, arguments) in enumerate(tasks)
        }
        for future in finished(executor, futures, stop):
            results[futures.pop(future)] = future.result()
            if on_progress is not None:
                on_progress(len(results), len(tasks))
    return results


def _called(function: Callable[..., Any], arguments: Iterable[Any]) -> Any:  # noqa: ANN401
    """`function`'s result, or its traceback as a string: one window's failure is its own."""
    try:
        return function(*arguments)
    except Exception as error:
        return "".join(traceback.format_exception(error))
