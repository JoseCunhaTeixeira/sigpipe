"""The core's root count against the tracked search it replaces (the step 0 follow-up's
comparison): `speed` times them, beside disba and the thin-layer method; `curves` compares
their curves, and each with the thin-layer method (`--library` adds the library's grounds);
`inversions` inverts windows of P2 and of the library with each.

Each search runs in a process of its own, this script itself with SIGPIPE_CORE_SEARCH set, since
the core reads that switch once a process. disba runs in one under `uv run --with disba`, so
sigpipe's dependencies stay as they are.

    uv run --no-sync python scripts/compare_search.py speed --out COMPARISON
    uv run --no-sync python scripts/compare_search.py curves --library --out COMPARISON
    uv run --no-sync python scripts/compare_search.py inversions --out COMPARISON

`inversions` reads `curves --library`'s curves.json to choose its synthetic windows, and picks up
where it stopped: a run whose summary is written is not run again.
"""

import argparse
import importlib.util
import itertools
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT = Path(__file__).resolve()
FIXTURE = SCRIPT.parents[1] / "tests" / "algorithms" / "data" / "crowded_grounds.json"
CHECK = SCRIPT.parents[1] / "tests" / "algorithms" / "test_thin_layers.py"  # its judge
GROUNDS_A_FAMILY = 50
# The library's grounds `curves --library` adds: every tenth lattice point of one line in five.
LIBRARY_LINE_EVERY = 5
LIBRARY_POINT_EVERY = 10
REPEATS = 5  # timed calls a ground and method, after one call not timed (disba compiles then)
DC_KM_S = 0.005  # the samplers' step, and the count's everywhere
FINE_DC_KM_S = 0.0002  # the synthetic lines' step under the tracked search

Layers = dict[str, list[float]]  # thickness_km, vp_km_s, vs_km_s, rho_g_cm3
Columns = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]  # thickness, vp, vs, rho
Call = Callable[[np.ndarray, Columns], object]


def settings() -> dict[str, dict[str, Any]]:
    """The two settings timed: the samplers' (M0 and M1 at 30 periods log-spaced over 5 to 60 Hz,
    a call a mode, as data.rs makes them) and the synthetic lines' (M0 to M2 over GRID)."""
    from sigpipe.synthetic.modes import GRID

    return {
        "samplers": {"frequencies_hz": np.geomspace(5.0, 60.0, 30).tolist(), "modes": [0, 1]},
        "synthetic": {"frequencies_hz": GRID.tolist(), "modes": [0, 1, 2]},
    }


# Each method by setting: the processes it runs in (the switch), and what it times.
METHODS: dict[str, tuple[str, ...]] = {
    "samplers": ("tracked", "count", "disba", "thin_layers@1e-4", "thin_layers@1e-3"),
    "synthetic": (
        "tracked@0.0002",
        "tracked",
        "count",
        "disba",
        "thin_layers@1e-4",
        "thin_layers@1e-3",
    ),
}


def ground_sets(library: bool = False) -> dict[str, list[Layers]]:
    """50 draws of each family, and the crowded fixture's grounds, in the core's units; with
    `library`, the library's grounds too (`library_grounds`)."""
    from sigpipe.synthetic.grounds import Family, draw_ground

    sets: dict[str, list[Layers]] = {}
    for family in Family:
        sets[family.value] = []
        for i in range(GROUNDS_A_FAMILY):
            ground = draw_ground(family, np.random.default_rng(i))
            sets[family.value].append(
                {
                    "thickness_km": [value / 1000.0 for value in ground.thickness],
                    "vp_km_s": [value / 1000.0 for value in ground.vp],
                    "vs_km_s": [value / 1000.0 for value in ground.vs],
                    "rho_g_cm3": [value / 1000.0 for value in ground.rho],
                }
            )
    keys = ("thickness_km", "vp_km_s", "vs_km_s", "rho_g_cm3")
    sets["fixture"] = [
        {key: entry[key] for key in keys} for entry in json.loads(FIXTURE.read_text())
    ]
    if library:
        sets["library"] = library_grounds()
    return sets


def library_grounds() -> list[Layers]:
    """The grounds at every tenth lattice point of one library line in five, in the core's units,
    each with its line's index, its x (m) and the line's band (Hz: its wavelet's, or its field's)."""
    from sigpipe.synthetic.library import library

    grounds: list[Layers] = []
    specs = library()
    for index in range(0, len(specs), LIBRARY_LINE_EVERY):
        spec = specs[index]
        line, step = line_ground(spec)
        band = spec.field.band if spec.field is not None else (spec.wavelet.fmin, spec.wavelet.fmax)
        length = (spec.receivers - 1) * spec.spacing_m
        for x in np.arange(0.0, length + 1e-9, step)[::LIBRARY_POINT_EVERY].tolist():
            ground = line.at(x)
            grounds.append(
                {
                    "thickness_km": [value / 1000.0 for value in ground.thickness],
                    "vp_km_s": [value / 1000.0 for value in ground.vp],
                    "vs_km_s": [value / 1000.0 for value in ground.vs],
                    "rho_g_cm3": [value / 1000.0 for value in ground.rho],
                    "line": [float(index)],
                    "x_m": [x],
                    "band_hz": [float(band[0]), float(band[1])],
                }
            )
    return grounds


def line_ground(spec: Any) -> tuple[Any, float]:  # noqa: ANN401
    """The ground along library line `spec` and its lattice step (m), drawn as make_line draws
    them first from the line's seed (make_line's truth holds the same: checked by
    `_check_line_ground`)."""
    from sigpipe.synthetic.grounds import draw_line_ground
    from sigpipe.synthetic.lines import path_step

    step = path_step(spec.spacing_m, spec.shots_between)
    length = (spec.receivers - 1) * spec.spacing_m
    rng = np.random.default_rng(spec.seed)
    line = draw_line_ground(
        spec.family, spec.lateral, length, rng, water_table_m=spec.water_table_m, step_m=step
    )
    return line, step


def _check_line_ground(spec: Any) -> None:  # noqa: ANN401
    """Raise unless `line_ground` draws make_line's ground for `spec` (a light line)."""
    from sigpipe.synthetic.lines import make_line

    if line_ground(spec)[0] != make_line(spec).truth.line_ground:
        raise RuntimeError("line_ground no longer draws make_line's ground: follow make_line")


def calls(method: str, setting: str, modes: list[int]) -> dict[str, Call]:
    """What `method` times in `setting`, by name ("M0", "M1", … for a call a mode, "all" for
    every mode at once), each taking the periods (increasing) and the ground's columns."""
    import sigpipe_core

    top = max(modes)
    if method.startswith("thin_layers@"):
        accuracy = float(method.split("@")[1])

        def thin_layers(periods: np.ndarray, columns: Columns) -> object:
            t, a, b, r = columns
            return sigpipe_core.thin_layer_curves(periods, t, a, b, r, top, accuracy=accuracy)

        return {"all": thin_layers}
    if method == "disba":
        from disba import (
            PhaseDispersion,  # pyright: ignore[reportMissingImports, reportUnknownVariableType]
        )

        def disba_mode(mode: int) -> Call:
            def call(periods: np.ndarray, columns: Columns) -> object:
                t, a, b, r = columns
                dispersion = PhaseDispersion(t, a, b, r, dc=DC_KM_S)  # pyright: ignore[reportUnknownVariableType]
                return dispersion(periods, mode=mode)  # pyright: ignore[reportUnknownVariableType]

            return call

        return {f"M{mode}": disba_mode(mode) for mode in modes}
    dc = FINE_DC_KM_S if method == "tracked@0.0002" else DC_KM_S
    if method == "count" and setting == "synthetic":  # the lines read every mode at once

        def every_mode(periods: np.ndarray, columns: Columns) -> object:
            t, a, b, r = columns
            return sigpipe_core.mode_curves(periods, t, a, b, r, top, dc=dc)

        return {"all": every_mode}

    def core_mode(mode: int) -> Call:
        def call(periods: np.ndarray, columns: Columns) -> object:
            t, a, b, r = columns
            return sigpipe_core.rayleigh_phase(periods, t, a, b, r, mode, dc)

        return call

    return {f"M{mode}": core_mode(mode) for mode in modes}


def time_method(method: str, setting: str, sets: dict[str, list[Layers]], out: Path) -> None:
    """Time `method` in `setting` on every ground (this process's switch already set), and write
    each ground's median time a call, in µs, to `out`."""
    chosen = settings()[setting]
    periods = np.sort(1.0 / np.asarray(chosen["frequencies_hz"]))
    timed = calls(method, setting, chosen["modes"])
    result: dict[str, dict[str, list[float]]] = {}
    refused: dict[str, dict[str, int]] = {}
    for name, grounds in sets.items():
        result[name] = {key: [] for key in timed}
        refused[name] = dict.fromkeys(timed, 0)
        for ground in grounds:
            t, a, b, r = (
                np.asarray(ground[key], dtype=np.float64)
                for key in ("thickness_km", "vp_km_s", "vs_km_s", "rho_g_cm3")
            )
            for key, call in timed.items():
                median, failed = _median_us(call, periods, (t, a, b, r))
                result[name][key].append(median)
                refused[name][key] += failed
    out.write_text(json.dumps({"times": result, "refused": refused}))


def _median_us(call: Call, periods: np.ndarray, columns: Columns) -> tuple[float, bool]:
    """The median time of `call` (µs) over REPEATS calls, after one not timed, and whether the
    call raised (disba where it loses a mode): timed as it went, and counted in speed.json."""
    times: list[float] = []
    failed = False
    for repeat in range(REPEATS + 1):
        start = time.perf_counter_ns()
        try:
            call(periods, columns)
        except Exception:
            failed = True
        if repeat:
            times.append((time.perf_counter_ns() - start) / 1000.0)
    return statistics.median(times), failed


def run_method(method: str, setting: str, grounds_file: Path, work: Path) -> dict[str, Any]:
    """`method`'s times in `setting` and the calls it raised on, from a process of its own."""
    out = work / f"{setting}_{method}.json"
    _in_own_process(["_time", method, setting, str(grounds_file), str(out)], method)
    return json.loads(out.read_text())


def speed(out_dir: Path) -> None:
    """Write `speed.json` to `out_dir`: the median time a curve set (and a mode) by ground set,
    setting and method, and the ratios count / tracked and of every method against the count."""
    sets = ground_sets()
    report: dict[str, Any] = {
        "grounds": {name: len(grounds) for name, grounds in sets.items()},
        "repeats": REPEATS,
        "settings": settings(),
        "median_us": {},
        "ratios": {},
        "refused": {},
    }
    with tempfile.TemporaryDirectory(dir=Path.home() / "tmp") as scratch:
        work = Path(scratch)
        grounds_file = work / "grounds.json"
        grounds_file.write_text(json.dumps(sets))
        for setting, methods in METHODS.items():
            runs = {method: run_method(method, setting, grounds_file, work) for method in methods}
            times = {method: run["times"] for method, run in runs.items()}
            report["refused"][setting] = {method: run["refused"] for method, run in runs.items()}
            report["median_us"][setting] = _medians(times, sets)
            report["ratios"][setting] = _ratios(times, sets, setting)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "speed.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"ratios": report["ratios"]}, indent=2))


def _sets_of(times: dict[str, list[float]]) -> list[float]:
    """A ground's time for its whole curve set: its calls' times added."""
    return [sum(values) for values in zip(*times.values(), strict=True)]


def _pooled(times: dict[str, dict[str, list[float]]], names: list[str]) -> dict[str, list[float]]:
    """The times of the ground sets `names` put together, by call."""
    keys = next(iter(times.values())).keys()
    return {key: [value for name in names for value in times[name][key]] for key in keys}


def _medians(
    times: dict[str, dict[str, dict[str, list[float]]]], sets: dict[str, list[Layers]]
) -> dict[str, dict[str, dict[str, float]]]:
    """The median time (µs) by ground set ("families" pooling every family), method and call
    ("set" for the whole curve set)."""
    families = [name for name in sets if name != "fixture"]
    medians: dict[str, dict[str, dict[str, float]]] = {}
    for group in ("families", *sets):
        medians[group] = {}
        for method, by_set in times.items():
            chosen = _pooled(by_set, families) if group == "families" else by_set[group]
            row = {key: statistics.median(values) for key, values in chosen.items()}
            row["set"] = statistics.median(_sets_of(chosen))
            medians[group][method] = row
    return medians


def _ratios(
    times: dict[str, dict[str, dict[str, list[float]]]],
    sets: dict[str, list[Layers]],
    setting: str,
) -> dict[str, dict[str, dict[str, float]]]:
    """The median over the grounds of each ground's time ratio, for its whole curve set ("set")
    and, where both call a mode at a time, by mode: count / tracked (the target, 1.5 at most in
    the samplers' setting), and every other method against the count (disba / count, …)."""
    families = [name for name in sets if name != "fixture"]
    ratios: dict[str, dict[str, dict[str, float]]] = {}
    for group in ("families", *sets):
        by_group = {
            method: _pooled(by_set, families) if group == "families" else by_set[group]
            for method, by_set in times.items()
        }
        count = by_group["count"]
        ratios[group] = {}
        for method, other in by_group.items():
            if method == "count":
                continue
            top, bottom = (count, other) if method.startswith("tracked") else (other, count)
            name = "count / " + method if method.startswith("tracked") else method + " / count"
            row = {"set": statistics.median(np.divide(_sets_of(top), _sets_of(bottom)).tolist())}
            if setting == "samplers" and top.keys() == bottom.keys():
                for key in top:
                    row[key] = statistics.median(np.divide(top[key], bottom[key]).tolist())
            ratios[group][name] = row
    return ratios


CURVES_METHODS = ("count", "count_down", "fine", "tracked@0.005", "tracked@0.0002", "thin_layers")
ORDERS_RTOL = 2e-6  # the count by either order: the same where this close, or NaN alike
DIFFER = 0.005  # old and new differ where more than 0.5 % apart, or where one alone has the mode
WORST = 6  # the cases plotted
Judge = Callable[
    [np.ndarray, np.ndarray, float],
    tuple[list[str], list[tuple[int, float]], list[tuple[int, float]]],
]


def axes() -> dict[str, np.ndarray]:
    """The frequency axes compared (Hz): GRID, and the two the old search derailed on, a tenth of
    a hertz from 10 Hz and a quarter from 5 Hz, both to 60 Hz."""
    from sigpipe.synthetic.modes import GRID

    return {
        "grid": np.asarray(GRID),
        "0.1 Hz from 10": np.round(np.arange(10.0, 60.0 + 1e-9, 0.1), 10),
        "0.25 Hz from 5": np.round(np.arange(5.0, 60.0 + 1e-9, 0.25), 10),
    }


def highest_mode(group: str) -> int:
    """The highest mode compared: M5 on the fixture's crowded grounds, M2 on the families', M1
    on the library's (the modes its windows invert)."""
    return {"fixture": 5, "library": 1}.get(group, 2)


def compute_curves(method: str, sets: dict[str, list[Layers]], out: Path) -> None:
    """Every ground's curves by `method` (this process's switch already set) on every axis, the
    thin-layer method's on GRID alone and with one mode more (the check's top gap): km/s by mode
    and by period (increasing; "count_down" asks them decreasing), NaN where missing, into `out`
    (npz)."""
    import sigpipe_core

    arrays: dict[str, np.ndarray] = {}
    for group, grounds in sets.items():
        top = highest_mode(group)
        for i, ground in enumerate(grounds):
            t, a, b, r = (
                np.asarray(ground[key], dtype=np.float64)
                for key in ("thickness_km", "vp_km_s", "vs_km_s", "rho_g_cm3")
            )
            for name, frequencies in axes().items():
                if (method == "thin_layers" or group == "library") and name != "grid":
                    continue  # the library's grounds on GRID alone: its fine step is slow
                periods = np.sort(1.0 / frequencies)
                if method == "count_down":  # by decreasing period, as the synthetic modes ask
                    down = np.ascontiguousarray(periods[::-1])
                    curves = sigpipe_core.mode_curves(down, t, a, b, r, top)[:, ::-1]
                elif method in ("count", "fine"):
                    dc = DC_KM_S if method == "count" else FINE_DC_KM_S
                    curves = sigpipe_core.mode_curves(periods, t, a, b, r, top, dc=dc)
                elif method == "thin_layers":
                    curves = sigpipe_core.thin_layer_curves(periods, t, a, b, r, top + 1)
                else:
                    dc = FINE_DC_KM_S if method == "tracked@0.0002" else DC_KM_S
                    rows = [_tracked(periods, (t, a, b, r), mode, dc) for mode in range(top + 1)]
                    curves = np.vstack(rows)
                arrays[f"{group}|{i}|{name}"] = curves
    np.savez(out, **arrays)  # pyright: ignore[reportArgumentType]


def _tracked(periods: np.ndarray, columns: Columns, mode: int, dc: float) -> np.ndarray:
    """The tracked search's mode `mode` (phase_dispersion, under the switch): NaN where it is not
    found, and everywhere where the search loses M0 and refuses the call."""
    import sigpipe_core

    t, a, b, r = columns
    curve = np.full(periods.size, np.nan)
    try:
        found, velocity = sigpipe_core.phase_dispersion(periods, t, a, b, r, mode, dc=dc)
    except sigpipe_core.DispersionError:
        return curve
    curve[np.searchsorted(periods, found)] = velocity
    return curve


def curves(out_dir: Path, library: bool = False) -> None:
    """Write `curves.json` and `curves_worst_*.png` to `out_dir`: old against new by pair, ground
    set, axis and mode (`_pairs`); the count by either order of the periods (`_orders`); each
    search against the thin-layer method on GRID, as its
    check judges (`_against`); and the six worst cases drawn. With `library`, the library's
    grounds too, on GRID, each with how far old and new are apart in its line's band
    (`_library_grounds`)."""
    sets = ground_sets(library)
    if library:
        from sigpipe.synthetic.library import smoke

        _check_line_ground(smoke()[3])  # a light line whose ground varies
    computed: dict[str, dict[str, np.ndarray]] = {}
    with tempfile.TemporaryDirectory(dir=Path.home() / "tmp") as scratch:
        work = Path(scratch)
        grounds_file = work / "grounds.json"
        grounds_file.write_text(json.dumps(sets))
        for method in CURVES_METHODS:
            out = work / f"{method}.npz"
            _in_own_process(["_curves", method, str(grounds_file), str(out)], method)
            with np.load(out) as data:
                computed[method] = {key: data[key] for key in data.files}
    worst = _worst(computed, sets)
    report: dict[str, Any] = {
        "grounds": {name: len(grounds) for name, grounds in sets.items()},
        "axes_hz": {name: [f[0], f[-1], f.size] for name, f in axes().items()},
        "differ": DIFFER,
        "pairs": _pairs(computed, sets),
        "orders": _orders(computed, sets),
        "against_thin_layers": _against(computed, sets),
        "worst": worst,
    }
    if library:
        report["library_grounds"] = _library_grounds(computed, sets["library"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, case in enumerate(worst, start=1):
        _draw(case, computed, out_dir / f"curves_worst_{k}.png")
    (out_dir / "curves.json").write_text(json.dumps(report, indent=1))
    summary = {
        pair: {group: by_axis["grid"] for group, by_axis in by_group.items()}
        for pair, by_group in report["pairs"].items()
    }
    print(json.dumps({"pairs on GRID": summary}, indent=1, default=str)[:4000])


def _groups(sets: dict[str, list[Layers]]) -> dict[str, list[str]]:
    """The ground sets compared: the families pooled, the fixture, and the library's grounds."""
    groups = {
        "families": [name for name in sets if name not in ("fixture", "library")],
        "fixture": ["fixture"],
    }
    if "library" in sets:
        groups["library"] = ["library"]
    return groups


def _library_grounds(
    computed: dict[str, dict[str, np.ndarray]], grounds: list[Layers]
) -> list[dict[str, Any]]:
    """Each library ground's line, x (m) and band (Hz), and in that band on GRID, mode by mode,
    old's (tracked@0.005) largest relative difference from new where both have it and the
    frequencies where one alone has it."""
    frequencies = 1.0 / np.sort(1.0 / axes()["grid"])
    details: list[dict[str, Any]] = []
    for i, ground in enumerate(grounds):
        low, high = ground["band_hz"]
        band = (frequencies >= low) & (frequencies <= high)
        key = f"library|{i}|grid"
        modes: dict[str, Any] = {}
        for mode in range(highest_mode("library") + 1):
            o, n = computed["tracked@0.005"][key][mode], computed["count"][key][mode]
            both = band & np.isfinite(o) & np.isfinite(n)
            relative = np.abs(o[both] - n[both]) / n[both]
            modes[f"M{mode}"] = {
                "largest": float(relative.max()) if relative.size else 0.0,
                "alone": int((band & (np.isfinite(o) != np.isfinite(n))).sum()),
            }
        details.append(
            {"line": int(ground["line"][0]), "x_m": ground["x_m"][0], "band_hz": [low, high]}
            | modes
        )
    return details


def _orders(
    computed: dict[str, dict[str, np.ndarray]], sets: dict[str, list[Layers]]
) -> dict[str, dict[str, dict[str, int]]]:
    """The count asked by decreasing period against by increasing, by ground set and axis: the
    periods asked, and those where a mode differs (more than ORDERS_RTOL apart, or one alone has
    it)."""
    result: dict[str, dict[str, dict[str, int]]] = {}
    for label, members in _groups(sets).items():
        for name in axes():
            keys = [
                key
                for key in computed["count"]
                if key.split("|")[0] in members and key.endswith(f"|{name}")
            ]
            if not keys:
                continue
            apart = [
                ~np.isclose(
                    computed["count_down"][key],
                    computed["count"][key],
                    rtol=ORDERS_RTOL,
                    atol=0.0,
                    equal_nan=True,
                )
                for key in keys
            ]
            result.setdefault(label, {})[name] = {
                "periods": sum(computed["count"][key].shape[1] for key in keys),
                "differing": sum(int(a.any(axis=0).sum()) for a in apart),
            }
    return result


def _pairs(
    computed: dict[str, dict[str, np.ndarray]], sets: dict[str, list[Layers]]
) -> dict[str, Any]:
    """Old against new, by pair, ground set, axis and mode: the share of the values either has
    where they differ (more than DIFFER apart, or one alone has the mode), how many each alone
    has, and the largest relative difference where both have it, with where it falls."""
    result: dict[str, Any] = {}
    for old in ("tracked@0.005", "tracked@0.0002"):
        pair: dict[str, Any] = {}
        for label, members in _groups(sets).items():
            for name, frequencies in axes().items():
                if f"{members[0]}|0|{name}" not in computed["count"]:
                    continue  # the library's grounds: on GRID alone
                periods = np.sort(1.0 / frequencies)
                for mode in range(highest_mode(members[0]) + 1):
                    values = differ = only_old = only_new = 0
                    largest: dict[str, Any] | None = None
                    for group, i in ((g, i) for g in members for i in range(len(sets[g]))):
                        key = f"{group}|{i}|{name}"
                        o, n = computed[old][key][mode], computed["count"][key][mode]
                        has_o, has_n = np.isfinite(o), np.isfinite(n)
                        both = has_o & has_n
                        relative = np.full(o.size, np.inf)
                        relative[both] = np.abs(o[both] - n[both]) / n[both]
                        values += int((has_o | has_n).sum())
                        differ += int(((has_o | has_n) & (relative > DIFFER)).sum())
                        only_old += int((has_o & ~has_n).sum())
                        only_new += int((has_n & ~has_o).sum())
                        if both.any():
                            k = int(np.argmax(np.where(both, relative, -1.0)))
                            if largest is None or relative[k] > largest["relative"]:
                                largest = {
                                    "relative": float(relative[k]),
                                    "ground": f"{group} {i}",
                                    "frequency_hz": float(1.0 / periods[k]),
                                    "old_km_s": float(o[k]),
                                    "new_km_s": float(n[k]),
                                }
                    pair.setdefault(label, {}).setdefault(name, {})[f"M{mode}"] = {
                        "differ": differ / values if values else 0.0,
                        "values": values,
                        "only_old": only_old,
                        "only_new": only_new,
                        "largest": largest,
                    }
        result[f"{old} / count"] = pair
    return result


def _judge() -> Judge:
    """The thin-layer check's own judge (tests/algorithms/test_thin_layers.py), so that the
    comparison judges the searches as the check judges the count."""
    spec = importlib.util.spec_from_file_location("thin_layer_check", CHECK)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    judged: Judge = module._judged  # pyright: ignore[reportPrivateUsage]
    return judged


def _against(
    computed: dict[str, dict[str, np.ndarray]], sets: dict[str, list[Layers]]
) -> dict[str, Any]:
    """Each search against the thin-layer method on GRID, period by period as the check judges
    (`_judge`): by search and ground set, the periods judged and mismatched, the share of the
    search's values judged by their velocity, and every mismatch and every value judged for
    order only or not at all, with its place (ground, frequency, mode, velocity)."""
    import sigpipe_core

    judged = _judge()
    periods = np.sort(1.0 / axes()["grid"])
    result: dict[str, Any] = {}
    for method in ("count", "tracked@0.005", "tracked@0.0002"):
        by_group: dict[str, Any] = {}
        for label, members in _groups(sets).items():
            mismatches: list[str] = []
            order_only: list[list[Any]] = []
            not_judged: list[list[Any]] = []
            mismatched = values = 0
            for group, i in ((g, i) for g in members for i in range(len(sets[g]))):
                key = f"{group}|{i}|grid"
                search, method_curves = computed[method][key], computed["thin_layers"][key]
                limit = sigpipe_core.THIN_LAYER_VS_FRACTION * sets[group][i]["vs_km_s"][-1]
                for k, period in enumerate(periods):
                    wrong, order, none = judged(method_curves[:, k], search[:, k], limit)
                    place = [f"{group} {i}", round(1.0 / float(period), 6)]
                    mismatched += bool(wrong)
                    mismatches.extend(f"{place[0]} at {place[1]} Hz: {text}" for text in wrong)
                    order_only.extend([*place, n, c] for n, c in order)
                    not_judged.extend([*place, n, c] for n, c in none)
                    values += int(np.isfinite(search[:, k]).sum())
            by_group[label] = {
                "periods": sum(len(sets[g]) for g in members) * periods.size,
                "mismatched_periods": mismatched,
                "values": values,
                "judged_by_velocity": 1.0 - (len(order_only) + len(not_judged)) / max(values, 1),
                "mismatches": mismatches,
                "order_only": order_only,
                "not_judged": not_judged,
            }
        result[method] = by_group
    return result


def _worst(
    computed: dict[str, dict[str, np.ndarray]], sets: dict[str, list[Layers]]
) -> list[dict[str, Any]]:
    """The WORST cases where old and new differ most (both having the mode), one a ground, mode
    and axis: the pair, ground, axis, mode, relative difference, and where it falls."""
    cases: list[dict[str, Any]] = []
    for old, (group, grounds), name in itertools.product(
        ("tracked@0.005", "tracked@0.0002"), sets.items(), axes()
    ):
        periods = np.sort(1.0 / axes()[name])
        for i in range(len(grounds)):
            key = f"{group}|{i}|{name}"
            if key not in computed[old]:
                continue
            for mode in range(highest_mode(group) + 1):
                o, n = computed[old][key][mode], computed["count"][key][mode]
                both = np.isfinite(o) & np.isfinite(n)
                if both.any():
                    relative = np.where(both, np.abs(o - n) / np.where(both, n, 1.0), -1.0)
                    k = int(np.argmax(relative))
                    cases.append(
                        {
                            "old": old,
                            "key": key,
                            "ground": f"{group} {i}",
                            "axis": name,
                            "mode": mode,
                            "relative": float(relative[k]),
                            "frequency_hz": float(1.0 / periods[k]),
                        }
                    )
    cases.sort(key=lambda case: -case["relative"])
    worst: list[dict[str, Any]] = []
    for case in cases:
        if all((case["key"], case["mode"]) != (kept["key"], kept["mode"]) for kept in worst):
            worst.append(case)
        if len(worst) == WORST:
            break
    return worst


def _draw(case: dict[str, Any], computed: dict[str, dict[str, np.ndarray]], out: Path) -> None:
    """One worst case: the old search, the count, the count at the fine step and the thin-layer
    method (on GRID), mode `case["mode"]` against frequency."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    group, i, name = case["key"].split("|")
    frequencies = 1.0 / np.sort(1.0 / axes()[name])
    grid = 1.0 / np.sort(1.0 / axes()["grid"])
    mode = case["mode"]
    figure, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        frequencies,
        1000 * computed[case["old"]][case["key"]][mode],
        ".",
        ms=4,
        label=f"old ({case['old']})",
        color="tab:red",
    )
    ax.plot(
        frequencies,
        1000 * computed["count"][case["key"]][mode],
        "-",
        lw=1.5,
        label="new (the count)",
        color="tab:blue",
    )
    ax.plot(
        frequencies,
        1000 * computed["fine"][case["key"]][mode],
        "--",
        lw=1,
        label="the count at the fine step",
        color="tab:cyan",
    )
    ax.plot(
        grid,
        1000 * computed["thin_layers"][f"{group}|{i}|grid"][mode],
        "x",
        ms=4,
        label="the thin-layer method (GRID)",
        color="tab:green",
    )
    ax.set(
        xlabel="frequency (Hz)",
        ylabel="phase velocity (m/s)",
        title=f"{case['ground']}, M{mode}, {name}: {case['relative']:.1%} apart at "
        f"{case['frequency_hz']:.2f} Hz",
    )
    ax.legend(loc="best", fontsize=8)
    figure.tight_layout()
    figure.savefig(out, dpi=110)
    plt.close(figure)


# The inversions: windows of P2's run and of the library, each inverted by the old search twice
# (two seeds: their spread is the chains' chance) and by the count once, PAC's defaults.
P2_RUN = SCRIPT.parents[2] / "PAC" / "data" / "output" / "active_p2" / "20261201-123632-f14a"
P2_WINDOWS = 10
CROWDED_WINDOWS = 5  # synthetic windows where old and new are more than DIFFER apart
ORDINARY_WINDOWS = 5
CURVES_FILE = "DispersionCurves_0000.csv"
SUMMARY = "summary.json"
RUNS = (("old_2026", "tracked", 2026), ("old_2027", "tracked", 2027), ("new_2026", "count", 2026))
CHAIN_JOBS = 4
RUNS_AT_ONCE = 3  # runs in flight together, CHAIN_JOBS chain processes each
STD_SHARE = 0.02  # the synthetic curves' velocity std
CURVE_POINTS = 60  # a synthetic curve's frequencies, log-spaced over its line's band
DEPTH_STEP_M = 0.1
SPEED_TARGET = 1.5  # an inversion within 1.5 times the old search's time
BEYOND = 2.0  # a window's models differ beyond chance where new's is this many times the spread
FLOOR = 0.02  # ... and more than 2 % from old's
SEARCHES = ("count", "tracked")
MEASURED = "measured_{}.json"  # a window's models measured by one search
OWN_LABELS = 2.0  # an old fit holds only on the old search's labels where the count misfits it
# this many times more


def window_length(receivers: int) -> int:
    """A window's receivers, as the sheets take them: a quarter of the line's, from 5 to 12."""
    return max(5, min(12, receivers // 4))


def p2_windows(out_dir: Path) -> list[Path]:
    """About P2_WINDOWS windows of P2's run, spread along the line among those whose curves hold
    M0 and M1: their curves and window.json copied to `out_dir`/p2/<xmid>/ (PAC's data is only
    read)."""
    holding = [
        folder
        for folder in sorted(P2_RUN.glob("xmid_*"), key=lambda f: float(f.name[5:]))
        if {"mode: ('M', 0)", "mode: ('M', 1)"}
        <= set((folder / CURVES_FILE).read_text().splitlines())
    ]
    spread = np.unique(np.linspace(0, len(holding) - 1, P2_WINDOWS).round().astype(int))
    chosen = [holding[i] for i in spread.tolist()]
    folders: list[Path] = []
    for source in chosen:
        folder = out_dir / "p2" / source.name[5:]
        folder.mkdir(parents=True, exist_ok=True)
        for name in (CURVES_FILE, "window.json"):
            shutil.copyfile(source / name, folder / name)
        folders.append(folder)
    return folders


def synthetic_windows(out_dir: Path) -> list[Path]:
    """CROWDED_WINDOWS windows of the library where old and new are more than DIFFER apart in M0
    or M1 within the line's band, or one alone has a mode (by `curves --library`'s grounds), and
    ORDINARY_WINDOWS where they agree: the first window of each kind on the first lines (in the
    library's order) holding one, a line one window; each written to `out_dir`/synthetic/, its
    curves from the truth as the core gives it now. Chosen once: where `out_dir`/synthetic/
    holds windows, they are taken again, whatever a later `curves` says."""
    from sigpipe.synthetic.library import library

    specs = library()
    before = sorted((out_dir / "synthetic").glob("*/window.json"))
    if before:
        facts = [json.loads(path.read_text()) for path in before]
        return [
            _write_synthetic(
                out_dir,
                specs[f["line"]],
                f["line"],
                round(f["x_m"][0] / specs[f["line"]].spacing_m),
                f["kind"],
            )
            for f in sorted(facts, key=lambda f: (f["kind"] != "crowded", f["line"]))
        ]
    report = out_dir / "curves.json"
    if not report.exists():
        raise SystemExit(f"Run `curves --library --out {out_dir}` first: {report} is missing")
    grounds = json.loads(report.read_text())["library_grounds"]
    crowded: list[tuple[int, int]] = []
    ordinary: list[tuple[int, int]] = []
    for index in sorted({g["line"] for g in grounds}):
        spec = specs[index]
        w = window_length(spec.receivers)
        on_line = [g for g in grounds if g["line"] == index]
        kinds: dict[str, int] = {}
        for start in range(0, spec.receivers - w + 1, w):
            low, high = start * spec.spacing_m, (start + w - 1) * spec.spacing_m
            under = [g for g in on_line if low - 1e-9 <= g["x_m"] <= high + 1e-9]
            if not under:
                continue
            apart = any(
                g[m]["largest"] > DIFFER or g[m]["alone"] > 0 for g in under for m in ("M0", "M1")
            )
            kinds.setdefault("crowded" if apart else "ordinary", start)
        if "crowded" in kinds and len(crowded) < CROWDED_WINDOWS:
            crowded.append((index, kinds["crowded"]))
        elif "ordinary" in kinds and len(ordinary) < ORDINARY_WINDOWS:
            ordinary.append((index, kinds["ordinary"]))
    return [
        _write_synthetic(out_dir, specs[index], index, start, kind)
        for kind, chosen in (("crowded", crowded), ("ordinary", ordinary))
        for index, start in chosen
    ]


def _write_synthetic(out_dir: Path, spec: Any, index: int, start: int, kind: str) -> Path:  # noqa: ANN401
    """Library line `index`'s window from receiver `start`: its true attenuated M0 and M1 over
    the line's band (STD_SHARE of their velocity as their std) as PAC's curves file, and
    window.json saying the line, the window, its kind, the true ground under its middle and the
    depth its curves inform (half their longest wavelength)."""
    from sigpipe.base.acquisition import LinearAcquisition
    from sigpipe.base.coordinate import Coordinate
    from sigpipe.base.dispersion_curve import (
        DispersionCurve,
        DispersionCurves,
        Mode,
        VelocityType,
    )
    from sigpipe.dataio.dispersion.saving import save_dispersion_curves
    from sigpipe.synthetic.lines import Truth
    from sigpipe.synthetic.modes import GRID, path_slowness
    from sigpipe.synthetic.shots import attenuated_velocities, shifted_frequencies

    line, step = line_ground(spec)
    q = spec.content.q
    w = window_length(spec.receivers)
    x = (start + np.arange(w)) * spec.spacing_m
    band = spec.field.band if spec.field is not None else (spec.wavelet.fmin, spec.wavelet.fmax)
    low, high = max(band[0], float(GRID[0])), min(band[1], float(GRID[-1]))
    fs = np.geomspace(low, high, CURVE_POINTS)
    truth = Truth(line, q, step, {}, {}, frozenset())
    m1 = attenuated_velocities(
        1.0 / path_slowness(line, float(x[0]), float(x[-1]), 1, shifted_frequencies(fs, q), step),
        fs,
        q,
    )
    acquisition = LinearAcquisition(
        source=Coordinate(float(x[0]) - spec.spacing_m, 0.0, 0.0),
        receivers=tuple(Coordinate(float(xi), 0.0, 0.0) for xi in x),
    )
    curves: list[DispersionCurve] = []
    longest = 0.0
    for mode, vs in ((0, truth.m0_under(float(x[0]), float(x[-1]), fs)), (1, m1)):
        held = np.isfinite(vs)
        if held.sum() < 3:  # a mode the band barely holds is not picked
            continue
        curves.append(
            DispersionCurve(
                fs=fs[held],
                vs=vs[held],
                mode=Mode("M", mode),
                acquisition=acquisition,
                vs_err=STD_SHARE * vs[held],
                type=VelocityType.PHASE,
            )
        )
        longest = max(longest, float(np.max(vs[held] / fs[held])))
    folder = out_dir / "synthetic" / f"{index}_{x[0]:g}"
    folder.mkdir(parents=True, exist_ok=True)
    save_dispersion_curves(DispersionCurves(dispersion_curves=tuple(curves)), folder / CURVES_FILE)
    ground = line.at(float(x[0] + x[-1]) / 2)
    facts = {
        "line": index,
        "kind": kind,
        "family": spec.family.value,
        "lateral": spec.lateral.value,
        "q": q,
        "x_m": [float(x[0]), float(x[-1])],
        "band_hz": [low, high],
        "informed_m": longest / 2,
        "true_ground": {
            "thickness": list(ground.thickness),
            "vs": list(ground.vs),
            "vp": list(ground.vp),
            "rho": list(ground.rho),
        },
    }
    (folder / "window.json").write_text(json.dumps(facts, indent=1))
    return folder


def _modes_of(folder: Path) -> list[int]:
    """The modes a window's curves file holds."""
    lines = (folder / CURVES_FILE).read_text().splitlines()
    return sorted(
        {int(line.split(",")[-1].strip(" )")) for line in lines if line.startswith("mode:")}
    )


def invert_one(folder: Path, out: Path, seed: int) -> None:
    """Invert `folder`'s curves (every mode it holds), PAC's defaults, CHAIN_JOBS chains seeded
    with `seed`, PAC's files into `out`, and its summary: the wall time, the best model's misfit,
    and the median and best models' layers (this process's switch already set)."""
    from sigpipe.base.dispersion_curve import Mode
    from sigpipe.masw.inversion import InversionParameters, invert_window

    modes = [Mode("M", mode) for mode in _modes_of(folder)]
    begun = time.perf_counter()
    result = invert_window(folder, InversionParameters(), modes, CHAIN_JOBS, out, seed)
    seconds = time.perf_counter() - begun
    summary = {
        "seconds": seconds,
        "search": os.environ.get("SIGPIPE_CORE_SEARCH", "count"),
        "best_misfit_m_s": float(np.min(result.misfits)),
        "models": {
            name: {"thickness_m": list(model.thicknesses), "vs_m_s": list(model.vs_s)}
            for name, model in (("median", result.median), ("best", result.best))
        },
    }
    (out / SUMMARY).write_text(json.dumps(summary, indent=1))


def measure_models(folder: Path) -> dict[str, float | None]:
    """Under this process's search, the inversion's own misfit (RMS, m/s: its averaged curves, its
    Vp/Vs and density) of each run's best model, and of the truth on a synthetic window; None
    where a mode does not exist over its curve's band."""
    from sigpipe.algorithms.inversion.rayleigh.seismic.data import (
        HALF_SPACE_M,
        curves_of,
        phase_velocities,
        rms,
    )
    from sigpipe.dataio.dispersion.loading import load_dispersion_curves
    from sigpipe.masw.inversion.window import VP_VS_RATIO

    curves = curves_of(list(load_dispersion_curves([folder / CURVES_FILE])[0]))
    models = {
        name: json.loads((folder / "runs" / name / SUMMARY).read_text())["models"]["best"]
        for name, _, _ in RUNS
    }
    truth = json.loads((folder / "window.json").read_text()).get("true_ground")
    if truth is not None:
        models["truth"] = {"thickness_m": truth["thickness"], "vs_m_s": truth["vs"]}
    measured: dict[str, float | None] = {}
    for name, model in models.items():
        thickness = np.asarray(model["thickness_m"], dtype=np.float64)
        thickness[-1] = HALF_SPACE_M
        predicted = phase_velocities(curves, thickness, np.asarray(model["vs_m_s"]), VP_VS_RATIO)
        measured[name] = None if predicted is None else rms(curves, predicted)
    return measured


def _run_missing(windows: list[Path]) -> None:
    """Every run of `windows` (RUNS) that has no summary yet, RUNS_AT_ONCE at a time, each in a
    process of its own under its search's switch: a window's three runs together on a fresh
    start, and runs taken up again (another core, say) as many at once, so that every run's time
    is taken under the same load."""
    pending = [
        (folder, name, search, seed)
        for folder in windows
        for name, search, seed in RUNS
        if not (folder / "runs" / name / SUMMARY).exists()
    ]
    for start in range(0, len(pending), RUNS_AT_ONCE):
        batch = pending[start : start + RUNS_AT_ONCE]
        begun = time.perf_counter()
        started: list[subprocess.Popen[bytes]] = []
        for folder, name, search, seed in batch:
            out = folder / "runs" / name
            out.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, SIGPIPE_CORE_SEARCH=search)
            command = [sys.executable, str(SCRIPT), "_invert", str(folder), str(out), str(seed)]
            with (out / "process.log").open("wb") as log:
                started.append(
                    subprocess.Popen(
                        command, env=env, cwd=SCRIPT.parents[1], stdout=log, stderr=log
                    )
                )
        for process in started:
            process.wait()
        runs = ", ".join(f"{folder.name}/{name}" for folder, name, _, _ in batch)
        print(
            f"{start + len(batch)}/{len(pending)} {runs}: {time.perf_counter() - begun:.0f} s",
            flush=True,
        )


def _vs_at(model: dict[str, list[float]], depths: np.ndarray) -> np.ndarray:
    """A layered model's Vs (m/s) at `depths` (m): each layer's down to its base, the half-space's
    below the last."""
    interfaces = np.cumsum(model["thickness_m"][:-1])
    return np.asarray(model["vs_m_s"])[np.searchsorted(interfaces, depths, side="right")]


def _informed_m(folder: Path) -> float:
    """Half the longest wavelength a window's curves hold (m): the depth they inform."""
    pairs = [
        line.split(",")
        for line in (folder / CURVES_FILE).read_text().splitlines()
        if line[:1].isdigit()
    ]
    return max(float(v) / float(f) for f, v, *_ in pairs) / 2


def _window_report(folder: Path) -> dict[str, Any]:
    """A window's runs: each one's time, misfit and models at depth (and Vs score against the
    truth on a synthetic window), the old runs' spread and the new run's difference from them,
    each best model's (and the truth's) misfit by either search, and the old runs whose fit holds
    only on the old search's labels."""
    from sigpipe.synthetic.grounds import Ground
    from sigpipe.synthetic.scoring import vs_score

    facts = json.loads((folder / "window.json").read_text())
    informed = facts.get("informed_m") or _informed_m(folder)
    depths = np.arange(0.0, informed + 1e-9, DEPTH_STEP_M)
    runs: dict[str, Any] = {}
    medians: dict[str, np.ndarray] = {}
    for name, _, _ in RUNS:
        summary = json.loads((folder / "runs" / name / SUMMARY).read_text())
        medians[name] = _vs_at(summary["models"]["median"], depths)
        run = {
            "seconds": summary["seconds"],
            "best_misfit_m_s": summary["best_misfit_m_s"],
            "median_vs_m_s": medians[name].round(1).tolist(),
            "best_vs_m_s": _vs_at(summary["models"]["best"], depths).round(1).tolist(),
        }
        if "true_ground" in facts:
            true = Ground(**{k: tuple(v) for k, v in facts["true_ground"].items()})
            run["vs_score_median"] = vs_score(depths, medians[name], true, informed)
            best = np.asarray(run["best_vs_m_s"])
            run["vs_score_best"] = vs_score(depths, best, true, informed)
        runs[name] = run

    def apart(a: str, b: str) -> float:
        return float(np.median(np.abs(medians[a] / medians[b] - 1)))

    spread, difference = apart("old_2027", "old_2026"), apart("new_2026", "old_2026")
    old_seconds = (runs["old_2026"]["seconds"] + runs["old_2027"]["seconds"]) / 2
    by_search = {
        search: json.loads((folder / MEASURED.format(search)).read_text()) for search in SEARCHES
    }
    on_own_labels = [
        name
        for name in ("old_2026", "old_2027")
        if by_search["count"][name] is None
        or by_search["count"][name] > OWN_LABELS * by_search["tracked"][name]
    ]
    return {
        "folder": str(folder.relative_to(folder.parents[1])),
        "facts": {k: v for k, v in facts.items() if k != "selected_files"},
        "informed_m": informed,
        "depths_m": [0.0, float(depths[-1]), DEPTH_STEP_M],
        "runs": runs,
        "old_spread": spread,
        "new_difference": difference,
        "beyond_chance": difference > max(BEYOND * spread, FLOOR),
        "misfit_spread": abs(
            runs["old_2027"]["best_misfit_m_s"] - runs["old_2026"]["best_misfit_m_s"]
        ),
        "misfit_difference": runs["new_2026"]["best_misfit_m_s"]
        - runs["old_2026"]["best_misfit_m_s"],
        "time_ratio_new_old": runs["new_2026"]["seconds"] / old_seconds,
        "time_ratio_old_old": runs["old_2027"]["seconds"] / runs["old_2026"]["seconds"],
        "misfit_by_search": by_search,
        "old_fits_on_own_labels": on_own_labels,
    }


def _draw_window(report: dict[str, Any], out: Path) -> None:
    """A window's three median models against depth, with the truth on a synthetic window."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    low, high, step = report["depths_m"]
    depths = np.arange(low, high + 1e-9, step)
    figure, ax = plt.subplots(figsize=(5, 6))
    styles = {
        "old_2026": ("tab:red", "-"),
        "old_2027": ("tab:orange", "--"),
        "new_2026": ("tab:blue", "-"),
    }
    for name, run in report["runs"].items():
        color, line = styles[name]
        ax.step(
            run["median_vs_m_s"],
            depths,
            where="post",
            color=color,
            linestyle=line,
            label=name.replace("_", " seed "),
        )
    truth = report["facts"].get("true_ground")
    if truth is not None:
        interfaces = np.cumsum(truth["thickness"][:-1])
        vs = np.asarray(truth["vs"])[np.searchsorted(interfaces, depths, side="right")]
        ax.step(vs, depths, where="post", color="black", linewidth=2.2, alpha=0.5, label="truth")
    ax.invert_yaxis()
    ax.set(xlabel="Vs (m/s)", ylabel="depth (m)", title=report["folder"])
    ax.legend(fontsize=8, loc="lower left")
    figure.tight_layout()
    figure.savefig(out, dpi=110)
    plt.close(figure)


def inversions(out_dir: Path) -> None:
    """Choose the windows (`p2_windows`, `synthetic_windows`), run their RUNS (`_run_missing`),
    then write `inversions.json` and `inversion_*.png` to `out_dir`: per window its
    runs, the old runs' spread and the new run's difference, and its models measured by either
    search (each in a process of its own); over all, the time ratio new against old against
    SPEED_TARGET and against the old runs' own, the windows beyond chance and those where an old
    fit holds only on the old search's labels."""
    windows = p2_windows(out_dir) + synthetic_windows(out_dir)
    _run_missing(windows)
    for search in SEARCHES:
        unmeasured = [str(f) for f in windows if not (f / MEASURED.format(search)).exists()]
        if unmeasured:
            _in_own_process(["_measure", *unmeasured], search)
    reports = [_window_report(folder) for folder in windows]
    for report in reports:
        _draw_window(report, out_dir / f"inversion_{report['folder'].replace('/', '_')}.png")

    def seconds(name: str, kind: str | None = None) -> float:
        return sum(
            r["runs"][name]["seconds"]
            for r in reports
            if kind is None or r["folder"].startswith(kind)
        )

    summary = {
        "windows": len(reports),
        "time_ratio_new_old": seconds("new_2026")
        / ((seconds("old_2026") + seconds("old_2027")) / 2),
        "time_ratio_old_old": seconds("old_2027") / seconds("old_2026"),
        "speed_target": SPEED_TARGET,
        "by_kind": {
            kind: seconds("new_2026", kind)
            / ((seconds("old_2026", kind) + seconds("old_2027", kind)) / 2)
            for kind in ("p2", "synthetic")
        },
        "median_old_spread": float(np.median([r["old_spread"] for r in reports])),
        "median_new_difference": float(np.median([r["new_difference"] for r in reports])),
        "beyond_chance": [r["folder"] for r in reports if r["beyond_chance"]],
        "old_fits_on_own_labels": [r["folder"] for r in reports if r["old_fits_on_own_labels"]],
    }
    (out_dir / "inversions.json").write_text(
        json.dumps({"summary": summary, "windows": reports}, indent=1)
    )
    print(json.dumps(summary, indent=1))


def _in_own_process(arguments: list[str], method: str) -> None:
    """This script with `arguments`, in a process of its own: under SIGPIPE_CORE_SEARCH=tracked
    for the tracked search, under `uv run --with disba` for disba."""
    env = dict(os.environ)
    env.pop("SIGPIPE_CORE_SEARCH", None)
    if method.startswith("tracked"):
        env["SIGPIPE_CORE_SEARCH"] = "tracked"
    command = [sys.executable, str(SCRIPT), *arguments]
    if method == "disba":
        command = ["uv", "run", "--no-sync", "--with", "disba", "python", *command[1:]]
    subprocess.run(command, env=env, check=True, cwd=SCRIPT.parents[1])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="The core's root count against the tracked search."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("speed", "time the searches"),
        ("curves", "compare their curves"),
        ("inversions", "invert windows with each"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("--out", type=Path, required=True)
        if name == "curves":
            command.add_argument("--library", action="store_true", help="the library's grounds too")
    inverter = commands.add_parser("_invert", help=argparse.SUPPRESS)  # a run's own process
    inverter.add_argument("folder", type=Path)
    inverter.add_argument("out", type=Path)
    inverter.add_argument("seed", type=int)
    measurer = commands.add_parser("_measure", help=argparse.SUPPRESS)  # a search's own process
    measurer.add_argument("folders", type=Path, nargs="+")
    timer = commands.add_parser("_time", help=argparse.SUPPRESS)  # a method's own process
    timer.add_argument("method")
    timer.add_argument("setting")
    timer.add_argument("grounds", type=Path)
    timer.add_argument("out", type=Path)
    computer = commands.add_parser("_curves", help=argparse.SUPPRESS)
    computer.add_argument("method")
    computer.add_argument("grounds", type=Path)
    computer.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "speed":
        speed(args.out)
    elif args.command == "curves":
        curves(args.out, args.library)
    elif args.command == "inversions":
        inversions(args.out)
    elif args.command == "_invert":
        invert_one(args.folder, args.out, args.seed)
    elif args.command == "_measure":
        search = os.environ.get("SIGPIPE_CORE_SEARCH", "count")
        for folder in args.folders:
            measured = measure_models(folder)
            (folder / MEASURED.format(search)).write_text(json.dumps(measured, indent=1))
    elif args.command == "_time":
        time_method(args.method, args.setting, json.loads(args.grounds.read_text()), args.out)
    else:
        compute_curves(args.method, json.loads(args.grounds.read_text()), args.out)


if __name__ == "__main__":
    main()
