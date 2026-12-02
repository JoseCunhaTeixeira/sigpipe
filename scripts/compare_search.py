"""The core's root count against the tracked search it replaces (the step 0 follow-up's
comparison): `speed` times them, beside disba and the thin-layer method; `curves` compares
their curves, and each with the thin-layer method.

Each search runs in a process of its own, this script itself with SIGPIPE_CORE_SEARCH set, since
the core reads that switch once a process. disba runs in one under `uv run --with disba`, so
sigpipe's dependencies stay as they are.

    uv run --no-sync python scripts/compare_search.py speed --out COMPARISON
    uv run --no-sync python scripts/compare_search.py curves --out COMPARISON
"""

import argparse
import importlib.util
import itertools
import json
import os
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


def ground_sets() -> dict[str, list[Layers]]:
    """50 draws of each family, and the crowded fixture's grounds, in the core's units."""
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
    return sets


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


CURVES_METHODS = ("count", "fine", "tracked@0.005", "tracked@0.0002", "thin_layers")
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
    """The highest mode compared: M5 on the fixture's crowded grounds, M2 on the families'."""
    return 5 if group == "fixture" else 2


def compute_curves(method: str, sets: dict[str, list[Layers]], out: Path) -> None:
    """Every ground's curves by `method` (this process's switch already set) on every axis, the
    thin-layer method's on GRID alone and with one mode more (the check's top gap): km/s by mode
    and by period (increasing), NaN where missing, into `out` (npz)."""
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
                if method == "thin_layers" and name != "grid":
                    continue
                periods = np.sort(1.0 / frequencies)
                if method in ("count", "fine"):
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


def curves(out_dir: Path) -> None:
    """Write `curves.json` and `curves_worst_*.png` to `out_dir`: old against new by pair, ground
    set, axis and mode (`_pairs`); each search against the thin-layer method on GRID, as its
    check judges (`_against`); and the six worst cases drawn."""
    sets = ground_sets()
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
        "against_thin_layers": _against(computed, sets),
        "worst": worst,
    }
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
    """The ground sets compared: the families pooled, and the fixture."""
    return {"families": [name for name in sets if name != "fixture"], "fixture": ["fixture"]}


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
    for name, text in (("speed", "time the searches"), ("curves", "compare their curves")):
        commands.add_parser(name, help=text).add_argument("--out", type=Path, required=True)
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
        curves(args.out)
    elif args.command == "_time":
        time_method(args.method, args.setting, json.loads(args.grounds.read_text()), args.out)
    else:
        compute_curves(args.method, json.loads(args.grounds.read_text()), args.out)


if __name__ == "__main__":
    main()
