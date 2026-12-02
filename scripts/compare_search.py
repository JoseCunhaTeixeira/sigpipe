"""The core's root count against the tracked search it replaces (the step 0 follow-up's
comparison): `speed` times them, beside disba and the thin-layer method.

Each search runs in a process of its own, this script itself with SIGPIPE_CORE_SEARCH set, since
the core reads that switch once a process. disba runs in one under `uv run --with disba`, so
sigpipe's dependencies stay as they are.

    uv run --no-sync python scripts/compare_search.py speed --out COMPARISON
"""

import argparse
import contextlib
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


def calls(method: str, modes: list[int]) -> dict[str, Call]:
    """What `method` times, by name ("M0", "M1", … for a call a mode, "all" for every mode at
    once), each taking the periods (increasing) and the ground's columns."""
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
    if method == "count" and len(modes) == 3:  # the synthetic lines read every mode at once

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
    timed = calls(method, chosen["modes"])
    result: dict[str, dict[str, list[float]]] = {}
    for name, grounds in sets.items():
        result[name] = {key: [] for key in timed}
        for ground in grounds:
            t, a, b, r = (
                np.asarray(ground[key], dtype=np.float64)
                for key in ("thickness_km", "vp_km_s", "vs_km_s", "rho_g_cm3")
            )
            for key, call in timed.items():
                result[name][key].append(_median_us(call, periods, (t, a, b, r)))
    out.write_text(json.dumps(result))


def _median_us(call: Call, periods: np.ndarray, columns: Columns) -> float:
    """The median time of `call` (µs) over REPEATS calls, after one not timed. A call the search
    refuses (an error) is timed as it went."""
    times: list[float] = []
    for repeat in range(REPEATS + 1):
        start = time.perf_counter_ns()
        with contextlib.suppress(Exception):  # a refused curve still took its time
            call(periods, columns)
        if repeat:
            times.append((time.perf_counter_ns() - start) / 1000.0)
    return statistics.median(times)


def run_method(method: str, setting: str, grounds_file: Path, work: Path) -> dict[str, Any]:
    """`method`'s times in `setting`, from a process of its own."""
    out = work / f"{setting}_{method}.json"
    env = dict(os.environ)
    env.pop("SIGPIPE_CORE_SEARCH", None)
    if method.startswith("tracked"):
        env["SIGPIPE_CORE_SEARCH"] = "tracked"
    command = [sys.executable, str(SCRIPT), "_time", method, setting, str(grounds_file), str(out)]
    if method == "disba":
        command = ["uv", "run", "--no-sync", "--with", "disba", "python", *command[1:]]
    subprocess.run(command, env=env, check=True, cwd=SCRIPT.parents[1])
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
    }
    with tempfile.TemporaryDirectory(dir=Path.home() / "tmp") as scratch:
        work = Path(scratch)
        grounds_file = work / "grounds.json"
        grounds_file.write_text(json.dumps(sets))
        for setting, methods in METHODS.items():
            times = {method: run_method(method, setting, grounds_file, work) for method in methods}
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="The core's root count against the tracked search."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    speed_parser = commands.add_parser("speed", help="time the searches and write speed.json")
    speed_parser.add_argument("--out", type=Path, required=True)
    worker = commands.add_parser("_time", help=argparse.SUPPRESS)  # a method's own process
    worker.add_argument("method")
    worker.add_argument("setting")
    worker.add_argument("grounds", type=Path)
    worker.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "speed":
        speed(args.out)
    else:
        time_method(args.method, args.setting, json.loads(args.grounds.read_text()), args.out)


if __name__ == "__main__":
    main()
