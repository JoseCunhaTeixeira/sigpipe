"""How much the true M0 changes along the library's lines, against P2's picked M0: each line's
`m0_change` at 15 Hz under the sheets' windows (W receivers, one apart; scripts/synthetic_sheet.py),
from its ground as make_line draws it first (no record is made), and the same ratio of P2's picked
M0 at 15 Hz along its run, read only.

    uv run --no-sync python scripts/library_change.py OUT [--p2 RUN] [--workers N]

writes OUT/library_change.json (each line's change, by mode and lateral kind, the quartiles and
the shares past 1.5 and 2 times) and prints the summary.
"""

import argparse
import importlib.util
import json
import math
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path
from types import ModuleType

import numpy as np

from sigpipe.dataio.dispersion.loading import load_dispersion_curves
from sigpipe.synthetic.grounds import draw_line_ground
from sigpipe.synthetic.library import library
from sigpipe.synthetic.lines import LineSpec, Truth, path_step
from sigpipe.synthetic.scoring import m0_change

SCRIPT = Path(__file__).resolve()
P2_RUN = SCRIPT.parents[2] / "PAC" / "data" / "output" / "active_p2" / "20261201-123632-f14a"
FREQUENCY_HZ = 15.0


@cache
def _sheet_script() -> ModuleType:
    """scripts/synthetic_sheet.py, loaded once a process."""
    found = importlib.util.spec_from_file_location(
        "synthetic_sheet", SCRIPT.parent / "synthetic_sheet.py"
    )
    assert found is not None and found.loader is not None
    module = importlib.util.module_from_spec(found)
    found.loader.exec_module(module)
    return module


def _sheet_window(spec: LineSpec) -> int:
    """The sheets' window length for `spec` (scripts/synthetic_sheet.py's window_length)."""
    return _sheet_script().window_length(spec)


def line_change(spec: LineSpec) -> float:
    """`m0_change` at FREQUENCY_HZ of the line `spec` makes, from its ground alone: the first
    draws of make_line, then a truth with no shot."""
    rng = np.random.default_rng(spec.seed)
    receiver_x = np.arange(spec.receivers) * spec.spacing_m
    step_m = path_step(spec.spacing_m, spec.shots_between)
    ground = draw_line_ground(
        spec.family,
        spec.lateral,
        float(receiver_x[-1]),
        rng,
        water_table_m=spec.water_table_m,
        step_m=step_m,
    )
    truth = Truth(ground, spec.content.q, step_m, {}, {}, frozenset())
    return m0_change(truth, receiver_x, _sheet_window(spec), FREQUENCY_HZ)


def p2_change(run: Path) -> float:
    """The largest over the smallest of the run's picked M0 at FREQUENCY_HZ, over its xmids that
    picked it there."""
    values = []
    for path in sorted(run.glob("xmid_*/DispersionCurves_0000.csv")):
        for curve in load_dispersion_curves([path])[0]:
            fs, vs = np.asarray(curve.fs, dtype=float), np.asarray(curve.vs, dtype=float)
            order = np.argsort(fs)
            fs, vs = fs[order], vs[order]
            if curve.mode.number == 0 and fs[0] <= FREQUENCY_HZ <= fs[-1]:
                values.append(float(np.interp(FREQUENCY_HZ, fs, vs)))
    return max(values) / min(values) if values else math.nan


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--p2", type=Path, default=P2_RUN)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    specs = library()
    with ProcessPoolExecutor(args.workers) as pool:
        changes = list(pool.map(line_change, specs, chunksize=4))
    finite = np.array([c for c in changes if math.isfinite(c)])
    by_kind: dict[str, list[float]] = {}
    for spec, change in zip(specs, changes, strict=True):
        by_kind.setdefault(f"{spec.mode}/{spec.lateral.value}", []).append(change)
    summary = {
        "frequency_hz": FREQUENCY_HZ,
        "lines": len(specs),
        "quartiles": np.quantile(finite, [0.0, 0.25, 0.5, 0.75, 1.0]).round(3).tolist(),
        "share_past_1_5": float(np.mean(finite > 1.5)),
        "share_past_2": float(np.mean(finite > 2.0)),
        "median_by_kind": {k: float(np.nanmedian(v)) for k, v in sorted(by_kind.items())},
        "p2": p2_change(args.p2) if args.p2.exists() else math.nan,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"summary": summary, "lines": [[i, c] for i, c in enumerate(changes)]}
    (args.out / "library_change.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
