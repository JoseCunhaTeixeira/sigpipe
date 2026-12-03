"""Step 1's yardstick on the library: each line and its clean twin (sigpipe.synthetic.yardstick),
code's choices scored against them, and the bars' summary.

    uv run --no-sync python scripts/yardstick.py OUT [--lines 0,5,12] [--sample N] [--workers W]

writes OUT/lines/<index>.json (the line's yardstick and code's score, its twin's beside) and
OUT/summary.json: the shares of lines whose length, and of xmids whose shot range, meet the bars
(1.2 times the best's error; and the same or within 2 points), on the lines and on their twins.
The lines are made in scratch folders under OUT, each removed when its line is done.
"""

import argparse
import json
import math
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

from sigpipe.synthetic.library import library
from sigpipe.synthetic.lines import LineSpec, clean_twin
from sigpipe.synthetic.yardstick import CodeScore, LineYardstick, code_score, summary, yardstick

POINTS = 0.02  # the bar's other form: within 2 points of the best's error


def _stick(stick: LineYardstick) -> dict[str, Any]:
    return {
        "lengths": list(stick.lengths),
        "xmids": list(stick.xmids),
        "mean_errors": {str(n): sum(e) / len(e) for n, e in stick.errors.items()},
        "errors": {str(n): e for n, e in stick.errors.items()},
        "best_length": stick.best_length,
        "ranges": {k: [asdict(c) for c in v] for k, v in stick.ranges.items()},
        "sampled": stick.sampled,
    }


def _score(score: CodeScore) -> dict[str, Any]:
    finite = [r if math.isfinite(r) else None for r in score.range_ratios]
    return {**asdict(score), "range_ratios": finite}


def run_line(index: int, spec: LineSpec, out: Path, sample: int) -> dict[str, Any]:
    """The yardstick and code's score of the library's line `index` and of its twin."""
    started = time.perf_counter()
    scratch = out / "scratch" / str(index)
    scratch.mkdir(parents=True, exist_ok=True)
    found: dict[str, Any] = {"index": index, "mode": spec.mode, "family": spec.family.value,
                             "lateral": spec.lateral.value, "receivers": spec.receivers}  # fmt: skip
    for name, line_spec in (("line", spec), ("twin", clean_twin(spec))):
        stick = yardstick(line_spec, scratch, sample)
        found[name] = {
            "yardstick": _stick(stick),
            "code": _score(code_score(line_spec, stick, scratch)),
        }
    shutil.rmtree(scratch, ignore_errors=True)
    found["seconds"] = round(time.perf_counter() - started, 1)
    (out / "lines" / f"{index}.json").write_text(json.dumps(found))
    return found


def _scores(results: list[dict[str, Any]], name: str) -> list[CodeScore]:
    def back(score: dict[str, Any]) -> CodeScore:
        ratios = [math.inf if r is None else r for r in score["range_ratios"]]
        return CodeScore(
            score["length"], score["length_ratio"], ratios, tuple(score["length_errors"]),
            [tuple(pair) for pair in score["range_errors"]],
        )  # fmt: skip

    return [back(r[name]["code"]) for r in results]


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--lines", type=lambda s: [int(i) for i in s.split(",")], default=None)
    parser.add_argument("--sample", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    specs = library()
    chosen = args.lines if args.lines is not None else list(range(len(specs)))
    (args.out / "lines").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run_line, i, specs[i], args.out, args.sample) for i in chosen]
        results = []
        for future in futures:
            result = future.result()
            results.append(result)
            print(f"line {result['index']:3d} ({result['mode']}, {result['receivers']} receivers): "
                  f"{result['seconds']} s", flush=True)  # fmt: skip
    report = {
        "lines": len(results),
        "sample": args.sample,
        "seconds": {
            "sum": sum(r["seconds"] for r in results),
            "max": max(r["seconds"] for r in results),
        },
    }
    for name in ("line", "twin"):
        scores = _scores(results, name)
        report[name] = {"ratio": summary(scores), "ratio_or_points": summary(scores, points=POINTS)}
    (args.out / "summary.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
