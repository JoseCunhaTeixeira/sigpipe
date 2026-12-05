"""A unit's report beside it in a run's folder: `<Kind>_Report_<index>.json`, written by the
function that writes the unit, read by whoever needs its checks (sigpipe's Report)."""

from pathlib import Path

from sigpipe.algorithms.quality.measures import Report
from sigpipe.dataio.run.writing import write_atomic


def report_path(unit: Path) -> Path:
    """Where the report of the unit in file `unit` is: beside it, named by the unit's kind and
    index, its name's first and last parts (Stream_0000.hdf5: Stream_Report_0000.json)."""
    parts = unit.stem.split("_")
    return unit.with_name(f"{parts[0]}_Report_{parts[-1]}.json")


def save_report(unit: Path, report: Report) -> None:
    """`report` saved as the report of the unit in file `unit`, whole or not at all."""
    write_atomic(report_path(unit), report.model_dump_json(indent=2))


def load_report[R: Report](unit: Path, kind: type[R]) -> R | None:
    """The report of the unit in file `unit`, read as `kind`; None without the unit or its
    report, or when the report is older than the unit (the unit written again since)."""
    path = report_path(unit)
    if not unit.exists() or not path.exists():
        return None
    if path.stat().st_mtime_ns < unit.stat().st_mtime_ns:
        return None
    return kind.model_validate_json(path.read_text(encoding="utf-8"))
