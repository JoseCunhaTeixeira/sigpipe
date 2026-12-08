"""Where a unit's report is in a run's folder: beside the unit, `<Kind>_Report_<index>.json`,
written by the function that writes the unit (`report.save(report_path(unit))`) and read by
whoever needs its checks (`SignalReport.load(report_path(unit))`, once `reported(unit)`)."""

from pathlib import Path


def report_path(unit: Path) -> Path:
    """Where the report of the unit in file `unit` is: beside it, named by the unit's kind and
    index, its name's first and last parts (Stream_0000.hdf5: Stream_Report_0000.json)."""
    parts = unit.stem.split("_")
    return unit.with_name(f"{parts[0]}_Report_{parts[-1]}.json")


def reported(unit: Path) -> bool:
    """Whether the unit in file `unit` holds its report: both saved, the report as new as the
    unit (not written again since)."""
    path = report_path(unit)
    return unit.exists() and path.exists() and path.stat().st_mtime_ns >= unit.stat().st_mtime_ns
