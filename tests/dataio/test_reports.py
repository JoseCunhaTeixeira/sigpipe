"""A unit's report saved beside it and read back (sigpipe.dataio.run.reports)."""

import os
from fnmatch import fnmatch
from pathlib import Path

import numpy as np
import pytest

from sigpipe.algorithms.quality.measures import Measure, SignalReport
from sigpipe.dataio.run.history import STAGE_FILES
from sigpipe.dataio.run.reports import load_report, report_path, save_report

# Each kind of unit, the stage that writes it, and its report's name.
UNITS = (
    ("phase_shift", "Stream_0000.hdf5", "Stream_Report_0000.json"),
    ("phase_shift", "DispersionImage_0000.hdf5", "DispersionImage_Report_0000.json"),
    ("picking", "DispersionCurves_0000.json", "DispersionCurves_Report_0000.json"),
    ("inversion", "SeismicInversion_Samples_0000.npz", "SeismicInversion_Report_0000.json"),
    ("petro_inversion", "PetroInversion_Model_0000.json", "PetroInversion_Report_0000.json"),
)


def _report() -> SignalReport:
    snr = Measure(
        name="snr_db", value=21.5, threshold=6.0, bound="min", passed=True, of="signal", unit="dB"
    )
    return SignalReport(
        measures=(snr,),
        band=(5.0, 42.0),
        # A noise-free trace's SNR is infinite, a dead one's undefined.
        snrs=(np.array([2.0, 4.0, 6.0]), np.array([30.0, np.inf, np.nan])),
        reach_m=5.0,
    )


@pytest.mark.parametrize(("stage", "unit", "report"), UNITS)
def test_a_units_report_is_beside_it_and_goes_with_its_stage(
    stage: str, unit: str, report: str
) -> None:
    path = report_path(Path("xmid_12.5") / unit)

    assert path == Path("xmid_12.5") / report
    # A stage done again sets its reports aside with its other files.
    assert any(fnmatch(report, pattern) for pattern in STAGE_FILES[stage])  # pyright: ignore[reportArgumentType]


def test_a_report_is_read_back_as_it_was_saved(tmp_path: Path) -> None:
    unit = tmp_path / "Stream_0000.hdf5"
    unit.write_bytes(b"")
    report = _report()

    save_report(unit, report)
    back = load_report(unit, SignalReport)

    assert back is not None and back.model_dump_json() == report.model_dump_json()
    assert back.snrs is not None
    np.testing.assert_array_equal(back.snrs[1], [30.0, np.inf, np.nan])


def test_a_report_without_its_unit_or_older_than_it_is_none(tmp_path: Path) -> None:
    unit = tmp_path / "Stream_0000.hdf5"
    assert load_report(unit, SignalReport) is None  # neither
    unit.write_bytes(b"")
    assert load_report(unit, SignalReport) is None  # no report
    save_report(unit, _report())
    assert load_report(unit, SignalReport) is not None

    # The unit written again after its report: the report is of the unit before.
    later = report_path(unit).stat().st_mtime_ns + 1_000_000
    os.utime(unit, ns=(later, later))

    assert load_report(unit, SignalReport) is None
