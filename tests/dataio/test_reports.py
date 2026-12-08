"""A unit's report saved beside it and read back (sigpipe.dataio.run.reports)."""

import os
from fnmatch import fnmatch
from pathlib import Path

import numpy as np
import pytest

from sigpipe.dataio.run.history import STAGE_FILES
from sigpipe.dataio.run.reports import report_path, reported
from sigpipe.objects.report import Measure, SignalReport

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
        usable_band=(5.0, 42.0),
        trace_distances=np.array([2.0, 4.0, 6.0]),
        # A noise-free trace's SNR is infinite, a dead one's undefined.
        trace_snrs_db=np.array([30.0, np.inf, np.nan]),
        reach=5.0,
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

    report.save(report_path(unit))
    back = SignalReport.load(report_path(unit))

    assert reported(unit) and back.model_dump_json() == report.model_dump_json()
    assert back.trace_snrs_db is not None
    np.testing.assert_array_equal(back.trace_snrs_db, [30.0, np.inf, np.nan])


def test_a_unit_without_its_report_or_written_after_it_is_not_reported(tmp_path: Path) -> None:
    unit = tmp_path / "Stream_0000.hdf5"
    assert not reported(unit)  # neither
    unit.write_bytes(b"")
    assert not reported(unit)  # no report
    _report().save(report_path(unit))
    assert reported(unit)

    # The unit written again after its report: the report is of the unit before.
    later = report_path(unit).stat().st_mtime_ns + 1_000_000
    os.utime(unit, ns=(later, later))

    assert not reported(unit)
