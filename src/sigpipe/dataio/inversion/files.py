"""A window's inversion as saved beside its curves: the values every window is inverted with, and
its one file, the result (an InversionResult, HDF5), its report and chains beside it."""

from pathlib import Path

from sigpipe.objects.inversion import InversionResult
from sigpipe.objects.report import InversionMeasures, ModelReport, report_path, reported

RESULT_FILE = "SeismicInversion_Result_0000.hdf5"


def load_result(folder: Path) -> InversionResult | None:
    """The inversion saved in window folder `folder`; None when it holds none. Raises OSError when
    its file cannot be read and ValueError when it holds no inversion (InversionResult.load)."""
    path = folder / RESULT_FILE
    if not path.exists():
        return None
    return InversionResult.load(path)


def load_inversion_measures(folder: Path) -> InversionMeasures | None:
    """What the report saved with the inversion in window folder `folder` says of its models;
    None when it holds none, or its result was written again since (reported)."""
    path = folder / RESULT_FILE
    return ModelReport.load(report_path(path)).inversion if reported(path) else None
