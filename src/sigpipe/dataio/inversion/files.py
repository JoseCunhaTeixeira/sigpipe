"""A window's inversion as saved beside its curves: the values every window is inverted with, and
its one file, the result (an InversionResult, HDF5), its report and chains beside it."""

from pathlib import Path

from sigpipe.objects.inversion import InversionResult

# The inversion's fixed values.
DEPTH_STEP = 0.01  # m
RESULT_FILE = "SeismicInversion_Result_0000.hdf5"


def load_result(folder: Path) -> InversionResult | None:
    """The inversion saved in window folder `folder`; None when it holds none. Raises OSError when
    its file cannot be read and ValueError when it holds no inversion (InversionResult.load)."""
    path = folder / RESULT_FILE
    if not path.exists():
        return None
    return InversionResult.load(path)
