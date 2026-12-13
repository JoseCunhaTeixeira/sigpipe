"""A stream's spectra (TraceSpectra): a spectrum a position, the band drawn over them, written as
HDF5 and read back by value."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from sigpipe.objects.records.spectra import TraceSpectra


def _spectra(**changes: Any) -> TraceSpectra:  # noqa: ANN401 - a field's value of any kind
    values: dict[str, Any] = {
        "positions_m": np.array([1.0, 2.0]),
        "frequencies_hz": np.array([0.0, 50.0, 100.0]),
        "amplitudes": np.array([[0.0, 1.0, 0.5], [1.0, 0.25, 0.0]], dtype=np.float32),
        "min_frequency_hz": 5.0,
        "max_frequency_hz": 80.0,
    }
    return TraceSpectra(**(values | changes))


@pytest.mark.parametrize("band", [{}, {"min_frequency_hz": None, "max_frequency_hz": None}])
def test_trace_spectra_are_saved_and_loaded_by_value(tmp_path: Path, band: dict[str, Any]) -> None:
    spectra = _spectra(**band)
    spectra.save(tmp_path / "TraceSpectra_0000.hdf5")
    assert TraceSpectra.load(tmp_path / "TraceSpectra_0000.hdf5") == spectra


def test_trace_spectra_hold_a_spectrum_a_position() -> None:
    with pytest.raises(ValidationError, match=r"positions by frequencies, \(2, 3\)\. Got \(2, 2\)"):
        _spectra(amplitudes=np.zeros((2, 2), dtype=np.float32))


@pytest.mark.parametrize(
    ("band", "said"),
    [
        (
            {"max_frequency_hz": None},
            "needs both min_frequency_hz and max_frequency_hz, or neither",
        ),
        (
            {"min_frequency_hz": 80.0, "max_frequency_hz": 5.0},
            r"max_frequency_hz \(5\) must be greater than min_frequency_hz \(80\)",
        ),
    ],
    ids=["half a band", "a band upside down"],
)
def test_a_band_is_both_its_bounds_in_order_or_none(band: dict[str, Any], said: str) -> None:
    with pytest.raises(ValidationError, match=said):
        _spectra(**band)
