"""A unit's report: its measures and the numbers they were made of, each field named in full; a
report from before, under its old names, refused by name."""

from typing import Any

import pytest
from pydantic import ValidationError

from sigpipe.objects.model import Model
from sigpipe.objects.report import (
    BandFit,
    InversionMeasures,
    Measure,
    ModelFit,
    SignalReport,
)


def _refused(kind: type[Model], values: dict[str, Any]) -> list[tuple[int | str, ...]]:
    """The fields `kind` refuses in `values` as none of its own."""
    with pytest.raises(ValidationError) as raised:
        kind.model_validate(values)
    return [error["loc"] for error in raised.value.errors() if error["type"] == "extra_forbidden"]


def _inversion_measures() -> InversionMeasures:
    band = BandFit(wavelength_band=(2.0, 4.0), point_count=5, misfit=0.8, residual=0.01)
    fit = ModelFit(
        model="ensemble",
        misfit=0.8,
        missing_point_count=0,
        bands=(band,),
        lowest_missing_frequency=None,
    )
    return InversionMeasures(
        fits=(fit,),
        rhats={"vs@1m": 1.02},
        watched_series=("vs@1m",),
        effective_sample_sizes={"vs@1m": 420.0},
        autocorrelations={"vs@1m": 0.4},
        acceptance_rates=(22.0,),
        percentiles={"vs@1m": (140.0, 150.0, 160.0)},
        step_sizes={"vs1": 5.0},
        chain_sample_count=250,
        bound_shares=(),
        useful_depth=6.0,
        max_depth=12.0,
        depths=(1.0,),
        shear_velocities=(150.0,),
        layered_shear_velocities=(150.0, 300.0),
        layered_interface_depths=(2.0,),
        interface_shares=(0.0, 0.5),
        mode_checks=(),
    )


def test_a_report_from_before_is_refused_by_name() -> None:
    snr = Measure(
        name="snr_db", value=21.5, threshold=6.0, bound="min", passed=True, of="signal", unit="dB"
    )
    signal = SignalReport(measures=(snr,), usable_band=(5.0, 42.0)).model_dump(mode="json")
    signal["band"] = signal.pop("usable_band")
    assert _refused(SignalReport, signal) == [("band",)]

    measures = _inversion_measures().model_dump(mode="json")
    measures["useful_reference"] = "band past interfaces"
    assert _refused(InversionMeasures, measures) == [("useful_reference",)]
