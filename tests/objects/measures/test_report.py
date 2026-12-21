"""A unit's report: its measures and the numbers they were made of, each field named in full; a
report from before, under its old names, refused by name; saved beside its unit and read back
(report_path, reported)."""

import os
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from sigpipe.applications.profile.folder import STAGE_FILES
from sigpipe.objects.measures.report import (
    BandFit,
    InversionMeasures,
    Measure,
    ModelFit,
    ModelReport,
    SignalReport,
    report_path,
    reported,
)
from sigpipe.objects.model import Model

# Each kind of unit, the stage that writes it, and its report's name.
UNITS = (
    ("phase_shift", "Stream_0000.hdf5", "Stream_Report_0000.json"),
    ("phase_shift", "DispersionImage_0000.hdf5", "DispersionImage_Report_0000.json"),
    ("picking", "DispersionCurves_0000.json", "DispersionCurves_Report_0000.json"),
    ("inversion", "SeismicInversion_Samples_0000.npz", "SeismicInversion_Report_0000.json"),
    ("petro_inversion", "PetroInversion_Model_0000.json", "PetroInversion_Report_0000.json"),
)


def _refused(kind: type[Model], values: dict[str, Any]) -> list[tuple[int | str, ...]]:
    """The fields `kind` refuses in `values` as none of its own."""
    with pytest.raises(ValidationError) as raised:
        kind.model_validate(values)
    return [error["loc"] for error in raised.value.errors() if error["type"] == "extra_forbidden"]


def _inversion_measures() -> InversionMeasures:
    band = BandFit(wavelength_band_m=(2.0, 4.0), point_count=5, normalized_rms=0.8, residual=0.01)
    fit = ModelFit(
        model="ensemble",
        normalized_rms=0.8,
        missing_point_count=0,
        bands=(band,),
        lowest_missing_frequency_hz=None,
    )
    return InversionMeasures(
        fits=(fit,),
        rhats={"shear_velocity_m_per_s_at_1_m": 1.02},
        watched_series=("shear_velocity_m_per_s_at_1_m",),
        effective_sample_sizes={"shear_velocity_m_per_s_at_1_m": 420.0},
        autocorrelations={"shear_velocity_m_per_s_at_1_m": 0.4},
        acceptance_fractions=(0.22,),
        percentiles={"shear_velocity_m_per_s_at_1_m": (140.0, 150.0, 160.0)},
        chain_sample_count=250,
        bound_fractions=(),
        informed_depth_m=6.0,
        max_depth_m=12.0,
        depths_m=(1.0,),
        shear_velocities_m_per_s=(150.0,),
        layered_shear_velocities_m_per_s=(150.0, 300.0),
        layered_interface_depths_m=(2.0,),
        interface_fractions=(0.0, 0.5),
        mode_checks=(),
    )


def test_a_measure_leaves_what_it_describes_and_covers_unsaid_when_not_said() -> None:
    measure = Measure(name="snr_db", kind="number", value=12.0, passed=True, unit="dB")

    assert (measure.of, measure.over) == (None, None)
    assert Measure.model_validate_json(measure.model_dump_json()) == measure


def test_a_report_from_before_is_refused_by_name() -> None:
    snr = Measure(
        name="snr_db",
        kind="number",
        value=21.5,
        threshold=6.0,
        bound="min",
        passed=True,
        of="signal",
        unit="dB",
    )
    signal = SignalReport(measures=(snr,), usable_band_hz=(5.0, 42.0)).model_dump(mode="json")
    signal["band"] = signal.pop("usable_band_hz")
    assert _refused(SignalReport, signal) == [("band",)]

    measures = _inversion_measures().model_dump(mode="json")
    measures["useful_reference"] = "band past interfaces"
    assert _refused(InversionMeasures, measures) == [("useful_reference",)]


def _report() -> SignalReport:
    snr = Measure(
        name="snr_db",
        kind="number",
        value=21.5,
        threshold=6.0,
        bound="min",
        passed=True,
        of="signal",
        unit="dB",
    )
    return SignalReport(
        measures=(snr,),
        usable_band_hz=(5.0, 42.0),
        trace_distances_m=np.array([2.0, 4.0, 6.0]),
        # A noise-free trace's SNR is infinite, a dead one's undefined.
        trace_snrs_db=np.array([30.0, np.inf, np.nan]),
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


def test_a_model_report_reads_the_measures_it_holds() -> None:
    # Its depth informed is its inversion's measure, read, never held twice; the measures hold
    # the numbers they were made of, never a copy of the inversion's own (its steps).
    measures = _inversion_measures()
    report = ModelReport(
        measures=(),
        inversion=measures,
        worst_rhat=1.02,
        min_ess=420.0,
        median_acceptance_fraction=0.22,
        chains_agree=True,
        converged=True,
        model_depth_m=12.0,
        informed=True,
        least_contrast=0.67,
        least_contrast_layer=0,
        most_at_bound=None,
    )

    assert report.informed_depth_m == measures.informed_depth_m == 6.0
    assert _refused(ModelReport, report.model_dump() | {"informed_depth_m": 6.0}) == [
        ("informed_depth_m",)
    ]
    assert "step_sizes" not in InversionMeasures.model_fields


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


def test_a_curve_s_check_asks_the_points_a_pick_keeps() -> None:
    # The picker keeps MIN_POINT_COUNT points at least (finer where fewer): the check asks as many.
    from sigpipe.objects.dispersion.picking import MIN_POINT_COUNT
    from sigpipe.objects.measures.limits import CurveLimits

    assert CurveLimits().min_point_count == MIN_POINT_COUNT
