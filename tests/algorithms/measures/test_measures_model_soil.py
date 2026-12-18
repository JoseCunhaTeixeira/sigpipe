"""The measures of an inverted model and of a soil column: what each describes (the fit, the
chains, the model, the soil column), what it covers, and the limits it is judged against."""

from typing import Literal

import pytest

from sigpipe.algorithms.measures.model import measure_model
from sigpipe.algorithms.measures.soil import measure_soil
from sigpipe.objects.inversion.inversion import ModelName
from sigpipe.objects.measures.limits import ModelLimits, SoilLimits
from sigpipe.objects.measures.report import (
    BandFit,
    BoundFraction,
    InversionMeasures,
    ModelFit,
    PetroMeasures,
)


def _fit(
    model: ModelName | Literal["petro"], normalized_rms: tuple[float | None, ...], missing: int = 0
) -> ModelFit:
    """A fit by band, short wavelengths first (None: no point to weigh in that band)."""
    bands = tuple(
        BandFit(
            wavelength_band_m=(2.0 * i + 2, 2.0 * i + 4),
            point_count=5,
            normalized_rms=value,
            residual=None if value is None else 0.01 * value,
        )
        for i, value in enumerate(normalized_rms)
    )
    known = [value for value in normalized_rms if value is not None]
    return ModelFit(
        model=model,
        normalized_rms=max(known) if known else None,
        missing_point_count=missing,
        bands=bands,
        lowest_missing_frequency_hz=None,
    )


def _measures(**changes: object) -> InversionMeasures:
    """Four chains, watched at two depths: thick1 disagrees, but it is not watched."""
    measures = InversionMeasures(
        fits=(_fit("ensemble", (0.8, None, 1.2)), _fit("median", (0.9, 1.0, 1.1))),
        rhats={
            "shear_velocity_m_per_s_at_1_m": 1.02,
            "shear_velocity_m_per_s_at_3_m": 1.05,
            "thickness_m_of_layer_1": 1.6,
        },
        watched_series=("shear_velocity_m_per_s_at_1_m", "shear_velocity_m_per_s_at_3_m"),
        effective_sample_sizes={
            "shear_velocity_m_per_s_at_1_m": 420.0,
            "shear_velocity_m_per_s_at_3_m": 310.0,
            "thickness_m_of_layer_1": 12.0,
        },
        autocorrelations={
            "shear_velocity_m_per_s_at_1_m": 0.4,
            "shear_velocity_m_per_s_at_3_m": 0.6,
        },
        acceptance_fractions=(0.18, 0.22, 0.26, 0.35),
        percentiles={},
        chain_sample_count=250,
        bound_fractions=(
            BoundFraction(
                parameter="shear_velocity_m_per_s_of_layer_2",
                bound="max",
                value=500.0,
                fraction=0.15,
            ),
        ),
        informed_depth_m=6.0,
        max_depth_m=12.0,
        depths_m=(1.0, 3.0),
        shear_velocities_m_per_s=(150.0, 220.0),
        layered_shear_velocities_m_per_s=(150.0, 155.0, 300.0),
        layered_interface_depths_m=(2.0, 5.0),
        interface_fractions=(),
        mode_checks=(),
    )
    return measures.model_copy(update=changes)


def test_a_models_measures_say_what_they_describe() -> None:
    measured = _measures()
    report = measure_model(measured, ModelLimits(), depth_m=10.0, free=False)

    # The report holds the inversion it judged.
    assert report.inversion.model_dump_json() == measured.model_dump_json()
    measures = {measure.name: measure for measure in report.measures}

    assert {name for name, one in measures.items() if one.of == "fit"} == {
        "normalized_rms_short",
        "normalized_rms_middle",
        "normalized_rms_long",
        "residual_short",
        "residual_middle",
        "residual_long",
        "normalized_rms_layered",
    }
    assert {name for name, one in measures.items() if one.of == "chains"} == {
        "rhat",
        "ess",
        "autocorrelation",
        "acceptance",
        "sample_count_per_chain",
        "at_bound",
    }
    assert {name for name, one in measures.items() if one.of == "model"} == {
        "informed_depth_m",
        "contrast",
    }
    assert all(measure.over for measure in report.measures)
    # Each says its kind: a page reads it, never a list of the measures by name.
    assert {name: one.kind for name, one in measures.items() if one.kind != "number"} == {
        "residual_short": "fraction",
        "residual_middle": "fraction",
        "residual_long": "fraction",
        "acceptance": "fraction",
        "at_bound": "fraction",
        "informed_depth_m": "whole_model",
        "contrast": "fraction",
    }
    # A band with no point to weigh is not measured: the others judge.
    assert (
        measures["normalized_rms_middle"].value is None and measures["normalized_rms_middle"].passed
    )
    # The chains are judged on the depths watched only.
    assert measures["rhat"].value == 1.05 and measures["ess"].value == 310.0
    assert not measures["at_bound"].passed
    # The layers given: the acceptance reported, the depth informed judged (6 m of 8).
    assert measures["acceptance"].threshold is None
    assert not measures["informed_depth_m"].passed and not report.informed
    # 150 and 155 m/s are 3.3 % apart: under 5 %, one layer.
    assert measures["contrast"].value == 0.033 and not measures["contrast"].passed


def test_when_the_data_choose_the_layers_the_acceptance_is_judged_in_its_band() -> None:
    report = measure_model(_measures(), ModelLimits(), depth_m=10.0, free=True)
    acceptance = [one for one in report.measures if one.name == "acceptance"]

    # A floor and a ceiling on the chains' median, 0.24.
    assert [(one.bound, one.threshold, one.passed) for one in acceptance] == [
        ("min", 0.2, True),
        ("max", 0.3, True),
    ]
    # The deepest allowed is the curve's reach: the depth informed reported, not judged, so with
    # no limit to read beside it.
    (depth_m,) = [one for one in report.measures if one.name == "informed_depth_m"]
    assert depth_m.passed and not report.informed
    assert depth_m.threshold is None and depth_m.bound is None


def test_when_the_data_choose_the_layers_their_contrast_is_reported_not_judged() -> None:
    # The chains chose how many layers: two alike in the layered median are not one layer too
    # many, as where the layers are given.
    report = measure_model(_measures(), ModelLimits(), depth_m=10.0, free=True)

    (contrast,) = [one for one in report.measures if one.name == "contrast"]
    assert contrast.value == 0.033 and contrast.passed
    assert contrast.threshold is None and contrast.bound is None
    assert report.least_contrast == pytest.approx(0.033, abs=1e-3)


def test_a_soil_columns_fit_is_judged_by_band_and_its_water_table_reported() -> None:
    petro = PetroMeasures(
        silex_model="silex",
        fit=_fit("petro", (0.5, 2.5, None)),
        water_table_depth_m=1.8,
        depths_m=(),
        shear_velocities_m_per_s=(),
        low_frequency_extension_hz=3.0,
        high_frequency_extension_hz=0.0,
    )
    report = measure_soil(petro, SoilLimits())
    measures = {measure.name: measure for measure in report.measures}

    # The report holds the soil column it judged.
    assert report.petro.model_dump_json() == petro.model_dump_json()

    assert [name for name, one in measures.items() if one.of == "fit"] == [
        "normalized_rms_short",
        "normalized_rms_middle",
        "normalized_rms_long",
        "residual_short",
        "residual_middle",
        "residual_long",
    ]
    assert not measures["normalized_rms_middle"].passed and measures["normalized_rms_long"].passed
    water = measures["water_table_depth_m"]
    assert water.of == "soil" and water.value == 1.8 and water.unit == "m"
    assert water.threshold is None and water.passed
    # How far the pick was extended to the model's band at each end, reported.
    assert [
        (one.value, one.unit, one.of, one.threshold, one.passed)
        for one in (measures["low_frequency_extension_hz"], measures["high_frequency_extension_hz"])
    ] == [(3.0, "Hz", "soil", None, True), (0.0, "Hz", "soil", None, True)]
    assert all(measure.over for measure in measures.values())
