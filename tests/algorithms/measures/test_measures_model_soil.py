"""The measures of an inverted model and of a soil column: what each describes (the fit, the
chains, the model, the soil column), what it covers, and the limits it is judged against."""

from sigpipe.algorithms.measures.model import measure_model
from sigpipe.algorithms.measures.soil import measure_soil
from sigpipe.objects.measures.limits import ModelLimits, SoilLimits
from sigpipe.objects.measures.report import (
    BandFit,
    BoundShare,
    InversionMeasures,
    ModelFit,
    PetroMeasures,
)


def _fit(model: str, misfits: tuple[float | None, ...], missing: int = 0) -> ModelFit:
    """A fit by band, short wavelengths first (None: no point to weigh in that band)."""
    bands = tuple(
        BandFit(
            wavelength_band=(2.0 * i + 2, 2.0 * i + 4),
            point_count=5,
            misfit=misfit,
            residual=None if misfit is None else 0.01 * misfit,
        )
        for i, misfit in enumerate(misfits)
    )
    known = [misfit for misfit in misfits if misfit is not None]
    return ModelFit(
        model=model,
        misfit=max(known) if known else None,
        missing_point_count=missing,
        bands=bands,
        lowest_missing_frequency=None,
    )


def _measures(**changes: object) -> InversionMeasures:
    """Four chains, watched at two depths: thick1 disagrees, but it is not watched."""
    measures = InversionMeasures(
        fits=(_fit("ensemble", (0.8, None, 1.2)), _fit("median", (0.9, 1.0, 1.1))),
        rhats={"vs@1m": 1.02, "vs@3m": 1.05, "thick1": 1.6},
        watched_series=("vs@1m", "vs@3m"),
        effective_sample_sizes={"vs@1m": 420.0, "vs@3m": 310.0, "thick1": 12.0},
        autocorrelations={"vs@1m": 0.4, "vs@3m": 0.6},
        acceptance_rates=(18.0, 22.0, 26.0, 35.0),
        percentiles={},
        step_sizes={},
        chain_sample_count=250,
        bound_shares=(BoundShare(parameter="vs2", bound="max", value=500.0, share=0.15),),
        useful_depth=6.0,
        max_depth=12.0,
        depths=(1.0, 3.0),
        shear_velocities=(150.0, 220.0),
        layered_shear_velocities=(150.0, 155.0, 300.0),
        layered_interface_depths=(2.0, 5.0),
        interface_shares=(),
        mode_checks=(),
    )
    return measures.model_copy(update=changes)


def test_a_models_measures_say_what_they_describe() -> None:
    measured = _measures()
    report = measure_model(measured, ModelLimits(), depth=10.0, free=False)

    # The report holds the inversion it judged.
    assert report.inversion.model_dump_json() == measured.model_dump_json()
    measures = {measure.name: measure for measure in report.measures}

    assert {name for name, one in measures.items() if one.of == "fit"} == {
        "misfit_short",
        "misfit_middle",
        "misfit_long",
        "residual_short",
        "residual_middle",
        "residual_long",
        "misfit_layered",
    }
    assert {name for name, one in measures.items() if one.of == "chains"} == {
        "rhat",
        "ess",
        "autocorrelation",
        "acceptance",
        "samples_per_chain",
        "at_bound",
    }
    assert {name for name, one in measures.items() if one.of == "model"} == {
        "depth_informed",
        "contrast",
    }
    assert all(measure.over for measure in report.measures)
    # A band with no point to weigh is not measured: the others judge.
    assert measures["misfit_middle"].value is None and measures["misfit_middle"].passed
    # The chains are judged on the depths watched only.
    assert measures["rhat"].value == 1.05 and measures["ess"].value == 310.0
    assert not measures["at_bound"].passed
    # The layers given: the acceptance reported, the depth informed judged (6 m of 8).
    assert measures["acceptance"].threshold is None
    assert not measures["depth_informed"].passed and not report.informed
    # 150 and 155 m/s are 3.3 % apart: under 5 %, one layer.
    assert measures["contrast"].value == 3.3 and not measures["contrast"].passed


def test_when_the_data_choose_the_layers_the_acceptance_is_judged_in_its_band() -> None:
    report = measure_model(_measures(), ModelLimits(), depth=10.0, free=True)
    acceptance = [one for one in report.measures if one.name == "acceptance"]

    # A floor and a ceiling on the chains' median, 24 %.
    assert [(one.bound, one.threshold, one.passed) for one in acceptance] == [
        ("min", 20.0, True),
        ("max", 30.0, True),
    ]
    # The deepest allowed is the curve's reach: the depth informed reported, not judged.
    (depth,) = [one for one in report.measures if one.name == "depth_informed"]
    assert depth.passed and not report.informed


def test_a_soil_columns_fit_is_judged_by_band_and_its_water_table_reported() -> None:
    petro = PetroMeasures(
        silex_model="silex",
        fit=_fit("soil", (0.5, 2.5, None)),
        water_table_depth=1.8,
        depths=(),
        shear_velocities=(),
    )
    report = measure_soil(petro, SoilLimits())
    measures = {measure.name: measure for measure in report.measures}

    # The report holds the soil column it judged.
    assert report.petro.model_dump_json() == petro.model_dump_json()

    assert [name for name, one in measures.items() if one.of == "fit"] == [
        "misfit_short",
        "misfit_middle",
        "misfit_long",
        "residual_short",
        "residual_middle",
        "residual_long",
    ]
    assert not measures["misfit_middle"].passed and measures["misfit_long"].passed
    water = measures["water_table"]
    assert water.of == "soil" and water.value == 1.8 and water.unit == "m"
    assert water.threshold is None and water.passed
    assert all(measure.over for measure in measures.values())
