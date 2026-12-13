"""The forward steps (sigpipe.pipelines.steps.forward): a column's curve of the mode, wave and
velocity type asked, by the forward method asked (ModeCurve), a soil column's through its elastic
one (ElasticColumn), inverted back by the inversion's steps; a column saved by a pipeline's Save,
loaded back by itself."""

from pathlib import Path
from typing import Literal, override

import numpy as np
import pytest
from layered_grounds import ratio_column

from sigpipe.algorithms.forward.dispersion.seismic import mode_velocities
from sigpipe.algorithms.grounds.rock_physics import elastic_column
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import DispersionCurves, VelocityType, WaveType
from sigpipe.objects.grounds.petro_model import PetroModel, SoilType
from sigpipe.objects.grounds.rock_physics import RockPhysics
from sigpipe.objects.grounds.velocity_model import VelocityModel
from sigpipe.objects.inversion.inversion import FixedLayers, InversionResult, LayerPrior, Sampling
from sigpipe.pipelines.pipeline import Pipeline, SigpipeStep
from sigpipe.pipelines.step import EachStep
from sigpipe.pipelines.steps.files import Save
from sigpipe.pipelines.steps.forward import ModeCurve
from sigpipe.pipelines.steps.grounds import ElasticColumn
from sigpipe.pipelines.steps.inversion import InversionMCMC

FREQUENCIES_HZ = np.linspace(5.0, 60.0, 56)
ORIGIN = Coordinate(x_m=0.0, y_m=0.0, z_m=0.0)
# Vp and densities following no ratio of Vs.
MODEL = VelocityModel(
    thicknesses_m=np.array([2.0, 4.0, 1_000.0]),
    shear_velocities_m_per_s=np.array([150.0, 250.0, 600.0]),
    compressional_velocities_m_per_s=np.array([300.0, 520.0, 1_400.0]),
    densities_kg_per_m3=np.array([1_700.0, 1_800.0, 2_000.0]),
    position=ORIGIN,
)
WAVE_TYPES: tuple[WaveType, ...] = ("rayleigh", "love")
VELOCITY_TYPES: tuple[VelocityType, ...] = ("phase", "group")


def test_a_columns_curve_is_its_mode_by_the_method_asked() -> None:
    for wave_type in WAVE_TYPES:
        for velocity_type in VELOCITY_TYPES:
            asked = ModeCurve(
                frequencies_hz=FREQUENCIES_HZ,
                mode=1,
                wave_type=wave_type,
                velocity_type=velocity_type,
            )
            (curve,) = asked(MODEL).curves
            row = mode_velocities(
                MODEL,
                FREQUENCIES_HZ,
                wave_type=wave_type,
                velocity_type=velocity_type,
                mode_count=2,
            )[1]
            found = np.isfinite(row)
            assert (curve.wave_type, curve.velocity_type, curve.mode) == (
                wave_type,
                velocity_type,
                1,
            )
            np.testing.assert_array_equal(curve.frequencies_hz, FREQUENCIES_HZ[found])
            np.testing.assert_array_equal(curve.velocities_m_per_s, row[found])
    count = ModeCurve(
        frequencies_hz=FREQUENCIES_HZ, mode=0, wave_type="rayleigh", velocity_type="phase"
    )
    thin = count.replace(method="thin_layers")
    found, expected = (one(MODEL).curves[0].velocities_m_per_s for one in (thin, count))
    np.testing.assert_allclose(found, expected, rtol=1e-3)
    assert not np.array_equal(found, expected)  # another method, not the count again


def test_a_soil_columns_curve_is_its_elastic_columns() -> None:
    column = PetroModel(
        thicknesses_m=np.array([2.0, 3.0]),
        soils=(SoilType.CLAY, SoilType.SAND),
        coordination_numbers=np.array([7, 9]),
        non_slipping_fractions=np.array([0.3, 0.3]),
        water_table_depth_m=1.5,
        position=ORIGIN,
    )
    asked = ModeCurve(
        frequencies_hz=FREQUENCIES_HZ, mode=0, wave_type="rayleigh", velocity_type="phase"
    )
    through = Pipeline(steps=(ElasticColumn(depth_step_m=0.05), asked))
    column_elastic = elastic_column(column, depth_step_m=0.05, constants=RockPhysics())
    np.testing.assert_array_equal(
        through.run([column])[0].curves[0].velocities_m_per_s,
        asked(column_elastic).curves[0].velocities_m_per_s,
    )


def test_a_mode_found_nowhere_is_refused() -> None:
    half_space = ratio_column((1_000.0,), (300.0,), 1.77, position=ORIGIN)
    asked = ModeCurve(
        frequencies_hz=FREQUENCIES_HZ, mode=1, wave_type="rayleigh", velocity_type="phase"
    )
    with pytest.raises(ValueError, match="rayleigh_1 does not exist at any of the frequencies"):
        asked(half_space)


class Uncertain(EachStep[DispersionCurves, DispersionCurves]):
    """A program's own step: each curve's uncertainties `fraction` of its velocities (sigpipe
    makes none up: a modeled curve has none)."""

    step: Literal["Uncertain"] = "Uncertain"
    fraction: float = 0.05

    @override
    def __call__(self, item: DispersionCurves) -> DispersionCurves:
        return DispersionCurves(
            curves=tuple(
                curve.replace(velocity_stds_m_per_s=self.fraction * curve.velocities_m_per_s)
                for curve in item.curves
            )
        )


def test_a_columns_curve_is_inverted_back_at_its_place_in_one_pipeline() -> None:
    # The SDK's first try: a known column, its curve, inverted back where the column stands.
    two_layers = FixedLayers(
        layers=(LayerPrior(), LayerPrior(min_thickness_m=None, max_thickness_m=None))
    )
    column = ratio_column((3.0, 1_000.0), (200.0, 450.0), 1.77, position=ORIGIN.replace(x_m=12.5))
    pipeline = Pipeline[SigpipeStep | Uncertain](
        steps=(
            ModeCurve(
                frequencies_hz=FREQUENCIES_HZ, mode=0, wave_type="rayleigh", velocity_type="phase"
            ),
            Uncertain(),
            InversionMCMC(
                prior=two_layers, sampling=Sampling(iteration_count=1_000, chain_count=2), seed=1
            ),
        )
    )

    (result,) = pipeline.run([column])

    assert isinstance(result, InversionResult)
    assert result.models["ensemble"].position == column.position


def test_a_model_saved_by_the_pipeline_loads_back_as_it_was(tmp_path: Path) -> None:
    Save().run([MODEL, MODEL.replace(shear_velocity_stds_m_per_s=[1.0, 2.0, 3.0])], tmp_path)
    paths = sorted(tmp_path.iterdir())
    assert [path.name for path in paths] == ["VelocityModel_0000.json", "VelocityModel_0001.json"]
    loaded = [VelocityModel.load(path) for path in paths]
    assert [model.model_dump_json() for model in loaded] == [
        MODEL.model_dump_json(),
        MODEL.replace(shear_velocity_stds_m_per_s=[1.0, 2.0, 3.0]).model_dump_json(),
    ]
