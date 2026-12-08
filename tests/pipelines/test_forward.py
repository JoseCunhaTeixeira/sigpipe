"""The forward steps (sigpipe.pipelines.steps.forward): a column's curve of the mode, wave and
velocity type asked, by the forward method asked (ModeCurve), a soil column's through its elastic
one (ElasticColumn); a column saved by a pipeline's Save, loaded back by itself."""

from pathlib import Path

import numpy as np
import pytest
from layered_grounds import ratio_column

from sigpipe.algorithms.forward.dispersion.seismic import mode_velocities
from sigpipe.algorithms.grounds.rock_physics import elastic_column
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import VelocityType, WaveType
from sigpipe.objects.grounds.petro_model import PetroModel, SoilType
from sigpipe.objects.grounds.rock_physics import RockPhysics
from sigpipe.objects.grounds.velocity_model import VelocityModel
from sigpipe.pipelines.pipeline import Pipeline
from sigpipe.pipelines.steps.files import Save
from sigpipe.pipelines.steps.forward import ModeCurve
from sigpipe.pipelines.steps.grounds import ElasticColumn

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
            curve = asked(MODEL)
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
    found, expected = (one(MODEL).velocities_m_per_s for one in (thin, count))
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
        through.run([column])[0].velocities_m_per_s, asked(column_elastic).velocities_m_per_s
    )


def test_a_mode_found_nowhere_is_refused() -> None:
    half_space = ratio_column((1_000.0,), (300.0,), 1.77, position=ORIGIN)
    asked = ModeCurve(
        frequencies_hz=FREQUENCIES_HZ, mode=1, wave_type="rayleigh", velocity_type="phase"
    )
    with pytest.raises(ValueError, match="rayleigh_1 exists at none of the frequencies"):
        asked(half_space)


def test_a_model_saved_by_the_pipeline_loads_back_as_it_was(tmp_path: Path) -> None:
    Save().run([MODEL, MODEL.replace(shear_velocity_stds_m_per_s=[1.0, 2.0, 3.0])], tmp_path)
    paths = sorted(tmp_path.iterdir())
    assert [path.name for path in paths] == ["VelocityModel_0000.json", "VelocityModel_0001.json"]
    loaded = [VelocityModel.load(path) for path in paths]
    assert [model.model_dump_json() for model in loaded] == [
        MODEL.model_dump_json(),
        MODEL.replace(shear_velocity_stds_m_per_s=[1.0, 2.0, 3.0]).model_dump_json(),
    ]
