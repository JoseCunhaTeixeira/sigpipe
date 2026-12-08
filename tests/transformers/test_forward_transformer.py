"""The Forward transformer (sigpipe.transformers.forward): a model's curve of the mode, wave and
velocity type asked, by the forward method asked, a velocity model's of its own columns, a soil
column's of its elastic one; a model saved and loaded by the pipeline's Save and Load."""

from pathlib import Path

import numpy as np
import pytest

from sigpipe.algorithms.forward.dispersion import mode_velocities
from sigpipe.algorithms.forward.rock_physics import elastic_column
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion import VelocityType, WaveType
from sigpipe.objects.petro_model import PetroModel, SoilType
from sigpipe.objects.rock_physics import RockPhysics
from sigpipe.objects.velocity_model import VelocityModel
from sigpipe.transformers import Load, Save
from sigpipe.transformers.forward import Forward

FS = np.linspace(5.0, 60.0, 56)
ORIGIN = Coordinate(x=0.0, y=0.0, z=0.0)
# Vp and densities following no ratio of Vs.
MODEL = VelocityModel(
    thicknesses=np.array([2.0, 4.0, 1_000.0]),
    shear_velocities=np.array([150.0, 250.0, 600.0]),
    compressional_velocities=np.array([300.0, 520.0, 1_400.0]),
    densities=np.array([1_700.0, 1_800.0, 2_000.0]),
    position=ORIGIN,
)
WAVE_TYPES: tuple[WaveType, ...] = ("rayleigh", "love")
VELOCITY_TYPES: tuple[VelocityType, ...] = ("phase", "group")


def test_a_velocity_models_curve_is_its_own_columns_by_the_method_asked() -> None:
    for wave_type in WAVE_TYPES:
        for velocity_type in VELOCITY_TYPES:
            asked = Forward(
                frequencies=FS, mode=1, wave_type=wave_type, velocity_type=velocity_type
            )
            curve = asked.transform([MODEL])[0]
            row = mode_velocities(
                MODEL, FS, wave_type=wave_type, velocity_type=velocity_type, mode_count=2
            )[1]
            found = np.isfinite(row)
            assert (curve.wave_type, curve.velocity_type, curve.mode) == (
                wave_type,
                velocity_type,
                1,
            )
            np.testing.assert_array_equal(curve.frequencies, FS[found])
            np.testing.assert_array_equal(curve.velocities, row[found])
    count = Forward(frequencies=FS, mode=0, wave_type="rayleigh", velocity_type="phase")
    thin = count.replace(method="thin_layers")
    found, expected = (one.transform([MODEL])[0].velocities for one in (thin, count))
    np.testing.assert_allclose(found, expected, rtol=1e-3)
    assert not np.array_equal(found, expected)  # another method, not the count again


def test_a_soil_columns_curve_is_its_elastic_columns() -> None:
    column = PetroModel(
        thicknesses=np.array([2.0, 3.0]),
        soils=(SoilType.CLAY, SoilType.SAND),
        coordination_numbers=np.array([7, 9]),
        non_slipping_fractions=np.array([0.3, 0.3]),
        water_table_depth=1.5,
        position=ORIGIN,
    )
    asked = Forward(
        frequencies=FS, mode=0, wave_type="rayleigh", velocity_type="phase", depth_step=0.05
    )
    column_elastic = elastic_column(column, depth_step=0.05, constants=RockPhysics())
    np.testing.assert_array_equal(
        asked.transform([column])[0].velocities, asked.transform([column_elastic])[0].velocities
    )


def test_a_mode_found_nowhere_is_refused() -> None:
    half_space = VelocityModel.from_shear_velocities(
        np.array([1_000.0]), np.array([300.0]), 1.77, position=ORIGIN
    )
    asked = Forward(frequencies=FS, mode=1, wave_type="rayleigh", velocity_type="phase")
    with pytest.raises(ValueError, match="rayleigh_1 exists at none of the frequencies"):
        asked.transform([half_space])


def test_a_model_saved_by_the_pipeline_loads_back_as_it_was(tmp_path: Path) -> None:
    Save(folder_path=tmp_path).transform(
        [MODEL, MODEL.replace(shear_velocity_stds=[1.0, 2.0, 3.0])]
    )
    paths = sorted(tmp_path.iterdir())
    assert [path.name for path in paths] == ["VelocityModel_0000.json", "VelocityModel_0001.json"]
    loaded = Load(file_paths=paths, data_type="velocity_models").transform()
    assert [model.model_dump_json() for model in loaded] == [
        MODEL.model_dump_json(),
        MODEL.replace(shear_velocity_stds=[1.0, 2.0, 3.0]).model_dump_json(),
    ]
