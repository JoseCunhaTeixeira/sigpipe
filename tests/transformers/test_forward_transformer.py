"""The Forward transformer (sigpipe.transformers.forward): a velocity model's curve, by the forward
method asked; a model saved and loaded by the pipeline's Save and Load."""

from pathlib import Path

import numpy as np

from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.velocity_model import VelocityModel
from sigpipe.transformers import Load, Save
from sigpipe.transformers.forward import Forward

FS = np.linspace(5.0, 60.0, 56)
MODEL = VelocityModel(
    thicknesses=np.array([2.0, 4.0, 1_000.0]),
    shear_velocities=np.array([150.0, 250.0, 600.0]),
    compressional_velocities=np.array([265.5, 442.5, 1_062.0]),
    densities=np.array([1_700.0, 1_800.0, 2_000.0]),
    position=Coordinate(x=0.0, y=0.0, z=0.0),
)


def test_the_forward_transformer_takes_the_method() -> None:
    params = {"mode": 0, "fs": FS, "compressional_to_shear_ratio": 1.77}
    count = Forward(params=params).transform([MODEL])[0]
    thin = Forward(params=params | {"method": "thin_layers"}).transform([MODEL])[0]
    np.testing.assert_allclose(thin.velocities, count.velocities, rtol=1e-3)
    assert not np.array_equal(
        thin.velocities, count.velocities
    )  # another method, not the count again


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
