"""The Forward transformer (sigpipe.transformers.forward): a velocity model's curve, by the forward
method asked."""

import numpy as np

from sigpipe.base.velocity_model import VelocityModel
from sigpipe.objects.coordinate import Coordinate
from sigpipe.transformers.forward import Forward

FS = np.linspace(5.0, 60.0, 56)
MODEL = VelocityModel(
    vs_s=(150.0, 250.0, 600.0),
    vs_p=(265.5, 442.5, 1_062.0),
    rhos=(1_700.0, 1_800.0, 2_000.0),
    vs_s_std=(0.0, 0.0, 0.0),
    thicknesses=(2.0, 4.0, 1_000.0),
    position=Coordinate(x=0.0, y=0.0, z=0.0),
)


def test_the_forward_transformer_takes_the_method() -> None:
    count = Forward(params={"mode": 0, "fs": FS}).transform([MODEL])[0]
    thin = Forward(params={"mode": 0, "fs": FS, "method": "thin_layers"}).transform([MODEL])[0]
    np.testing.assert_allclose(thin.vs, count.vs, rtol=1e-3)
    assert not np.array_equal(thin.vs, count.vs)  # another method, not the count again
