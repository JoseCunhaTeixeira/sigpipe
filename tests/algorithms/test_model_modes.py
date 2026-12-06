"""A VelocityModel's own modes: its Vp and density as given, several modes from one scan, and
group velocities from phase velocities."""

import numpy as np
import sigpipe_core

from sigpipe.algorithms.forward.surf96 import group_velocities, model_modes
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.velocity_model import VelocityModel
from sigpipe.transformers.forward import Forward

FS = np.arange(5.0, 60.0, 5.0)


def _model(
    shear_velocities: tuple[float, ...],
    compressional_velocities: tuple[float, ...],
    densities: tuple[float, ...],
) -> VelocityModel:
    return VelocityModel(
        thicknesses=np.array([3.0, 5.0, 1_000.0]),
        shear_velocities=np.array(shear_velocities),
        compressional_velocities=np.array(compressional_velocities),
        densities=np.array(densities),
        position=Coordinate(x=0.0, y=0.0, z=0.0),
    )


# Vp and density that follow no ratio of Vs.
MODEL = _model((200.0, 350.0, 600.0), (520.0, 900.0, 1_400.0), (1_700.0, 1_900.0, 2_150.0))


def _core(model: VelocityModel, modes: int) -> np.ndarray:
    thicknesses, compressional_velocities, shear_velocities, densities = (
        np.array(column, dtype=np.float64) / 1_000.0
        for column in (
            model.thicknesses,
            model.compressional_velocities,
            model.shear_velocities,
            model.densities,
        )
    )
    return 1_000.0 * sigpipe_core.mode_curves(
        1.0 / FS, thicknesses, compressional_velocities, shear_velocities, densities, modes - 1
    )


def test_a_models_own_modes_are_the_cores_count() -> None:
    expected = _core(MODEL, 3)
    expected[expected >= MODEL.shear_velocities[-1]] = np.nan

    found = model_modes(MODEL, FS, 3)

    assert found.shape == (3, FS.size)
    np.testing.assert_array_equal(found, expected)
    assert np.isfinite(found[0]).all()


def test_a_root_at_the_half_spaces_vs_is_no_mode() -> None:
    # A layer faster than the half-space: the count continues its equation past the half-space.
    model = _model((300.0, 800.0, 500.0), (700.0, 1_600.0, 1_100.0), (1_800.0, 2_100.0, 2_000.0))

    found = model_modes(model, FS, 3)

    assert (_core(model, 3) >= 500.0).any()
    assert not (found >= 500.0).any()


def test_group_velocities_of_a_flat_curve_are_its_phase_velocities() -> None:
    np.testing.assert_array_equal(group_velocities(np.full(FS.size, 300.0), FS), 300.0)


def test_group_velocities_follow_their_definition() -> None:
    # A curve linear in f: dc/df is its slope at every frequency, and U = c / (1 - f/c dc/df).
    c = np.stack((200.0 + 2.0 * FS, 400.0 - 1.0 * FS))
    slope = np.array([[2.0], [-1.0]])

    np.testing.assert_allclose(group_velocities(c, FS), c / (1.0 - FS / c * slope), rtol=1e-12)


def test_the_rayleigh_forward_takes_a_models_own_vp_and_density() -> None:
    own = Forward(params={"mode": 0, "fs": FS, "compressional_to_shear_ratio": None}).transform(
        [MODEL]
    )[0]
    ratio = Forward(params={"mode": 0, "fs": FS, "compressional_to_shear_ratio": 1.77}).transform(
        [MODEL]
    )[0]

    np.testing.assert_allclose(own.velocities, model_modes(MODEL, FS, 1)[0], rtol=1e-6)
    assert not np.allclose(
        own.velocities, ratio.velocities, rtol=1e-3
    )  # the model's own, not the ratio's
