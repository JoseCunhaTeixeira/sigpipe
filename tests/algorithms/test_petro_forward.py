"""The curve a soil column gives back (petro.forward): its rock physics' samples over the elastic
column under it (`under`, the Silex model's substratum), or with its last sample as the half-space
when it holds none; P2's numbers, pinned before the column held what is under it."""

from collections.abc import Callable

import numpy as np
import pytest

from sigpipe.algorithms.inversion.rayleigh.petro import forward
from sigpipe.algorithms.inversion.rayleigh.petro.forward import fwd_petro_phase, fwd_petro_resolved
from sigpipe.algorithms.inversion.rayleigh.petro.silex_catalog import text_column
from sigpipe.objects.dispersion import DispersionCurve
from sigpipe.objects.petro_model import PetroModel, SoilType
from sigpipe.objects.rock_physics import RockPhysics

UNDER = "5 2000 1000 2000\n0 4000 2000 2500\n"  # the bundled Silex model's substratum
FS = np.array([10.0, 20.0, 40.0])


def test_a_soil_columns_curve_is_p2s_with_and_without_its_under_column() -> None:
    column = PetroModel(
        thickness=[2.0, 3.0],
        soil=(SoilType.CLAY, SoilType.SAND),
        n=[7, 9],
        frac=[0.3, 0.3],
        water_table=1.5,
    )

    under = fwd_petro_phase(column.replace(under=text_column(UNDER)), 0, FS)
    alone = fwd_petro_phase(column, 0, FS)

    # Within the forward's root search: a last-bit change of a column's layers moves its curve
    # by up to 1e-6 at a frequency.
    np.testing.assert_allclose(under.phase_velocities, [1_757.0849609375, 701.6251220703125, 268.8564147949219],
                               rtol=1e-5)  # fmt: skip
    np.testing.assert_allclose(alone.phase_velocities, [338.1169128417969, 321.8334045410156, 259.53564453125],
                               rtol=1e-5)  # fmt: skip


def test_a_curve_not_resolved_at_its_step_is_computed_at_a_tenth_of_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # As Silex's training computes its curves: a tenth of the step while a frequency is not
    # resolved, down to min_dz, the finest step's curve kept (NaN where it fails too). No column
    # of the training's fails at its step (4_000 tried): the forward is made to, above a step.
    column = PetroModel(thickness=[2.0, 3.0], soil=(SoilType.CLAY, SoilType.SAND), n=[7, 9],
                        frac=[0.3, 0.3], water_table=1.5, under=text_column(UNDER))  # fmt: skip
    asked: list[float] = []

    def failing_above(step: float) -> Callable[..., DispersionCurve]:
        def phase(
            model: PetroModel, mode: int, fs: np.ndarray, *, dz: float, constants: RockPhysics
        ) -> DispersionCurve:
            asked.append(dz)
            curve = fwd_petro_phase(model, mode, fs, dz=dz, constants=constants)
            return curve if dz < step else curve.replace(phase_velocities=np.full(fs.size, np.nan))

        return phase

    monkeypatch.setattr(forward, "fwd_petro_phase", failing_above(0.05))
    resolved = fwd_petro_resolved(column, FS, dz=0.1, min_dz=0.001, constants=RockPhysics())
    assert asked == pytest.approx([0.1, 0.01])
    np.testing.assert_array_equal(
        resolved.phase_velocities, fwd_petro_phase(column, 0, FS, dz=0.01).phase_velocities
    )

    asked.clear()
    monkeypatch.setattr(forward, "fwd_petro_phase", failing_above(0.0))
    unresolved = fwd_petro_resolved(column, FS, dz=0.1, min_dz=0.001, constants=RockPhysics())
    assert asked == pytest.approx([0.1, 0.01, 0.001])
    assert np.isnan(unresolved.phase_velocities).all()
