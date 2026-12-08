"""A soil column's dispersion (sigpipe.algorithms.forward.dispersion.petro): its elastic column
(sigpipe.algorithms.grounds.rock_physics), its rock physics' samples
as layers over its substratum (the Silex model's), or its last sample the half-space when it holds
none; its curve that column's, P2's numbers pinned before the column held what is under it; and
the finer steps a column is resolved at, as Silex's training computes its curves."""

from collections.abc import Callable

import numpy as np
import pytest

from sigpipe.algorithms.forward.dispersion import petro
from sigpipe.algorithms.forward.dispersion.petro import soil_dispersion
from sigpipe.algorithms.forward.dispersion.seismic import dispersion
from sigpipe.algorithms.grounds.rock_physics import elastic_column, rock_physics
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.grounds.petro_model import PetroModel, SoilType
from sigpipe.objects.grounds.rock_physics import RockPhysics
from sigpipe.objects.grounds.velocity_model import VelocityModel
from sigpipe.objects.inversion.silex import SUBSTRATUM  # the bundled Silex model's

COLUMN = PetroModel(
    thicknesses_m=np.array([2.0, 3.0]),
    soils=(SoilType.CLAY, SoilType.SAND),
    coordination_numbers=np.array([7, 9]),
    non_slipping_fractions=np.array([0.3, 0.3]),
    water_table_depth_m=1.5,
    position=Coordinate(x_m=4.0, y_m=0.0, z_m=2.0),
)
FREQUENCIES_HZ = np.array([10.0, 20.0, 40.0])
# A stiff layer over a softer half-space, holding its densities as rock physics gives a column's:
# no Rayleigh wave's mode 0 at FS.
NO_MODE_0 = VelocityModel(
    thicknesses_m=np.array([5.0, 1_000.0]),
    shear_velocities_m_per_s=np.array([500.0, 200.0]),
    compressional_velocities_m_per_s=np.array([885.0, 354.0]),
    densities_kg_per_m3=np.array([2_000.0, 1_700.0]),
    position=COLUMN.position,
)


def _same_curve(found: DispersionCurve, expected: DispersionCurve) -> None:
    np.testing.assert_array_equal(found.frequencies_hz, expected.frequencies_hz)
    np.testing.assert_array_equal(found.velocities_m_per_s, expected.velocities_m_per_s)
    assert (found.wave_type, found.velocity_type, found.mode) == (
        expected.wave_type,
        expected.velocity_type,
        expected.mode,
    )


def test_a_soil_columns_elastic_column_is_its_rock_physics_over_its_substratum() -> None:
    # Each sample's spacing paired with the first samples' velocities and density, the very last
    # sample dropped, over the substratum's layers; alone, the last spacing the half-space's.
    constants = RockPhysics()
    profile = rock_physics(COLUMN, depth_step_m=0.01, constants=constants)
    kept = profile.depths_m.size - 1
    layers = (
        np.diff(profile.depths_m),
        profile.shear_velocities_m_per_s[:kept],
        profile.compressional_velocities_m_per_s[:kept],
        profile.bulk_densities_kg_per_m3[:kept],
    )
    alone = elastic_column(COLUMN, depth_step_m=0.01, constants=constants)
    over = elastic_column(
        COLUMN.replace(substratum=SUBSTRATUM), depth_step_m=0.01, constants=constants
    )
    for column, under in ((alone, None), (over, SUBSTRATUM)):
        assert column.position == COLUMN.position
        assert column.densities_kg_per_m3 is not None  # rock physics gives them
        found = (
            column.thicknesses_m,
            column.shear_velocities_m_per_s,
            column.compressional_velocities_m_per_s,
            column.densities_kg_per_m3,
        )
        expected = layers
        if under is not None:
            assert under.densities_kg_per_m3 is not None  # a substratum holds its own
            below = (
                under.thicknesses_m,
                under.shear_velocities_m_per_s,
                under.compressional_velocities_m_per_s,
                under.densities_kg_per_m3,
            )
            expected = tuple(np.concatenate(pair) for pair in zip(layers, below, strict=True))
        for values, wanted in zip(found, expected, strict=True):
            np.testing.assert_array_equal(values, wanted)


def test_a_soil_columns_curve_is_its_elastic_columns() -> None:
    # Mode 0 of Rayleigh waves' phase velocities at a step that resolves every frequency: its
    # elastic column's, P2's numbers within the root search's 1e-6 (a last-bit change of a column's
    # layers moves its curve that much).
    constants = RockPhysics()
    for column, pinned in (
        (COLUMN.replace(substratum=SUBSTRATUM), [1_757.0849609375, 701.6251220703125, 268.8564147949219]),
        (COLUMN, [338.1169128417969, 321.8334045410156, 259.53564453125]),
    ):  # fmt: skip
        found = soil_dispersion(
            column, FREQUENCIES_HZ, depth_step_m=0.01, min_depth_step_m=0.001, constants=constants
        )
        expected = dispersion(
            elastic_column(column, depth_step_m=0.01, constants=constants),
            FREQUENCIES_HZ,
            wave_type="rayleigh",
            velocity_type="phase",
            mode_count=1,
        )
        assert found is not None and expected is not None
        _same_curve(found, expected.curves[0])
        np.testing.assert_allclose(found.velocities_m_per_s, pinned, rtol=1e-5)


def test_a_soil_column_is_resolved_by_a_finer_step(monkeypatch: pytest.MonkeyPatch) -> None:
    # A tenth of the step while mode 0 lacks a frequency, down to min_depth_step_m, the finest
    # step's curve kept, of the frequencies it holds: None where it holds none. No column of
    # Silex's training lacks one at its step (4_000 tried): the column is made to above a step,
    # its elastic column there one without mode 0.
    real = elastic_column
    asked: list[float] = []

    def lacking_above(step_m: float) -> Callable[..., VelocityModel]:
        def column(
            model: PetroModel, *, depth_step_m: float, constants: RockPhysics
        ) -> VelocityModel:
            asked.append(depth_step_m)
            if depth_step_m < step_m:
                return real(model, depth_step_m=depth_step_m, constants=constants)
            return NO_MODE_0

        return column

    constants = RockPhysics()
    monkeypatch.setattr(petro, "elastic_column", lacking_above(0.05))
    resolved = soil_dispersion(
        COLUMN, FREQUENCIES_HZ, depth_step_m=0.1, min_depth_step_m=0.001, constants=constants
    )
    assert asked == pytest.approx([0.1, 0.01])
    expected = dispersion(
        real(COLUMN, depth_step_m=0.01, constants=constants),
        FREQUENCIES_HZ,
        wave_type="rayleigh",
        velocity_type="phase",
        mode_count=1,
    )
    assert resolved is not None and expected is not None
    _same_curve(resolved, expected.curves[0])

    asked.clear()
    monkeypatch.setattr(petro, "elastic_column", lacking_above(0.0))
    unresolved = soil_dispersion(
        COLUMN, FREQUENCIES_HZ, depth_step_m=0.1, min_depth_step_m=0.001, constants=constants
    )
    assert asked == pytest.approx([0.1, 0.01, 0.001])
    assert unresolved is None
