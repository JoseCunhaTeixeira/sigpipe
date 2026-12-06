"""A section on a grid, one class a kind: a velocity section's VelocityGrid, a petrophysical
section's PetroGrid, a dispersion section's PseudoSection; each column the nearest model's or
curve's values."""

import numpy as np
from matplotlib.figure import Figure

from sigpipe.base.acquisition import LinearAcquisition
from sigpipe.base.dispersion_curve import (
    DispersionCurve,
    DispersionCurvesSection,
    Mode,
    PseudoSection,
    pseudo_section,
)
from sigpipe.base.petro_model import PetroGrid, PetroModel, PetroModelsSection, SoilType
from sigpipe.base.velocity_model import VelocityGrid, VelocityModel, VelocityModelsSection
from sigpipe.dataio.dispersion.section import plot_dispersion_curves_section
from sigpipe.objects.coordinate import Coordinate


def _velocity_model(x: float, z: float, vs: float) -> VelocityModel:
    return VelocityModel(
        vs_s=(vs, 2 * vs),
        vs_p=(3 * vs, 6 * vs),
        rhos=(1_800.0, 2_000.0),
        vs_s_std=(vs / 10, vs / 5),
        thicknesses=(2.0, 3.0),
        position=Coordinate(x=x, y=0.0, z=z),
    )


def _petro_model(x: float, z: float) -> PetroModel:
    return PetroModel(
        soils=(SoilType.SAND, SoilType.CLAY),
        thicknesses=(1.0, 2.0),
        Ns=(10, 30),
        water_table_depth=1.5,
        position=Coordinate(x=x, y=0.0, z=z),
    )


def _curve(xmid: float, velocity: float) -> DispersionCurve:
    acquisition = LinearAcquisition(
        source=Coordinate(x=xmid - 3.0, y=0.0, z=0.0),
        receivers=tuple(Coordinate(x=xmid - 1.5 + i, y=0.0, z=0.0) for i in range(4)),
    )
    return DispersionCurve(
        fs=np.array([10.0, 20.0, 30.0]),
        vs=np.full(3, velocity),
        mode=Mode(wave="M", number=0),
        acquisition=acquisition,
    )


def test_a_velocity_section_on_a_grid_holds_each_columns_nearest_model() -> None:
    models = (_velocity_model(0.0, 100.0, 200.0), _velocity_model(10.0, 99.0, 300.0))

    grid = VelocityModelsSection(velocity_models=models).to_grid(dz=0.5, dx=5.0)

    assert isinstance(grid, VelocityGrid)
    assert np.array_equal(grid.positions, [0.0, 5.0, 10.0])
    assert grid.elevations[0] == 100.0 and grid.elevations[-1] == 94.0
    # The middle column is the first model's (the nearest, the first of a tie).
    for column, model in zip(range(3), (models[0], models[0], models[1]), strict=True):
        z = grid.elevations
        assert np.array_equal(grid.vs[column], model.sample_vs(z), equal_nan=True)
        assert np.array_equal(grid.vs_std[column], model.sample_vs_std(z), equal_nan=True)
        assert grid.vp is not None and grid.rho is not None
        assert np.array_equal(grid.vp[column], model.sample_vp(z), equal_nan=True)
        assert np.array_equal(grid.rho[column], model.sample_rho(z), equal_nan=True)
    # Each column from its model's ground down to its floor.
    assert np.array_equal(grid.ground, [100.0, 100.0, 99.0])
    assert np.array_equal(grid.floor, [95.0, 95.0, 94.0])


def test_a_petrophysical_section_on_a_grid_holds_each_columns_nearest_model() -> None:
    models = (_petro_model(0.0, 100.0), _petro_model(10.0, 99.0))

    grid = PetroModelsSection(petro_models=models).to_grid(dz=0.5, dx=10.0)

    assert isinstance(grid, PetroGrid)
    assert np.array_equal(grid.positions, [0.0, 10.0])
    for column, model in enumerate(models):
        assert list(grid.soil_grid[column]) == list(model.sample_soil(grid.elevations))
        assert np.array_equal(grid.n_grid[column], model.sample_N(grid.elevations), equal_nan=True)
    assert np.array_equal(grid.water_table_elevations, [98.5, 97.5])


def test_a_petrophysical_grid_reads_its_soils_back_from_their_names() -> None:
    grid = PetroGrid(
        positions=np.array([0.0, 1.0]),
        elevations=np.array([10.0, 9.0]),
        soil_grid=np.array(
            [[SoilType.CLAY, SoilType.SAND], [SoilType.CLAY, SoilType.NONE]], dtype=object
        ),
        n_grid=np.array([[5.0, 10.0], [5.0, np.nan]]),
        water_table_elevations=np.array([9.5, 9.5]),
    )

    # Saved, a grid holds its soils' names ("" outside a column): read back, SoilTypes again.
    again = PetroGrid.model_validate_json(grid.model_dump_json())

    assert again.soil_grid.dtype == object
    assert again.soil_grid.tolist() == [
        [SoilType.CLAY, SoilType.SAND],
        [SoilType.CLAY, SoilType.NONE],
    ]
    assert all(isinstance(soil, SoilType) for soil in again.soil_grid.ravel())


def test_a_dispersion_section_on_a_grid_is_its_pseudo_section() -> None:
    section = DispersionCurvesSection(dispersion_curves=(_curve(10.0, 300.0), _curve(5.0, 200.0)))

    grid = section.to_grid(points=5)

    assert isinstance(grid, PseudoSection)
    expected = pseudo_section([5.0, 10.0], [_curve(5.0, 200.0), _curve(10.0, 300.0)], points=5)
    for name in PseudoSection.model_fields:
        assert np.array_equal(getattr(grid, name), getattr(expected, name), equal_nan=True), name
    assert np.array_equal(grid.velocities_by_frequency[:, 2], [200.0, 300.0])
    assert isinstance(plot_dispersion_curves_section(section), Figure)
