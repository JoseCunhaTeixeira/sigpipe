"""The line's soil section on a grid (petro_grid), on columns made by hand."""

from sigpipe.dataio.petro_model.line import petro_grid
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.petro_model import PetroModel, PetroSection, SoilType


def _column(x: float, depth: float) -> PetroModel:
    return PetroModel(thickness=[2.0, depth - 2.0], soil=(SoilType.SAND, SoilType.CLAY), n=[9, 6],
                      frac=[0.3, 0.3], water_table=1.5,
                      position=Coordinate(x=x, y=0.0, z=0.0))  # fmt: skip


def test_columns_of_unequal_depths_give_both_grids() -> None:
    # Before plan 1a, a cell below a shallower column did not smooth: the active P2 line's soil
    # sections were never saved.
    section = PetroSection(models=(_column(0.0, 4.0), _column(12.0, 8.0), _column(24.0, 4.0)))

    plain = petro_grid(section)
    smooth = petro_grid(section, lateral_smoothing=True, window_m=12.0)

    assert "" in plain.soil[0].tolist() and "" not in plain.soil[1].tolist()
    assert set(smooth.soil.ravel().tolist()) <= {"", "sand", "clay"}
    assert smooth.positions.size > 3 and smooth.n.shape == smooth.soil.shape
