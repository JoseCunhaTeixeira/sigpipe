"""A section on a grid, one class a kind: a dispersion section's PseudoSection, each column the
nearest curve's values (a velocity section's VelocityGrid and a petrophysical section's
PetroGrid, in tests/objects)."""

import numpy as np
from matplotlib.figure import Figure

from sigpipe.base.dispersion_curve import (
    DispersionCurve,
    DispersionCurvesSection,
    Mode,
    PseudoSection,
    pseudo_section,
)
from sigpipe.dataio.dispersion.section import plot_dispersion_curves_section
from sigpipe.objects.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate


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


def test_a_dispersion_section_on_a_grid_is_its_pseudo_section() -> None:
    section = DispersionCurvesSection(dispersion_curves=(_curve(10.0, 300.0), _curve(5.0, 200.0)))

    grid = section.to_grid(points=5)

    assert isinstance(grid, PseudoSection)
    expected = pseudo_section([5.0, 10.0], [_curve(5.0, 200.0), _curve(10.0, 300.0)], points=5)
    for name in PseudoSection.model_fields:
        assert np.array_equal(getattr(grid, name), getattr(expected, name), equal_nan=True), name
    assert np.array_equal(grid.velocities_by_frequency[:, 2], [200.0, 300.0])
    assert isinstance(plot_dispersion_curves_section(section), Figure)
