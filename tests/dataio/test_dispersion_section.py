import numpy as np
import pytest
from matplotlib.figure import Figure

from sigpipe.dataio.dispersion.section import (
    plot_dispersion_curves_section,
    pseudo_section_comparison_grids,
)
from sigpipe.dataio.inversion.line import grids_of
from sigpipe.objects.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion import DispersionCurve, DispersionSection, WaveType

FS = np.array([10.0, 20.0, 30.0])


def _section(velocity: float, wave_type: WaveType = "rayleigh", mode: int = 0) -> DispersionSection:
    """Two windows, each a curve of one velocity at every frequency."""
    curves = []
    for start in (0.0, 5.0):
        acquisition = LinearAcquisition(
            source=Coordinate(x=start, y=0.0, z=0.0),
            receivers=tuple(Coordinate(x=start + i, y=0.0, z=0.0) for i in range(1, 5)),
        )
        curves.append(
            DispersionCurve(
                frequencies=FS,
                velocities=np.full(3, velocity),
                wave_type=wave_type,
                velocity_type="phase",
                mode=mode,
                acquisition=acquisition,
            )
        )
    return DispersionSection(curves=tuple(curves))


@pytest.mark.parametrize("along", ["frequency", "wavelength"])
def test_a_model_10_percent_faster_shows_the_same_residual_along_either_axis(along: str) -> None:
    picked, modelled = _section(300.0), _section(330.0)

    positions, ys, observed, predicted, residual = pseudo_section_comparison_grids(
        picked,
        modelled,
        along=along,  # pyright: ignore[reportArgumentType]
    )

    assert positions.size == 2 and np.all(np.diff(ys) > 0)
    # As many rows either way: 1 Hz steps over 10-30 Hz.
    assert ys.size == 21
    both = ~np.isnan(observed) & ~np.isnan(predicted)
    assert both.any()
    np.testing.assert_allclose(residual[both], (330 - 300) / 330 * 100, rtol=1e-5)
    if along == "wavelength":
        # From the picks' shortest wavelength (300 m/s at 30 Hz) to the model's longest.
        assert ys[0] == pytest.approx(10.0) and ys[-1] == pytest.approx(33.0)
        np.testing.assert_allclose(observed[~np.isnan(observed)], 300.0)


def test_a_section_is_drawn() -> None:
    assert isinstance(plot_dispersion_curves_section(_section(300.0)), Figure)


def test_a_comparison_is_of_one_kind() -> None:
    grids = grids_of(_section(300.0, "love", 1), _section(330.0, "love", 1))

    assert (grids.wave_type, grids.mode) == ("love", 1)
    with pytest.raises(ValueError, match=r"rayleigh.*love"):
        grids_of(_section(300.0), _section(330.0, "love"))
    with pytest.raises(ValueError, match=r"rayleigh_0.*rayleigh_1"):
        grids_of(_section(300.0), _section(330.0, mode=1))
