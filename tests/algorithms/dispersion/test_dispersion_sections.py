"""A mode's curves along a line on grids (sigpipe.algorithms.dispersion.sections): its
pseudo-section, by frequency and by wavelength, of one wave and mode; the picked curves against a
model's, on such grids."""

import numpy as np
import pytest

from sigpipe.algorithms.dispersion.sections import (
    grids_of,
    pseudo_section,
    pseudo_section_comparison_grids,
)
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import DispersionCurve, VelocityType, WaveType
from sigpipe.objects.dispersion.sections import DispersionSection, PseudoSection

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


def _curve(
    xmid: float,
    velocity: float,
    mode: int = 0,
    wave_type: WaveType = "love",
    velocity_type: VelocityType = "phase",
) -> DispersionCurve:
    """A curve of one velocity at every frequency, under an acquisition whose middle is `xmid`."""
    acquisition = LinearAcquisition(
        source=Coordinate(x=xmid - 2.5, y=0.0, z=0.0),
        receivers=tuple(Coordinate(x=xmid - 2.5 + i, y=0.0, z=0.0) for i in range(1, 5)),
    )
    return DispersionCurve(
        frequencies=FS,
        velocities=np.full(3, velocity),
        wave_type=wave_type,
        velocity_type=velocity_type,
        mode=mode,
        acquisition=acquisition,
    )


def test_a_pseudo_section_says_its_wave_and_mode_and_mixes_none() -> None:
    near, far = _curve(5.0, 200.0, mode=1), _curve(10.0, 300.0, mode=1)

    grid = pseudo_section([5.0, 10.0], [near, far], 5)

    assert list(PseudoSection.model_fields) == [
        "wave_type",
        "mode",
        "positions",
        "frequencies",
        "phase_velocities_by_frequency",
        "wavelengths",
        "phase_velocities_by_wavelength",
    ]
    assert (grid.wave_type, grid.mode) == ("love", 1)
    assert np.array_equal(grid.phase_velocities_by_frequency[:, 2], [200.0, 300.0])
    with pytest.raises(ValueError, match="rayleigh and love"):
        pseudo_section([5.0, 10.0], [_curve(5.0, 200.0, wave_type="rayleigh"), far])
    with pytest.raises(ValueError, match="love_0 and love_1"):
        pseudo_section([5.0, 10.0], [_curve(5.0, 200.0), far])
    with pytest.raises(ValueError, match="phase velocities"):  # wavelengths are c / f
        pseudo_section([5.0], [_curve(5.0, 200.0, velocity_type="group")])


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


def test_a_comparison_is_of_one_kind() -> None:
    grids = grids_of(_section(300.0, "love", 1), _section(330.0, "love", 1))

    assert (grids.wave_type, grids.mode) == ("love", 1)
    with pytest.raises(ValueError, match=r"rayleigh.*love"):
        grids_of(_section(300.0), _section(330.0, "love"))
    with pytest.raises(ValueError, match=r"rayleigh_0.*rayleigh_1"):
        grids_of(_section(300.0), _section(330.0, mode=1))
