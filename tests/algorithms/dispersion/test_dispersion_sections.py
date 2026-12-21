"""A mode's curves along a profile on grids (sigpipe.algorithms.dispersion.sections): its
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

FREQUENCIES_HZ = np.array([10.0, 20.0, 30.0])


def _section(
    velocity_m_per_s: float, wave_type: WaveType = "rayleigh", mode: int = 0
) -> DispersionSection:
    """Two windows, each a curve of one velocity at every frequency."""
    curves = []
    for start in (0.0, 5.0):
        acquisition = LinearAcquisition(
            source=Coordinate(x_m=start, y_m=0.0, z_m=0.0),
            receivers=tuple(Coordinate(x_m=start + i, y_m=0.0, z_m=0.0) for i in range(1, 5)),
        )
        curves.append(
            DispersionCurve(
                frequencies_hz=FREQUENCIES_HZ,
                velocities_m_per_s=np.full(3, velocity_m_per_s),
                wave_type=wave_type,
                velocity_type="phase",
                mode=mode,
                acquisition=acquisition,
                position=acquisition.mid_position_m,
            )
        )
    return DispersionSection(curves=tuple(curves))


def _curve(
    xmid_m: float,
    velocity_m_per_s: float,
    mode: int = 0,
    wave_type: WaveType = "love",
    velocity_type: VelocityType = "phase",
) -> DispersionCurve:
    """A curve of one velocity at every frequency, under an acquisition whose middle is `xmid_m`."""
    acquisition = LinearAcquisition(
        source=Coordinate(x_m=xmid_m - 2.5, y_m=0.0, z_m=0.0),
        receivers=tuple(Coordinate(x_m=xmid_m - 2.5 + i, y_m=0.0, z_m=0.0) for i in range(1, 5)),
    )
    return DispersionCurve(
        frequencies_hz=FREQUENCIES_HZ,
        velocities_m_per_s=np.full(3, velocity_m_per_s),
        wave_type=wave_type,
        velocity_type=velocity_type,
        mode=mode,
        acquisition=acquisition,
        position=acquisition.mid_position_m,
    )


def test_a_pseudo_section_says_its_wave_and_mode_and_mixes_none() -> None:
    near, far = _curve(5.0, 200.0, mode=1), _curve(10.0, 300.0, mode=1)

    grid = pseudo_section([5.0, 10.0], [near, far], 5)

    assert list(PseudoSection.model_fields) == [
        "wave_type",
        "mode",
        "positions_m",
        "frequencies_hz",
        "phase_velocities_by_frequency_m_per_s",
        "wavelengths_m",
        "phase_velocities_by_wavelength_m_per_s",
    ]
    assert (grid.wave_type, grid.mode) == ("love", 1)
    assert np.array_equal(grid.phase_velocities_by_frequency_m_per_s[:, 2], [200.0, 300.0])
    with pytest.raises(ValueError, match="rayleigh and love"):
        pseudo_section([5.0, 10.0], [_curve(5.0, 200.0, wave_type="rayleigh"), far])
    with pytest.raises(ValueError, match="love_0 and love_1"):
        pseudo_section([5.0, 10.0], [_curve(5.0, 200.0), far])
    with pytest.raises(ValueError, match="phase velocities"):  # wavelengths are c / f
        pseudo_section([5.0], [_curve(5.0, 200.0, velocity_type="group")])


@pytest.mark.parametrize("along", ["frequency", "wavelength"])
def test_a_model_10_percent_faster_shows_the_same_residual_along_either_axis(along: str) -> None:
    picked, modeled = _section(300.0), _section(330.0)

    positions_m, ys, observed, predicted, residual_fractions = pseudo_section_comparison_grids(
        picked,
        modeled,
        along=along,  # pyright: ignore[reportArgumentType]
    )

    assert positions_m.size == 2 and np.all(np.diff(ys) > 0)
    # As many rows either way: 1 Hz steps over 10-30 Hz.
    assert ys.size == 21
    both = ~np.isnan(observed) & ~np.isnan(predicted)
    assert both.any()
    np.testing.assert_allclose(residual_fractions[both], (330 - 300) / 330, rtol=1e-5)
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


def test_a_comparison_is_of_phase_velocities_as_its_grids_say() -> None:
    def group(section: DispersionSection) -> DispersionSection:
        return section.replace(
            curves=tuple(curve.replace(velocity_type="group") for curve in section.curves)
        )

    with pytest.raises(ValueError, match="phase velocities"):
        grids_of(group(_section(300.0)), group(_section(310.0)))
