"""A dispersion image as PAC shows it: on a figure of its own, or on axes given, a panel of a
larger figure; a profile's curves as a pseudo-section."""

import inspect

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import QuadMesh

from sigpipe.algorithms.dispersion.sections import grids_of, pseudo_section
from sigpipe.figures.dispersion import (
    draw_dispersion_image,
    plot_comparison_grids,
    plot_comparison_grids_by_wavelength,
    plot_dispersion_curves,
    plot_dispersion_image,
    plot_pseudo_section,
    plot_pseudo_section_by_wavelength,
)
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import DispersionCurve, DispersionImage
from sigpipe.objects.dispersion.sections import DispersionSection

FREQUENCIES_HZ = np.arange(5.0, 50.5, 0.5, dtype=np.float32)
VELOCITIES_M_PER_S = np.arange(50.0, 801.0, 1.0, dtype=np.float32)
RIDGE_VELOCITIES_M_PER_S = 150.0 + 300.0 * np.exp(-(FREQUENCIES_HZ - 5.0) / 10.0)


def test_an_image_drawn_on_given_axes_as_on_its_own_figure() -> None:
    # A short window's image: a ridge over a high floor, its peak under 1.
    fv_map = 0.45 + 0.35 * np.exp(
        -(((VELOCITIES_M_PER_S[None, :] - RIDGE_VELOCITIES_M_PER_S[:, None]) / 60.0) ** 2)
    )
    image = DispersionImage(
        energies=fv_map.astype(np.float32),
        frequencies_hz=FREQUENCIES_HZ,
        velocities_m_per_s=VELOCITIES_M_PER_S,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=LinearAcquisition(
            source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
            receivers=tuple(Coordinate(x_m=2.0 + k, y_m=0.0, z_m=0.0) for k in range(5)),
        ),
        position=None,
    )
    figure, (panel, other) = plt.subplots(1, 2)
    own = plot_dispersion_image(image, normalize=True, min_wavelength_m=2.0, max_wavelength_m=12.0)

    mesh = draw_dispersion_image(
        panel, image, normalize=True, min_wavelength_m=2.0, max_wavelength_m=12.0
    )

    (drawn,) = [one for one in own.axes[0].collections if isinstance(one, QuadMesh)]
    for values in (mesh.get_array(), drawn.get_array()):
        rows = np.asarray(values).reshape(len(VELOCITIES_M_PER_S), len(FREQUENCIES_HZ)).T
        # Each frequency's row from 0 to 1: the floor dark, the ridge at the top of the scale.
        np.testing.assert_allclose(rows.min(axis=1), 0.0, atol=1e-6)
        np.testing.assert_allclose(rows.max(axis=1), 1.0, atol=1e-6)
    assert len(panel.lines) == len(own.axes[0].lines) == 2
    assert panel.get_xlim() == own.axes[0].get_xlim()
    assert panel.get_ylim() == own.axes[0].get_ylim()
    assert not other.collections
    plt.close(figure)
    plt.close(own)


@pytest.mark.parametrize("unit", [1e-10, 1e10])
def test_an_image_is_drawn_the_same_whatever_its_unit(unit: float) -> None:
    # Each frequency's row from its least value to its largest: an image of energies in any unit
    # (FTAN's not normalized, of a shot in metres per newton: near 1e-10) drawn as one; a row
    # without contrast drawn dark.
    fv_map = 0.45 + 0.35 * np.exp(
        -(((VELOCITIES_M_PER_S[None, :] - RIDGE_VELOCITIES_M_PER_S[:, None]) / 60.0) ** 2)
    )
    fv_map[0] = 0.45
    drawn = []
    for scale in (1.0, unit):
        figure, axes = plt.subplots()
        image = DispersionImage(
            energies=(fv_map * scale).astype(np.float32),
            frequencies_hz=FREQUENCIES_HZ,
            velocities_m_per_s=VELOCITIES_M_PER_S,
            wave_type="rayleigh",
            velocity_type="group",
            acquisition=LinearAcquisition(
                source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
                receivers=tuple(Coordinate(x_m=2.0 + k, y_m=0.0, z_m=0.0) for k in range(5)),
            ),
            position=None,
        )
        mesh = draw_dispersion_image(
            axes, image, normalize=True, min_wavelength_m=2.0, max_wavelength_m=12.0
        )
        drawn.append(np.asarray(mesh.get_array(), dtype=float))
        plt.close(figure)
    assert np.isfinite(drawn[1]).all()
    np.testing.assert_allclose(drawn[1], drawn[0], rtol=1e-5, atol=1e-6)


def test_a_dispersion_figure_counts_its_frequencies_in_hz_and_names_each_wavelength() -> None:
    # Hz alone (no kHz, no frequency times a thickness: an ultrasonic leftover); each bound's line
    # says its wavelength, its velocities the frequencies times it.
    for function in (plot_dispersion_image, draw_dispersion_image, plot_dispersion_curves):
        parameters = inspect.signature(function).parameters
        assert not {"frequency_unit", "thickness_m"} & parameters.keys(), function.__name__
    empty = plot_dispersion_curves(None)
    assert empty.axes[0].get_xlabel() == "Frequency [Hz]"
    plt.close(empty)
    image = DispersionImage(
        energies=np.ones((FREQUENCIES_HZ.size, VELOCITIES_M_PER_S.size), dtype=np.float32),
        frequencies_hz=FREQUENCIES_HZ,
        velocities_m_per_s=VELOCITIES_M_PER_S,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=None,
        position=None,
    )
    figure, axes = plt.subplots()
    draw_dispersion_image(axes, image, min_wavelength_m=2.0, max_wavelength_m=12.0)
    lines = {line.get_label(): line for line in axes.get_lines()}
    assert axes.get_xlabel() == "Frequency [Hz]"
    assert lines.keys() == {"λ = 2 m", "λ = 12 m"}
    np.testing.assert_allclose(np.asarray(lines["λ = 12 m"].get_ydata()), 12.0 * FREQUENCIES_HZ)
    plt.close(figure)


def _section(velocity_m_per_s: float) -> DispersionSection:
    """Two windows' curves of mode 0, each of one velocity at every frequency."""
    curves = []
    for start in (0.0, 5.0):
        acquisition = LinearAcquisition(
            source=Coordinate(x_m=start, y_m=0.0, z_m=0.0),
            receivers=tuple(Coordinate(x_m=start + i, y_m=0.0, z_m=0.0) for i in range(1, 5)),
        )
        curves.append(
            DispersionCurve(
                frequencies_hz=np.array([10.0, 20.0, 30.0]),
                velocities_m_per_s=np.full(3, velocity_m_per_s),
                wave_type="rayleigh",
                velocity_type="phase",
                mode=0,
                acquisition=acquisition,
                position=acquisition.mid_position_m,
            )
        )
    return DispersionSection(curves=tuple(curves))


def test_a_pseudo_section_and_a_comparison_are_drawn_by_frequency_then_by_wavelength_downward() -> (
    None
):
    picked = _section(300.0)
    section = pseudo_section(picked.positions_m.tolist(), picked.curves)

    grids = grids_of(picked, _section(330.0))
    # One figure a function: each can be what Plot draws of its object.
    figures = [
        plot_pseudo_section(section),
        plot_pseudo_section_by_wavelength(section),
        plot_comparison_grids(grids),
        plot_comparison_grids_by_wavelength(grids),
    ]

    # A panel for the pseudo-section, three for the comparison (picked, modeled, residual).
    assert [len(figure.axes) // 2 for figure in figures] == [1, 1, 3, 3]
    for figure, label in zip(figures, ["Frequency [Hz]", "Wavelength [m]"] * 2, strict=True):
        axes = figure.axes[0]
        assert axes.get_ylabel() == label
        low, high = axes.get_ylim()
        assert (low > high) == (label == "Wavelength [m]")
        plt.close(figure)
