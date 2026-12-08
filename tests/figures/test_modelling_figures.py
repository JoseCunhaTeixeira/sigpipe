"""What a display draws of a line's modelling: a source's wavelet in time and in frequency
(wavelet_plot), and a drawn section's grid as a picture of its shear velocities
(drawn_grid_picture)."""

import base64
import io

import numpy as np
import pytest
from matplotlib.image import imread

from sigpipe.algorithms.grounds.drawing import axes, painted
from sigpipe.figures.forward import FADED_LEVEL, PLOT_POINT_COUNT, wavelet_plot
from sigpipe.figures.grounds import drawn_grid_picture
from sigpipe.objects.forward.wavelet import BandWavelet, Ricker, Wavelet
from sigpipe.objects.grounds.drawing import Circle, Layer, SectionCurve, Shapes
from sigpipe.objects.grounds.velocity_model import Elastic


@pytest.mark.parametrize(
    ("wavelet", "lead_time_s", "min_frequency_hz"),
    [
        (BandWavelet(min_frequency_hz=4.0, max_frequency_hz=60.0), 0.0, 4.0),
        (Ricker(peak_frequency_hz=25.0), 1.227 / 25.0, 0.4816 * 25.0),
    ],
    ids=["band", "ricker"],
)
def test_a_wavelet_is_sampled_for_its_plot(
    wavelet: Wavelet, lead_time_s: float, min_frequency_hz: float
) -> None:
    # From its onset (-lead_time_s) on, its peak 1; its amplitude spectrum's peak 1, its band's
    # edges.
    plot = wavelet_plot(wavelet)

    assert plot.times_s.size == plot.samples.size == PLOT_POINT_COUNT <= 1_000
    assert plot.frequencies_hz.size == plot.amplitudes.size == PLOT_POINT_COUNT
    assert plot.times_s[0] == pytest.approx(-lead_time_s, abs=1e-3)
    assert plot.lead_time_s == pytest.approx(lead_time_s, abs=1e-3)
    assert np.abs(plot.samples).max() == pytest.approx(1.0, abs=0.02)
    assert plot.amplitudes.max() == pytest.approx(1.0, abs=0.02)
    assert plot.frequencies_hz[-1] >= plot.highest_frequency_hz
    assert plot.min_frequency_hz == pytest.approx(min_frequency_hz, rel=0.01)
    assert plot.lowest_frequency_hz < plot.min_frequency_hz < plot.max_frequency_hz
    assert plot.max_frequency_hz < plot.highest_frequency_hz


def test_a_wavelet_is_plotted_until_it_has_faded() -> None:
    plot = wavelet_plot(Ricker(peak_frequency_hz=25.0))

    assert np.abs(plot.samples[-1]) < 3 * FADED_LEVEL  # at its end, nearly nothing left
    assert np.abs(plot.samples[plot.times_s < plot.times_s[-1] * 0.5]).max() > 0.9  # its peak held


# A grid of a drawing: a cavity of 100 m/s at x = 5 m, 1.5 m down, in a layer of 150 m/s over a
# half-space of 450 m/s.
CAVITY = Circle(
    name="cavity",
    center_m=(5.0, 1.5),
    radius_m=1.0,
    material=Elastic(
        shear_velocity_m_per_s=100.0,
        compressional_velocity_m_per_s=200.0,
        density_kg_per_m3=1_500.0,
    ),
)
LAYERS = (
    Layer(
        name="layer 1",
        points_m=((0.0, 2.0),),
        material=Elastic(
            shear_velocity_m_per_s=150.0,
            compressional_velocity_m_per_s=300.0,
            density_kg_per_m3=1_800.0,
        ),
    ),
    Layer(
        name="half-space",
        points_m=((0.0, 5.0),),
        material=Elastic(
            shear_velocity_m_per_s=450.0,
            compressional_velocity_m_per_s=900.0,
            density_kg_per_m3=2_000.0,
        ),
    ),
)
SECTION = Shapes(span_m=(0.0, 10.0), depth_m=5.0, cell_m=(0.5, 0.25), regions=(CAVITY, *LAYERS))


def _pixels(png: str) -> tuple[np.ndarray, np.ndarray]:
    """A picture's grey (0 to 255) and opacity (0 or 255), a row a depth from the surface down."""
    data = base64.b64decode(png.removeprefix("data:image/png;base64,"))
    grey, _, _, opacity = np.moveaxis(np.round(255 * imread(io.BytesIO(data), format="png")), -1, 0)
    return grey, opacity


def test_a_drawings_grid_is_a_picture_of_its_shear_velocities() -> None:
    positions_m, elevations_m = axes(SECTION)
    across_m, down_m = SECTION.cell_m

    picture = drawn_grid_picture(SECTION, painted(SECTION, None))

    assert (picture.start_m, picture.end_m) == (
        positions_m[0] - across_m / 2,
        positions_m[-1] + across_m / 2,
    )
    assert picture.depth_m == elevations_m.size * down_m
    assert (picture.min_shear_velocity_m_per_s, picture.max_shear_velocity_m_per_s) == (100, 450)
    grey, opacity = _pixels(picture.png)
    assert grey.shape == (elevations_m.size, positions_m.size) and (opacity == 255).all()
    cavity_column = int(np.argmin(np.abs(positions_m - 5.0)))
    assert grey[0, 0] == round(255 * 50 / 350)  # 150 m/s between the 100 and the 450
    assert grey[round(1.5 / down_m), cavity_column] == 0
    assert grey[-1, 0] == 255


def test_the_air_above_the_surface_and_the_cells_no_region_holds_are_transparent() -> None:
    down_m = SECTION.cell_m[1]
    hill = SECTION.replace(surface=SectionCurve(points_m=((0.0, 1.0), (10.0, 0.5))))
    _, opacity = _pixels(drawn_grid_picture(hill, painted(hill, None)).png)
    assert opacity[0, 0] == 0 and opacity[round(1.0 / down_m), 0] == 255  # air above the surface

    # Only the cavity is drawn: the rest of the grid holds nothing.
    alone = SECTION.replace(regions=(CAVITY,))
    picture = drawn_grid_picture(alone, painted(alone, None))
    positions_m, _ = axes(alone)
    cavity_column = int(np.argmin(np.abs(positions_m - 5.0)))
    _, opacity = _pixels(picture.png)
    assert opacity[0, 0] == 0 and opacity[round(1.5 / down_m), cavity_column] == 255
    assert (picture.min_shear_velocity_m_per_s, picture.max_shear_velocity_m_per_s) == (100, 100)
    grey, _ = _pixels(picture.png)
    assert grey[round(1.5 / down_m), cavity_column] == 0  # the one velocity: black


def test_a_grid_that_holds_nothing_has_no_range() -> None:
    nothing = SECTION.replace(regions=())

    picture = drawn_grid_picture(nothing, painted(nothing, None))

    assert (picture.min_shear_velocity_m_per_s, picture.max_shear_velocity_m_per_s) == (None, None)
    _, opacity = _pixels(picture.png)
    assert not opacity.any()
