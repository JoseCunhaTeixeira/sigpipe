"""What a display draws of a line's modelling: a source's wavelet in time and in frequency
(wavelet_plot), a drawn section's grid as a picture of its shear velocities (drawn_grid_picture),
a run's mesh along the line (plot_run_mesh) and a shot's waves as a display plays them
(wavefield_view)."""

import base64
import io
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.image import imread

from sigpipe.algorithms.grounds.drawing import axes, painted
from sigpipe.figures.forward import (
    FADED_LEVEL,
    PLOT_POINT_COUNT,
    VIEW_CLIP_PERCENTILE,
    plot_run_mesh,
    wavefield_view,
    wavelet_plot,
)
from sigpipe.figures.grounds import drawn_grid_picture
from sigpipe.figures.style import save_figure
from sigpipe.objects.forward.mesh import Mesh, MeshedRun
from sigpipe.objects.forward.wavefield import Wavefield
from sigpipe.objects.forward.wavelet import BandWavelet, FileWavelet, Ricker, Wavelet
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


def test_a_long_files_wavelet_is_plotted_from_all_its_samples(tmp_path: Path) -> None:
    # A Ricker of 1 Hz sampled at 200 Hz from 12.5 s before its peak: its spectrum read from all
    # its 25 s, longer than a plot's resolution would read.
    times_s = np.arange(-2_500, 2_501) / 200.0
    squared = (np.pi * times_s) ** 2
    path = tmp_path / "long.txt"
    path.write_text(
        "".join(
            f"{time_s!r} {amplitude!r}\n"
            for time_s, amplitude in zip(
                times_s.tolist(), ((1 - 2 * squared) * np.exp(-squared)).tolist(), strict=True
            )
        ),
        encoding="utf-8",
    )

    plot = wavelet_plot(FileWavelet(path=path))

    assert plot.lead_time_s == pytest.approx(12.5)
    assert plot.frequencies_hz[np.argmax(plot.amplitudes)] == pytest.approx(1.0, rel=0.02)
    assert plot.min_frequency_hz == pytest.approx(0.4816, rel=0.01)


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


def _run_mesh(absorbing_boundary: Literal["c-pml", "stacey"]) -> MeshedRun:
    """A section's mesh made by hand, two layers of three elements each (x from -3 to 3 m from the
    shot at 10 m), its Vs rising downward, a layer of the PML along each side and the bottom; its
    source at the shot, its stations 1 and 2 m from it, the second 1 m down."""
    nodes_m = np.array([[x_m, z_m] for z_m in (-2.0, -1.0, 0.0) for x_m in (-3.0, -1.0, 1.0, 3.0)])
    element_nodes = np.array([[i, i + 1, i + 5, i + 4] for i in (0, 1, 2, 4, 5, 6)])
    shape = (6, 5, 5)
    shear_velocities_m_per_s = np.repeat([300.0, 300.0, 300.0, 150.0, 150.0, 150.0], 25).reshape(
        shape
    )
    return MeshedRun(
        mesh=Mesh(
            node_positions_m=nodes_m,
            element_nodes=element_nodes,
            densities_kg_per_m3=np.full(shape, 1_800.0),
            compressional_velocities_m_per_s=2 * shear_velocities_m_per_s,
            shear_velocities_m_per_s=shear_velocities_m_per_s,
            axial_edges=np.zeros((0, 3), dtype=np.int64),
            pml_regions=np.array([[0, 3], [1, 2], [2, 3], [3, 1], [5, 1]]),
            absorbing_edges=np.array([[0, 0, 1, 1], [1, 1, 2, 1], [2, 2, 3, 1], [0, 0, 4, 4]]),
            surface_points_m=nodes_m[8:],
            max_time_step_s=1e-4,
            axisymmetric=False,
        ),
        shot_position_m=10.0,
        source_m=np.array([0.0, 0.0]),
        stations_m=np.array([[1.0, 0.0], [2.0, -1.0]]),
        shot_indices=(0,),
        absorbing_boundary=absorbing_boundary,
    )


@pytest.mark.parametrize("absorbing_boundary", ["c-pml", "stacey"])
def test_a_runs_mesh_is_drawn_along_the_line_and_saved_as_a_png(
    absorbing_boundary: Literal["c-pml", "stacey"], tmp_path: Path
) -> None:
    figure = plot_run_mesh(_run_mesh(absorbing_boundary))
    (axes, colorbar) = figure.axes
    path = tmp_path / "shot1.png"

    save_figure(figure, path)
    plt.close(figure)

    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert axes.get_xlim() == (7.0, 13.0) and axes.get_ylim() == (-2.0, 0.0)  # along the line
    assert axes.get_aspect() == 1.0
    assert colorbar.get_ylabel() == "Vs [m/s]"
    legend = axes.get_legend()
    assert legend is not None
    assert [text.get_text() for text in legend.get_texts()] == [
        "Absorbing layers" if absorbing_boundary == "c-pml" else "Absorbing edges",
        "Source",
        "Stations",
    ]
    (source,), (stations,) = (
        [line for line in axes.get_lines() if line.get_label() == label]
        for label in ("Source", "Stations")
    )
    assert np.asarray(source.get_xydata()).tolist() == [[10.0, 0.0]]
    assert np.asarray(stations.get_xydata()).tolist() == [[11.0, 0.0], [12.0, -1.0]]


def test_a_wavefields_view_is_thinned_and_scaled_to_the_percentile_of_what_it_shows() -> None:
    # 7 frames of 30 rows by 50 columns, the air above row 2 NaN, its loudest -4 in the last
    # frame's horizontal motion (a source's near field): at most 200 points (every third row and
    # column: 10 by 17) and 3 frames (every third), divided by VIEW_CLIP_PERCENTILE's percentile
    # of their motion's size, the loudest then beyond 1.
    generator = np.random.default_rng(5)
    vertical, horizontal = generator.uniform(-1.0, 1.0, (2, 7, 30, 50)).astype(np.float32)
    vertical[:, :2] = np.nan
    horizontal[:, :2] = np.nan
    horizontal[6, 9, 3] = -4.0
    wavefield = Wavefield(
        positions_m=np.arange(50.0),
        elevations_m=-np.arange(30.0) / 2,
        times_s=np.arange(7) / 10,
        vertical_amplitudes=vertical,
        horizontal_amplitudes=horizontal,
    )

    view = wavefield_view(wavefield, max_point_count=200, max_frame_count=3)

    np.testing.assert_array_equal(view.positions_m, np.arange(0.0, 50.0, 3.0))
    np.testing.assert_array_equal(view.elevations_m, -np.arange(0.0, 30.0, 3.0) / 2)
    np.testing.assert_array_equal(view.times_s, [0.0, 0.3, 0.6])
    assert view.vertical_amplitudes.shape == (3, 10, 17)
    shown = (vertical[::3, ::3, ::3], horizontal[::3, ::3, ::3])
    level = float(np.nanpercentile(np.abs(shown), VIEW_CLIP_PERCENTILE))
    assert 0.9 < level < 1.0  # the uniform motion's, not the loudest point's
    np.testing.assert_allclose(view.vertical_amplitudes, shown[0] / level, rtol=1e-6)
    np.testing.assert_allclose(view.horizontal_amplitudes, shown[1] / level, rtol=1e-6)
    assert np.nanmin(view.horizontal_amplitudes) == pytest.approx(-4.0 / level)
    assert np.isnan(view.vertical_amplitudes[:, 0]).all()  # the air kept
    whole = wavefield_view(wavefield)  # within the counts: scaled alone
    level = float(np.nanpercentile(np.abs((vertical, horizontal)), VIEW_CLIP_PERCENTILE))
    assert whole.times_s.size == 7 and whole.positions_m.size == 50
    np.testing.assert_allclose(whole.vertical_amplitudes, vertical / level, rtol=1e-6)
    with pytest.raises(ValueError, match="1 at least"):
        wavefield_view(wavefield, max_frame_count=0)
