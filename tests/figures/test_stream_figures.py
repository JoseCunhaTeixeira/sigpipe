"""A gather as PAC's gather view draws it: on a figure of its own, or on axes given, a panel of a
larger figure."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PolyCollection

from sigpipe.figures.records import draw_stream, plot_stream
from sigpipe.objects.acquisition.acquisition import PlanarAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.records.stream import Stream


def test_a_gather_drawn_on_given_axes_as_on_its_own_figure(stream: Stream) -> None:
    figure, (panel, other) = plt.subplots(1, 2)
    own = plot_stream(stream)

    draw_stream(panel, stream)

    for axes in (panel, own.axes[0]):
        (lobes,) = [one for one in axes.collections if isinstance(one, PolyCollection)]
        (wiggles,) = [one for one in axes.collections if isinstance(one, LineCollection)]
        assert len(lobes.get_paths()) == len(wiggles.get_segments()) == 4
    assert panel.get_xlim() == own.axes[0].get_xlim()
    assert panel.get_ylim() == own.axes[0].get_ylim()
    assert not other.collections
    plt.close(figure)
    plt.close(own)


@pytest.mark.parametrize("unit", [1e-10, 1e10])
def test_a_gather_is_drawn_the_same_whatever_its_unit(stream: Stream, unit: float) -> None:
    # Each trace over its own largest value: a shot in metres per newton (near 1e-10) drawn as a
    # shot in any unit; a dead trace drawn flat.
    amplitudes = stream.amplitudes.copy()
    amplitudes[1] = 0.0
    drawn = []
    for one in (amplitudes, amplitudes * unit):
        figure, axes = plt.subplots()
        draw_stream(
            axes,
            Stream(
                amplitudes=one,
                times_s=stream.times_s,
                sampling_frequency_hz=stream.sampling_frequency_hz,
                acquisition=stream.acquisition,
            ),
        )
        (wiggles,) = [one for one in axes.collections if isinstance(one, LineCollection)]
        drawn.append(np.concatenate(wiggles.get_segments()))
        plt.close(figure)
    assert np.isfinite(drawn[1]).all()
    np.testing.assert_allclose(drawn[1], drawn[0], rtol=1e-6, atol=1e-9)


def test_a_gather_whose_receivers_are_not_known_is_drawn_trace_by_trace(stream: Stream) -> None:
    unplaced = stream.replace(acquisition=None)

    figure = plot_stream(unplaced)

    axes = figure.axes[0]
    assert axes.get_xlabel() == "Trace"
    plt.close(figure)


def test_a_gather_tells_its_receivers_and_its_shot_apart_within_a_margin(stream: Stream) -> None:
    def drawn(receivers_x_m: list[float], receivers_y_m: list[float], source_x_m: float) -> Axes:
        receivers = tuple(
            Coordinate(x_m=x_m, y_m=y_m, z_m=0.0)
            for x_m, y_m in zip(receivers_x_m, receivers_y_m, strict=True)
        )
        source = Coordinate(x_m=source_x_m, y_m=0.0, z_m=0.0)
        _, axes = plt.subplots()
        draw_stream(
            axes, stream.replace(acquisition=PlanarAcquisition(source=source, receivers=receivers))
        )
        return axes

    # A profile across x, at one x up to rounding (a position summed from spacings): each trace at
    # its offset.
    across = drawn([0.3, 0.1 + 0.2, 0.3, 0.1 + 0.2], [1.0, 2.0, 3.0, 4.0], 0.3)
    (lobes,) = [one for one in across.collections if isinstance(one, PolyCollection)]
    places_m = [float(np.asarray(path.vertices)[0, 0]) for path in lobes.get_paths()]
    np.testing.assert_allclose(places_m, [1.0, 2.0, 3.0, 4.0])
    # A receiver 50 µm off the shot is not at it: the shot drawn.
    near_shot = drawn([10.00005, 11.0, 12.0, 13.0], [0.0] * 4, 10.0)
    assert any(one.get_marker() == "*" for one in near_shot.lines)
    plt.close("all")
