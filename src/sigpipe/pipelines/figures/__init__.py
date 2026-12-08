"""sigpipe's figures: each object's, drawn by `figure` according to its kind (what the Plot step
calls), and what they share.

- beam.py: a beam's powers over its plane and stations.
- dispersion.py: a dispersion image with the curves picked and modelled over it; curves alone; a
  line's curves as a pseudo-section.
- inversion.py: an inversion's fit and kept models; a window's figure of it; its chains and the
  kept models' marginals; the line's inversions at a glance.
- petro.py: soil columns; a line's soils and coordination numbers; a window's picked curve and
  its soil column.
- sections.py: a line's sections stacked over position and elevation (SectionPanel).
- selection.py: a passive window's segments by their f-k ratio, kept or not.
- spectra.py: each trace's amplitude spectrum by its receiver's position.
- stream.py: a gather, each trace a wiggle at its receiver's position.
- style.py: what the figures share: sizes, colours, labels, and `save_figure`.
- velocity.py: shear velocity profiles; a line's section of a quantity of its models.
"""

from functools import singledispatch
from typing import Any

from matplotlib.figure import Figure

from sigpipe.dataio.signal_plotting import TraceSpectra
from sigpipe.objects.beam import Beam
from sigpipe.objects.dispersion import DispersionCurves, DispersionImage
from sigpipe.objects.inversion import InversionResult
from sigpipe.objects.petro_model import PetroModel
from sigpipe.objects.selection import Selection
from sigpipe.objects.stream import Stream
from sigpipe.objects.velocity_model import VelocityModel
from sigpipe.pipelines.figures.beam import plot_beamforming
from sigpipe.pipelines.figures.dispersion import plot_dispersion_curves, plot_dispersion_image
from sigpipe.pipelines.figures.inversion import plot_density_curves
from sigpipe.pipelines.figures.petro import plot_petro_models
from sigpipe.pipelines.figures.selection import plot_selection
from sigpipe.pipelines.figures.spectra import plot_trace_spectra
from sigpipe.pipelines.figures.stream import plot_stream
from sigpipe.pipelines.figures.velocity import plot_velocity_models


@singledispatch
def figure(item: object, **options: Any) -> Figure:  # noqa: ANN401, ARG001
    """`item`'s figure, by its kind; `options`, that kind's own (a gather's `normalize`...)."""
    raise TypeError(f"No figure draws a {type(item).__name__}")


figure.register(Stream, plot_stream)
figure.register(TraceSpectra, plot_trace_spectra)
figure.register(Selection, plot_selection)
figure.register(Beam, plot_beamforming)
figure.register(DispersionImage, plot_dispersion_image)
figure.register(DispersionCurves, plot_dispersion_curves)
figure.register(VelocityModel, plot_velocity_models)
figure.register(PetroModel, plot_petro_models)
figure.register(InversionResult, plot_density_curves)
