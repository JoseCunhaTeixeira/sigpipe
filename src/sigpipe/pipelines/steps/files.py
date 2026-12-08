"""The steps that write into a pipeline's folder: each object as its file (Save), or its figure
(Plot), named after its kind and its place among the objects reaching the step
(`DispersionImage_0000.hdf5`, `DispersionImage_0000.png`). Each passes the objects on."""

from collections.abc import Sequence
from functools import singledispatch
from pathlib import Path
from typing import Any, Literal, override

from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from pydantic import Field

from sigpipe.figures.beams import plot_beamforming
from sigpipe.figures.dispersion import plot_dispersion_curves, plot_dispersion_image
from sigpipe.figures.grounds import plot_petro_models, plot_velocity_models
from sigpipe.figures.inversion import plot_density_curves
from sigpipe.figures.records import plot_selection, plot_stream, plot_trace_spectra
from sigpipe.figures.style import save_figure
from sigpipe.objects.beams.beam import Beam
from sigpipe.objects.dispersion.dispersion import DispersionCurves, DispersionImage
from sigpipe.objects.grounds.petro_model import PetroModel
from sigpipe.objects.grounds.velocity_model import VelocityModel
from sigpipe.objects.inversion.inversion import InversionResult
from sigpipe.objects.model import Model
from sigpipe.objects.records.selection import Selection
from sigpipe.objects.records.spectra import TraceSpectra
from sigpipe.objects.records.stream import Stream
from sigpipe.pipelines.step import Step


@singledispatch
def figure(item: object, **options: Any) -> Figure:  # noqa: ANN401, ARG001
    """`item`'s figure, by its kind (what Plot draws); `options`, that kind's own (a gather's
    `normalize`...)."""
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


def _folder(folder: Path | None, step: str) -> Path:
    """`folder`, made if it is not there; ValueError naming `step` when there is none."""
    if folder is None:
        raise ValueError(f"{step} writes into the pipeline's folder: run the pipeline with one")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


class Save(Step):
    """Each object as its own file: `<Kind>_<i>.hdf5` for an object of large arrays, `.json` for
    any other."""

    step: Literal["Save"] = "Save"

    @override
    def run(self, items: Sequence[Model], folder: Path | None = None) -> list[Model]:
        folder = _folder(folder, "Save")
        for index, item in enumerate(items):
            suffix = ".hdf5" if item.HDF5 else ".json"
            item.save(folder / f"{type(item).__name__}_{index:04d}{suffix}")
        return list(items)


class Plot(Step):
    """Each object's figure, `<Kind>_<i>.png`, drawn by `figure` according to its kind.
    `normalize`: each frequency's row of an image from its least energy to its largest, each
    trace of a gather to its own largest; None, each kind's own (a gather's traces, an image as it
    is)."""

    step: Literal["Plot"] = "Plot"
    normalize: bool | None = Field(default=None, description="None: each kind's own")

    @override
    def run(self, items: Sequence[Model], folder: Path | None = None) -> list[Model]:
        folder = _folder(folder, "Plot")
        options = {} if self.normalize is None else {"normalize": self.normalize}
        for index, item in enumerate(items):
            drawn = figure(item, **options)
            save_figure(drawn, folder / f"{type(item).__name__}_{index:04d}.png")
            plt.close(drawn)
        return list(items)
