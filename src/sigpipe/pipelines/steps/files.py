"""The steps that write into a pipeline's folder: each object as its file (Save), or its figure
(Plot), named after its kind and its place among the objects reaching the step
(`DispersionImage_0000.hdf5`, `DispersionImage_0000.png`). Each passes the objects on."""

import inspect
from collections.abc import Sequence
from functools import singledispatch
from pathlib import Path
from typing import Any, Literal, override

from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from pydantic import Field

from sigpipe.figures.beams import plot_beam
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
figure.register(Beam, plot_beam)
figure.register(DispersionImage, plot_dispersion_image)
figure.register(DispersionCurves, plot_dispersion_curves)
figure.register(VelocityModel, plot_velocity_models)
figure.register(PetroModel, plot_petro_models)
figure.register(InversionResult, plot_density_curves)


def _folder(folder: Path | None, step: str) -> Path:
    """`folder`, made if it is not there; ValueError naming `step` when there is none."""
    if folder is None:
        raise ValueError(
            f"{step} writes into the pipeline's folder. Run the pipeline with a folder."
        )
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _name(item: Model, index: int, suffix: str) -> str:
    """The file of `item`, the `index`-th object reaching a step that writes: `<Kind>_<i><suffix>`."""
    return f"{type(item).__name__}_{index:04d}{suffix}"


class Save(Step):
    """Each object as its own file: `<Kind>_<i>.hdf5` (i of four digits: `Stream_0000.hdf5`) for an
    object of large arrays, `.json` for any other."""

    TAKES = Model

    step: Literal["Save"] = "Save"

    @override
    def run(self, items: Sequence[Model], folder: Path | None = None) -> list[Model]:
        folder = _folder(folder, "Save")
        for name, item in zip(self.writes(items), items, strict=True):
            item.save(folder / name)
        return list(items)

    @override
    def writes(self, items: Sequence[Model]) -> list[str]:
        return [
            _name(item, index, ".hdf5" if item.HDF5 else ".json")
            for index, item in enumerate(items)
        ]


class Plot(Step):
    """Each object's figure, `<Kind>_<i>.png` (as Save names its file), drawn by `figure` according
    to its kind. `normalize`: each frequency's row of an image from its least energy to its
    largest, each trace of a gather to its own largest; None, each kind's own (a gather's traces,
    an image as it is). A kind whose figure does not normalize (a curve, a model) is drawn as it
    is."""

    TAKES = Model

    step: Literal["Plot"] = "Plot"
    normalize: bool | None = Field(default=None, description="None: each kind's own")

    @override
    def run(self, items: Sequence[Model], folder: Path | None = None) -> list[Model]:
        folder = _folder(folder, "Plot")
        for name, item in zip(self.writes(items), items, strict=True):
            drawn = figure(item, **self._options(type(item)))
            save_figure(drawn, folder / name)
            plt.close(drawn)
        return list(items)

    @override
    def writes(self, items: Sequence[Model]) -> list[str]:
        return [_name(item, index, ".png") for index, item in enumerate(items)]

    def _options(self, kind: type) -> dict[str, bool]:
        """`normalize` for a `kind` whose figure takes it (a gather's, an image's); none else."""
        takes = "normalize" in inspect.signature(figure.dispatch(kind)).parameters
        return {"normalize": self.normalize} if self.normalize is not None and takes else {}
