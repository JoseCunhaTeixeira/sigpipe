"""The steps that write into a pipeline's folder: each object as its file (Save), or its figure
(Plot), named after its kind and its place among the objects reaching the step
(`DispersionImage_0000.hdf5`, `DispersionImage_0000.png`). Each passes the objects on."""

from collections.abc import Sequence
from pathlib import Path
from typing import Literal, override

from matplotlib import pyplot as plt
from pydantic import Field

from sigpipe.dataio.plot_config import save_figure
from sigpipe.dataio.registry import PLOT_HANDLERS, resolve_handler
from sigpipe.objects.model import Model
from sigpipe.pipelines.step import Step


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
    """Each object's figure, `<Kind>_<i>.png`. `normalize`: each frequency's row of an image
    from its least energy to its largest, each trace of a gather to its own largest; None, each
    kind's own (a gather's traces, an image as it is)."""

    step: Literal["Plot"] = "Plot"
    normalize: bool | None = Field(default=None, description="None: each kind's own")

    @override
    def run(self, items: Sequence[Model], folder: Path | None = None) -> list[Model]:
        folder = _folder(folder, "Plot")
        options = {} if self.normalize is None else {"normalize": self.normalize}
        for index, item in enumerate(items):
            draw = resolve_handler(PLOT_HANDLERS, item)
            if draw is None:
                raise TypeError(f"Plot draws no {type(item).__name__}")
            figure = draw(item, **options)
            save_figure(figure, folder / f"{type(item).__name__}_{index:04d}.png")
            plt.close(figure)
        return list(items)
