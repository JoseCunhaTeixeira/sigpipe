from collections.abc import Sequence
from pathlib import Path
from typing import Any

from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from pydantic import Field

from sigpipe.base.stream import Stream
from sigpipe.base.transformer import Transformer
from sigpipe.dataio.plot_config import SAVING_DPI
from sigpipe.dataio.registry import PLOT_HANDLERS, resolve_handler
from sigpipe.dataio.signal_plotting import save_spectra


class Plot[T](Transformer[T, T]):
    """Each item's figure, saved in `folder_path` as `file_name`_<i>.png (its type's name by
    default); `params` go to the drawing of the items' type."""

    folder_path: Path
    file_name: str = ""
    params: dict[str, Any] = Field(default_factory=dict)

    def transform(self, data: Sequence[T]) -> Sequence[T]:
        self.validate_homogeneous_sequence(data)
        self.folder_path.mkdir(parents=True, exist_ok=True)
        handler = resolve_handler(PLOT_HANDLERS, data[0])
        if handler is None:
            raise TypeError(f"No plot handler for {type(data[0]).__name__}")
        for i, item in enumerate(data):
            figure = handler(item, **self.params)
            stem = self.file_name or type(item).__name__
            self.savefig(path=self.folder_path / f"{stem}_{i:04d}.png", figure=figure)
            plt.close(figure)
        return data

    @staticmethod
    def savefig(path: Path, figure: Figure) -> None:
        figure.savefig(path, bbox_inches="tight", dpi=SAVING_DPI)


class PlotSpectra(Transformer[Stream, Stream]):
    """Each stream's spectra, their figure and their data (save_spectra), in `folder_path`: a
    window's stacked correlations, as the data are drawn."""

    folder_path: Path

    def transform(self, data: Sequence[Stream]) -> Sequence[Stream]:
        self.validate_sequence(data, Stream)
        for i, stream in enumerate(data):
            save_spectra(stream, self.folder_path, index=i)
        return data
