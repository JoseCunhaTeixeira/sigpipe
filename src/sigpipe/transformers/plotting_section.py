from collections.abc import Sequence
from pathlib import Path
from typing import Any

from matplotlib import pyplot as plt
from pydantic import Field

from sigpipe.base.transformer import Transformer
from sigpipe.dataio.registry import SECTION_HANDLERS, resolve_handler
from sigpipe.transformers.plotting import Plot


class PlotSection[T](Transformer[T, T]):
    """Each section's figure, saved in `folder_path` as <its type's name>_<i>.png; `params` go
    to the drawing of the sections' type."""

    folder_path: Path
    params: dict[str, Any] = Field(default_factory=dict)

    def transform(self, data: Sequence[T]) -> Sequence[T]:
        self.validate_homogeneous_sequence(data)
        self.folder_path.mkdir(parents=True, exist_ok=True)
        handler = resolve_handler(SECTION_HANDLERS, data[0])
        if handler is None:
            raise TypeError(f"No section-plot handler for {type(data[0]).__name__}")
        for i, item in enumerate(data):
            figure = handler(item, **self.params)
            Plot.savefig(
                path=self.folder_path / f"{type(item).__name__}_{i:04d}.png", figure=figure
            )
            plt.close(figure)
        return data
