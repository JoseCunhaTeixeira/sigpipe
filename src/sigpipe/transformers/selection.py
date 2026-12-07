from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import PrivateAttr

from sigpipe.algorithms.processing.selection import fk_ratio, select_by_ratio
from sigpipe.algorithms.registries import STREAM_SELECTION_METHODS
from sigpipe.base.transformer import MethodTransformer, Transformer
from sigpipe.dataio.selection_plotting import save_selection
from sigpipe.objects.stream import Stream


class Selection(MethodTransformer[Stream, Stream]):
    """The streams a selection method keeps. With the fk method, each stream's score is kept, in
    the order met (`scores`: its fk_ratio, and whether it was kept), for PlotSelection."""

    METHODS = (STREAM_SELECTION_METHODS,)
    _scores: list[tuple[float, bool]] = PrivateAttr(default_factory=list)

    @property
    def scores(self) -> list[tuple[float, bool]]:
        return self._scores

    def transform(self, data: Sequence[Stream]) -> list[Stream]:
        self.validate_sequence(data, Stream)
        if self.method == "none":
            return list(data)
        algorithm = self.function()
        kept = [
            stream_out
            for stream in data
            if (
                stream_out := self._select(stream)
                if self.method == "fk"
                else algorithm(stream=stream, **self.params)
            )
            is not None
        ]
        if not kept and self.method == "fk":
            # Said here: the steps after it would only find nothing to work on.
            raise ValueError(
                f"The fk selection kept none of the {len(data)} segments (|f-k ratio| > "
                f"{self.params.get('threshold')}): lower its threshold"
            )
        return kept

    def _select(self, stream: Stream) -> Stream | None:
        """The fk method on `stream`, its score kept."""
        params: dict[str, Any] = dict(self.params)
        ratio = fk_ratio(stream, params.get("min_velocity"), params.get("max_velocity"))
        kept = select_by_ratio(
            stream, ratio, float(params["threshold"]), bool(params.get("flip_negatives", False))
        )
        self._scores.append((ratio, kept is not None))
        return kept


class PlotSelection(Transformer[Stream, Stream]):
    """Pass the streams on, and save `selection`'s scores in `folder_path` (save_selection): a
    figure (`file_name`_0000.png), each segment's fk_ratio, kept or not, around its threshold,
    and its data (`file_name`_0000.json). Nothing without scores (the method none)."""

    selection: Selection
    folder_path: Path
    file_name: str = "Selection"

    def transform(self, data: Sequence[Stream]) -> list[Stream]:
        if self.selection.scores:
            params = self.selection.params
            save_selection(
                self.selection.scores,
                float(params.get("threshold", 0.0)),
                bool(params.get("flip_negatives", False)),
                self.folder_path,
                self.file_name,
            )
        return list(data)
