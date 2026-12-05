from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from sigpipe.base.transformer import Transformer
from sigpipe.dataio.registry import SAVE_HANDLERS, resolve_handler


class Save[T](Transformer[T, T]):
    """Each item saved in `folder_path` as `file_name`_<i> (its type's name by default); `params`
    go to the writer of the items' type."""

    folder_path: Path
    file_name: str = ""
    params: dict[str, Any] = Field(default_factory=dict)

    def transform(self, data: Sequence[T]) -> Sequence[T]:
        self.validate_homogeneous_sequence(data)
        self.folder_path.mkdir(parents=True, exist_ok=True)
        handler = resolve_handler(SAVE_HANDLERS, data[0])
        if handler is None:
            raise TypeError(f"No save handler for {type(data[0]).__name__}")
        for i, item in enumerate(data):
            stem = self.file_name or type(item).__name__
            handler(item, path=self.folder_path / f"{stem}_{i:04d}", **self.params)
        return data
