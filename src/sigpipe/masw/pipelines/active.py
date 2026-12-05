"""The active pipeline, from the preprocessed records: a dispersion image per shot, then the
images stacked (linearly, or by nth root); the stacked image saved, with its figure (without an
output folder, kept in memory)."""

from pathlib import Path

from sigpipe.base import Pipeline
from sigpipe.masw.pipelines.common import load_preprocessed, transformer_kwargs
from sigpipe.masw.presets import ActivePreset
from sigpipe.masw.windows import MASWWindow
from sigpipe.transformers import Dispersion, Plot, Save, Stack


def build_active_pipeline(
    preset: ActivePreset, window: MASWWindow, records_folder: Path, output_folder: Path | None
) -> Pipeline:
    image = (
        load_preprocessed(window, records_folder)
        >> Dispersion(method="phase", **transformer_kwargs(preset, "dispersion"))
        >> Stack(**transformer_kwargs(preset, "image_stacking"))
    )
    if output_folder is None:
        return image
    return (
        image
        >> Plot(folder_path=output_folder, params={"normalize": True})
        >> Save(folder_path=output_folder)
    )
