"""Which image pipeline each preset builds."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from sigpipe.base import Pipeline
from sigpipe.base.dispersion_image import DispersionImage
from sigpipe.masw.pipelines.active import build_active_pipeline
from sigpipe.masw.pipelines.passive import build_passive_pipeline
from sigpipe.masw.pipelines.passive_active import build_passive_active_pipeline
from sigpipe.masw.presets import ActivePreset, PassivePreset
from sigpipe.masw.profiles import ProcessingMode
from sigpipe.masw.windows import MASWWindow

PIPELINE_BUILDERS: dict[str, Callable[..., Pipeline]] = {
    ProcessingMode.ACTIVE: build_active_pipeline,
    ProcessingMode.PASSIVE: build_passive_pipeline,
    ProcessingMode.PASSIVE_ACTIVE: build_passive_active_pipeline,
}


def build_image_pipeline(
    preset: ActivePreset | PassivePreset,
    window: MASWWindow,
    records_folder: Path,
    output_folder: Path | None,
) -> Pipeline:
    """The pipeline of `preset` for one window, from the preprocessed records in
    `records_folder`, writing its figures and results to `output_folder` (None: none written,
    the image its last step's result)."""
    builder = PIPELINE_BUILDERS[preset.mode]
    return builder(
        preset=preset, window=window, records_folder=records_folder, output_folder=output_folder
    )


def image_of(
    preset: ActivePreset | PassivePreset, window: MASWWindow, records_folder: Path
) -> DispersionImage:
    """The window's dispersion image as its pipeline makes it, in memory: no file written, nor
    the log a pipeline's run keeps in the working folder."""
    data: Any = None
    for step in build_image_pipeline(preset, window, records_folder, None).steps:
        data = step.transform(data)
    image = data[0] if isinstance(data, list) else data
    if not isinstance(image, DispersionImage):
        raise TypeError(f"the image pipeline gave {type(image).__name__}, not a dispersion image")
    return image
