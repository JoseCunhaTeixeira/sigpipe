"""A window's dispersion image of the waves its records hold, from its preprocessed records, as
its preset makes it: one composite per mode, written to `output_folder` with its figures (None:
in memory, the image its result)."""

from abc import abstractmethod
from collections.abc import Mapping
from pathlib import Path

from sigpipe.algorithms.presets import (
    ActivePreset,
    PassiveActivePreset,
    PassivePreset,
    PresetBase,
    transformer_kwargs,
)
from sigpipe.base.transformer import Pipeline, Transformer
from sigpipe.objects.dispersion import DispersionImage, WaveType
from sigpipe.objects.profile import ProcessingMode
from sigpipe.objects.stream import Stream
from sigpipe.objects.window import Window
from sigpipe.transformers.apodization import Apodize
from sigpipe.transformers.composites.active_shot_correlation import ActiveShotCorrelation
from sigpipe.transformers.composites.preprocessing import load_preprocessed
from sigpipe.transformers.correlation import Correlate
from sigpipe.transformers.dispersion import Dispersion
from sigpipe.transformers.normalization import Normalize
from sigpipe.transformers.plotting import Plot, PlotSpectra
from sigpipe.transformers.saving import Save
from sigpipe.transformers.selection import PlotSelection, Selection
from sigpipe.transformers.slicing import Slice
from sigpipe.transformers.stacking import Stack
from sigpipe.transformers.whitening import Whiten


class WindowImaging(Transformer[object, DispersionImage]):
    """A window's image of the `wave_type` waves its records hold, from the preprocessed records
    in `records_folder`, as `preset` makes it (each mode's composite, below)."""

    preset: PresetBase
    window: Window
    records_folder: Path
    wave_type: WaveType
    output_folder: Path | None = None

    def dispersion(self) -> Dispersion:
        """Its records' image, by phase velocity, of its wave."""
        return Dispersion(
            method="phase",
            **transformer_kwargs(self.preset, "dispersion", wave_type=self.wave_type),
        )

    @abstractmethod
    def pipeline(self) -> Pipeline:
        """Its steps."""

    def transform(self, data: object = None) -> list[DispersionImage]:  # noqa: ARG002
        images: list[DispersionImage] = self.pipeline().run(show_log=False)
        return images


class ActiveImaging(WindowImaging):
    """A dispersion image per shot, then the images stacked (linearly, or by nth root); the
    stacked image saved, with its figure."""

    preset: ActivePreset

    def pipeline(self) -> Pipeline:
        image = (
            load_preprocessed(self.window, self.records_folder)
            >> self.dispersion()
            >> Stack(**transformer_kwargs(self.preset, "image_stacking"))
        )
        if self.output_folder is None:
            return image
        return (
            image
            >> Plot(folder_path=self.output_folder, params={"normalize": True})
            >> Save(folder_path=self.output_folder)
        )


class PassiveImaging(WindowImaging):
    """Noise segments selected by their f-k energy, whitened and normalized, cross-correlated and
    stacked, then a dispersion image; every segment's score drawn, kept or not."""

    preset: PassivePreset

    def pipeline(self) -> Pipeline:
        preset, folder = self.preset, self.output_folder
        selection = Selection(**transformer_kwargs(preset, "selection", flip_negatives=True))
        head = load_preprocessed(self.window, self.records_folder) >> Slice(
            **transformer_kwargs(preset, "slicing")
        )
        chosen = (
            head >> selection
            if folder is None
            else head >> selection >> PlotSelection(selection=selection, folder_path=folder)
        )
        stacked = (
            chosen
            >> Whiten(**transformer_kwargs(preset, "whitening"))
            >> Normalize(**transformer_kwargs(preset, "normalization"))
            >> Apodize(method="hanning", params={"taper_fraction": 0.1})
            >> Correlate(method="cross", params={"virtual_source_index": 0, "part": "causal"})
            >> Stack(**transformer_kwargs(preset, "stacking"))
        )
        return _imaged(stacked, self.dispersion(), folder)


class PassiveActiveImaging(WindowImaging):
    """Interferometry on the window's shots: each gather cross-correlated with the receiver
    nearest its shot (and flipped when the shot is past the window's far end), the correlations
    stacked, then a dispersion image. To correlate the surface waves alone, the preprocessing's
    muting keeps them (its velocities)."""

    preset: PassiveActivePreset

    def pipeline(self) -> Pipeline:
        stacked = (
            load_preprocessed(self.window, self.records_folder)
            >> Apodize(method="hanning", params={"taper_fraction": 0.1})
            >> ActiveShotCorrelation(method="cross")
            >> Stack(**transformer_kwargs(self.preset, "stacking"))
        )
        return _imaged(stacked, self.dispersion(), self.output_folder)


def _imaged(stacked: Pipeline, dispersion: Dispersion, folder: Path | None) -> Pipeline:
    """`stacked`, a window's stacked correlations, then their `dispersion` image; with a folder,
    the correlations saved, with their figure and spectra, and the image with its figure."""
    if folder is None:
        return stacked >> dispersion
    return (
        stacked
        >> Save(folder_path=folder)
        >> Plot(folder_path=folder)
        >> PlotSpectra(folder_path=folder)
        >> dispersion
        >> Plot(folder_path=folder, params={"normalize": True})
        >> Save(folder_path=folder)
    )


# Each mode's imaging.
IMAGINGS: dict[ProcessingMode, type[WindowImaging]] = {
    ProcessingMode.ACTIVE: ActiveImaging,
    ProcessingMode.PASSIVE: PassiveImaging,
    ProcessingMode.PASSIVE_ACTIVE: PassiveActiveImaging,
}


def window_imaging(
    preset: ActivePreset | PassivePreset,
    window: Window,
    records_folder: Path,
    output_folder: Path | None = None,
    *,
    wave_type: WaveType,
) -> WindowImaging:
    """The imaging of `window` as `preset` says, from the preprocessed records in
    `records_folder`, of the `wave_type` waves they hold."""
    return IMAGINGS[preset.mode](
        preset=preset,
        window=window,
        records_folder=records_folder,
        wave_type=wave_type,
        output_folder=output_folder,
    )


def image_of(
    preset: ActivePreset | PassivePreset,
    window: Window,
    records_folder: Path,
    *,
    wave_type: WaveType,
) -> DispersionImage:
    """The window's dispersion image of `wave_type` waves as its imaging makes it, in memory: no
    file written."""
    (image,) = window_imaging(preset, window, records_folder, wave_type=wave_type).transform()
    return image


def window_records(window: Window, streams: Mapping[str, Stream]) -> list[Stream]:
    """The window's records from `streams` (each record's, by its file's name; its records
    before their muting, say), cut to the window's receivers as load_preprocessed cuts the saved
    ones."""
    records: list[Stream] = []
    for i, name in enumerate(window.records):
        stream = streams[name]
        indices = (
            window.receiver_indices_by_record[i]
            if window.receiver_indices_by_record
            else window.receiver_indices
        )
        records.append(
            Stream(
                amplitudes=stream.amplitudes[indices, :],
                times=stream.times,
                sampling_frequency=stream.sampling_frequency,
                acquisition=window.acquisitions[i],
            )
        )
    return records


def window_correlations(
    preset: PassiveActivePreset, window: Window, streams: Mapping[str, Stream]
) -> Stream:
    """The window's stacked correlations made from `streams` as its pipeline makes them from
    the saved records: what a muted line's correlations are measured on, its records before their
    muting (a muting zeroes their noise, and the correlations' after the slowest arrival)."""
    records = Apodize(method="hanning", params={"taper_fraction": 0.1}).transform(
        window_records(window, streams)
    )
    correlated = ActiveShotCorrelation(method="cross").transform(records)
    return Stack(**transformer_kwargs(preset, "stacking")).transform(correlated)[0]
