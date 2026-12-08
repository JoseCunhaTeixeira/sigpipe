"""The steps of sigpipe.algorithms.picking: curves picked on dispersion images, arrivals on
streams. Every curve picker gives each image's curves as one DispersionCurves, the curves of one
place; an image where it picks none gives none."""

from collections.abc import Sequence
from pathlib import Path
from typing import Literal, override

from pydantic import Field

from sigpipe.algorithms.picking.arrivals import pick_arrivals
from sigpipe.algorithms.picking.box import pick_box
from sigpipe.algorithms.picking.lasso import pick_lasso
from sigpipe.algorithms.picking.tracking.modes import pick_modes
from sigpipe.objects.dispersion import DispersionCurve, DispersionCurves, DispersionImage
from sigpipe.objects.picking import Picking
from sigpipe.objects.stream import Stream
from sigpipe.pipelines.step import EachStep, Step


class PickBox(Step):
    """The curves of `modes` picked on each image within each mode's bounds (pick_box): the
    brightest peak of each column within them."""

    step: Literal["PickBox"] = "PickBox"
    modes: list[int]
    min_frequencies: list[float | None] | None = Field(default=None, description="Hz, a mode each")
    max_frequencies: list[float | None] | None = Field(default=None, description="Hz, a mode each")
    min_velocities: list[float | None] | None = Field(default=None, description="m/s, a mode each")
    max_velocities: list[float | None] | None = Field(default=None, description="m/s, a mode each")
    min_wavelengths: list[float | None] | None = Field(default=None, description="m, a mode each")
    max_wavelengths: list[float | None] | None = Field(default=None, description="m, a mode each")
    modeled_curves: list[DispersionCurve | None] | None = None
    modeled_velocity_margins: list[float | None] | None = Field(
        default=None, description="m/s, a mode each"
    )
    resample_over_wavelength: bool = False

    def __call__(self, item: DispersionImage) -> DispersionCurves | None:
        return pick_box(
            item,
            modes=self.modes,
            min_frequencies=self.min_frequencies,
            max_frequencies=self.max_frequencies,
            min_velocities=self.min_velocities,
            max_velocities=self.max_velocities,
            min_wavelengths=self.min_wavelengths,
            max_wavelengths=self.max_wavelengths,
            modeled_curves=self.modeled_curves,
            modeled_velocity_margins=self.modeled_velocity_margins,
            resample_over_wavelength=self.resample_over_wavelength,
        )

    @override
    def run(
        self, items: Sequence[DispersionImage], folder: Path | None = None
    ) -> list[DispersionCurves]:
        return [curves for item in items if (curves := self(item)) is not None]


class PickLasso(Step):
    """The curve of `mode` picked on each image inside `polygon`, its (frequency, velocity)
    vertices (pick_lasso); in a pipeline, each image's curve as its DispersionCurves."""

    step: Literal["PickLasso"] = "PickLasso"
    polygon: list[tuple[float, float]] = Field(description="(Hz, m/s) vertices")
    mode: int = Field(ge=0)

    def __call__(self, item: DispersionImage) -> DispersionCurve:
        return pick_lasso(item, polygon=self.polygon, mode=self.mode)

    @override
    def run(
        self, items: Sequence[DispersionImage], folder: Path | None = None
    ) -> list[DispersionCurves]:
        return [DispersionCurves(curves=(self(item),)) for item in items]


class PickModes(Step):
    """The curves of the modes the ridge tracker finds on each image, from mode 0 up
    (pick_modes)."""

    step: Literal["PickModes"] = "PickModes"
    picking: Picking = Picking()

    def __call__(self, item: DispersionImage) -> DispersionCurves | None:
        return pick_modes(item, self.picking)

    @override
    def run(
        self, items: Sequence[DispersionImage], folder: Path | None = None
    ) -> list[DispersionCurves]:
        return [curves for item in items if (curves := self(item)) is not None]


class PickArrivals(EachStep[Stream, Stream]):
    """Each stream with one more arrival on each trace picked: its envelope's maximum between
    its bounds (pick_arrivals)."""

    step: Literal["PickArrivals"] = "PickArrivals"
    label: str = ""
    traces_to_pick: list[int] | None = Field(default=None, description="None: every trace")
    min_times: list[float] | None = Field(default=None, description="s, a trace each")
    max_times: list[float] | None = Field(default=None, description="s, a trace each")

    @override
    def __call__(self, item: Stream) -> Stream:
        return pick_arrivals(
            item,
            label=self.label,
            traces_to_pick=self.traces_to_pick,
            min_times=self.min_times,
            max_times=self.max_times,
        )
