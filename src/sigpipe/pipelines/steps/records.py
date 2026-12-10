"""The steps of sigpipe.algorithms.records.processing: a record's streams processed. Each step is its
function's settings, named as its function in CamelCase; one over every stream at once (the f-k
selection) gives what its function gives of them all, a stack one stack a geometry (StackStep)."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, override

import matplotlib.pyplot as plt
from pydantic import Field

from sigpipe.algorithms.records.arrivals import pick_arrivals
from sigpipe.algorithms.records.processing.apodization import apodize_hanning
from sigpipe.algorithms.records.processing.correlation import correlate_active_shot, correlate_cross
from sigpipe.algorithms.records.processing.detrending.constant import detrend_constant
from sigpipe.algorithms.records.processing.detrending.linear import detrend_linear
from sigpipe.algorithms.records.processing.filtering import filter_iir
from sigpipe.algorithms.records.processing.flipping import flip
from sigpipe.algorithms.records.processing.muting import mute
from sigpipe.algorithms.records.processing.normalization import normalize_onebit
from sigpipe.algorithms.records.processing.padding import pad
from sigpipe.algorithms.records.processing.residual_phase import arrival_residual_phase
from sigpipe.algorithms.records.processing.segmentation import slice_segments
from sigpipe.algorithms.records.processing.selection import (
    fk_ratio,
    select_by_ratio,
    selection_fk,
    selection_scores,
)
from sigpipe.algorithms.records.processing.shifting import shift
from sigpipe.algorithms.records.processing.stacking.linear import stack_linear
from sigpipe.algorithms.records.processing.stacking.phase_weighted import stack_phase_weighted
from sigpipe.algorithms.records.processing.stacking.root import stack_root
from sigpipe.algorithms.records.processing.stacking.stacked import geometry_groups
from sigpipe.algorithms.records.processing.whitening.onebit import whiten_onebit
from sigpipe.algorithms.records.processing.whitening.onebit_apodized import whiten_onebit_apodized
from sigpipe.algorithms.records.processing.whitening.savgol import whiten_savgol
from sigpipe.algorithms.records.processing.whitening.stft_onebit import whiten_stft_onebit
from sigpipe.algorithms.records.processing.whitening.stft_savgol import whiten_stft_savgol
from sigpipe.figures.records import plot_selection
from sigpipe.figures.style import save_figure
from sigpipe.objects.model import NonNegative, Positive
from sigpipe.objects.records.stream import FlipAxis, Stream
from sigpipe.pipelines.step import EachStep, Step


class PickArrivals(EachStep[Stream, Stream]):
    """Each stream with one more arrival on each trace picked: its envelope's maximum between
    its bounds (pick_arrivals)."""

    step: Literal["PickArrivals"] = "PickArrivals"
    label: str = ""
    traces_to_pick: tuple[int, ...] | None = Field(default=None, description="None: every trace")
    min_times_s: tuple[float, ...] | None = Field(default=None, description="s, a trace each")
    max_times_s: tuple[float, ...] | None = Field(default=None, description="s, a trace each")

    @override
    def __call__(self, item: Stream) -> Stream:
        return pick_arrivals(
            item,
            label=self.label,
            traces_to_pick=self.traces_to_pick,
            min_times_s=self.min_times_s,
            max_times_s=self.max_times_s,
        )


# A filter left without its top stops just below the Nyquist frequency: filter_iir requires
# max_frequency_hz below it.
IIR_MAX_FREQUENCY_NYQUIST_FRACTION = 0.95

# The files SelectionFK writes in a folder: Selection_0000.json and Selection_0000.png.
SELECTION_STEM = "Selection"


class ApodizeHanning(EachStep[Stream, Stream]):
    """Each trace tapered by a Hanning window at its ends (apodize_hanning)."""

    step: Literal["ApodizeHanning"] = "ApodizeHanning"
    taper_fraction: NonNegative = Field(
        default=0.1, le=0.5, description="of each trace, at each end"
    )

    @override
    def __call__(self, item: Stream) -> Stream:
        return apodize_hanning(item, taper_fraction=self.taper_fraction)


class CorrelateCross(Step):
    """Each stream cross-correlated on its virtual source's trace (correlate_cross): its causal
    lags, its acausal ones, or both, a stream each."""

    step: Literal["CorrelateCross"] = "CorrelateCross"
    virtual_source_index: int
    part: Literal["causal", "acausal", "both"] = "both"

    def __call__(self, item: Stream) -> list[Stream]:
        return correlate_cross(item, virtual_source_index=self.virtual_source_index, part=self.part)

    @override
    def run(self, items: Sequence[Stream], folder: Path | None = None) -> list[Stream]:
        return [correlated for item in items for correlated in self(item)]


class CorrelateActiveShot(Step):
    """Each shot's gather correlated on its receiver nearest the shot, on its true geometry
    (correlate_active_shot); a shot inside the line gives none."""

    step: Literal["CorrelateActiveShot"] = "CorrelateActiveShot"

    def __call__(self, item: Stream) -> Stream | None:
        return correlate_active_shot(item)

    @override
    def run(self, items: Sequence[Stream], folder: Path | None = None) -> list[Stream]:
        return [correlated for item in items if (correlated := self(item)) is not None]


class DetrendConstant(EachStep[Stream, Stream]):
    """Each trace's mean removed (detrend_constant)."""

    step: Literal["DetrendConstant"] = "DetrendConstant"

    @override
    def __call__(self, item: Stream) -> Stream:
        return detrend_constant(item)


class DetrendLinear(EachStep[Stream, Stream]):
    """Each trace's linear trend removed (detrend_linear)."""

    step: Literal["DetrendLinear"] = "DetrendLinear"

    @override
    def __call__(self, item: Stream) -> Stream:
        return detrend_linear(item)


class FilterIIR(EachStep[Stream, Stream]):
    """A Butterworth band-pass filter (filter_iir). `max_frequency_hz` left to None: 0.95 of the
    stream's Nyquist frequency."""

    step: Literal["FilterIIR"] = "FilterIIR"
    min_frequency_hz: NonNegative = Field(default=0.0, description="Hz; 0: a low-pass")
    max_frequency_hz: Positive | None = Field(
        default=None, description="Hz; None: 0.95 of the stream's Nyquist frequency"
    )
    order: int = Field(default=4, gt=0)

    def max_frequency_at(self, sampling_frequency_hz: float) -> float:
        """Its top on a stream sampled at `sampling_frequency_hz`."""
        if self.max_frequency_hz is not None:
            return self.max_frequency_hz
        return IIR_MAX_FREQUENCY_NYQUIST_FRACTION * sampling_frequency_hz / 2

    @override
    def __call__(self, item: Stream) -> Stream:
        return filter_iir(
            item,
            min_frequency_hz=self.min_frequency_hz,
            max_frequency_hz=self.max_frequency_at(item.sampling_frequency_hz),
            order=self.order,
        )


class Flip(EachStep[Stream, Stream]):
    """Each stream flipped in space or in time (flip): in space, its receivers reversed with its
    traces or left in place, as `flip_acquisition` says."""

    step: Literal["Flip"] = "Flip"
    axis: FlipAxis = FlipAxis.SPACE
    flip_acquisition: bool = Field(
        description="in space, whether the receivers are reversed with their traces"
    )

    @override
    def __call__(self, item: Stream) -> Stream:
        return flip(item, axis=self.axis, flip_acquisition=self.flip_acquisition)


class Mute(EachStep[Stream, Stream]):
    """Each trace muted outside the times and velocities given (mute). `pulse_duration_s` left to
    None: one sample, the window never empty at the shot."""

    step: Literal["Mute"] = "Mute"
    min_time_s: NonNegative | None = Field(default=None, description="s; None: none")
    max_time_s: Positive | None = Field(default=None, description="s; None: none")
    min_velocity_m_per_s: NonNegative | None = Field(default=None, description="m/s; None: none")
    max_velocity_m_per_s: Positive | None = Field(default=None, description="m/s; None: none")
    pulse_duration_s: NonNegative | None = Field(default=None, description="s; None: one sample")
    taper_sample_count: int = Field(default=0, ge=0, description="samples")

    def pulse_duration_at(self, sampling_frequency_hz: float) -> float:
        """What it keeps after the slowest arrival on a stream sampled at
        `sampling_frequency_hz`."""
        return (
            self.pulse_duration_s
            if self.pulse_duration_s is not None
            else 1 / sampling_frequency_hz
        )

    @override
    def __call__(self, item: Stream) -> Stream:
        return mute(
            item,
            min_time_s=self.min_time_s,
            max_time_s=self.max_time_s,
            min_velocity_m_per_s=self.min_velocity_m_per_s,
            max_velocity_m_per_s=self.max_velocity_m_per_s,
            pulse_duration_s=self.pulse_duration_at(item.sampling_frequency_hz),
            taper_sample_count=self.taper_sample_count,
        )


class NormalizeOnebit(EachStep[Stream, Stream]):
    """Each sample replaced by its sign (normalize_onebit)."""

    step: Literal["NormalizeOnebit"] = "NormalizeOnebit"

    @override
    def __call__(self, item: Stream) -> Stream:
        return normalize_onebit(item)


class Pad(EachStep[Stream, Stream]):
    """Each trace padded with zeros (pad)."""

    step: Literal["Pad"] = "Pad"
    sample_count: int = Field(ge=0, description="samples")
    taper_sample_count: int = Field(default=0, ge=0, description="samples")

    @override
    def __call__(self, item: Stream) -> Stream:
        return pad(item, sample_count=self.sample_count, taper_sample_count=self.taper_sample_count)


class ArrivalResidualPhase(EachStep[Stream, Stream]):
    """Each trace's residual phase at its arrival (arrival_residual_phase)."""

    step: Literal["ArrivalResidualPhase"] = "ArrivalResidualPhase"
    frequency_hz: Positive = Field(description="Hz")

    @override
    def __call__(self, item: Stream) -> Stream:
        return arrival_residual_phase(item, frequency_hz=self.frequency_hz)


class SliceSegments(Step):
    """Each stream cut into segments (slice_segments), every segment of every stream given on."""

    step: Literal["SliceSegments"] = "SliceSegments"
    segment_duration_s: Positive = Field(description="s")
    segment_step_s: Positive = Field(description="s")

    def __call__(self, item: Stream) -> list[Stream]:
        return slice_segments(
            item, segment_duration_s=self.segment_duration_s, segment_step_s=self.segment_step_s
        )

    @override
    def run(self, items: Sequence[Stream], folder: Path | None = None) -> list[Stream]:
        return [segment for item in items for segment in self(item)]


def _save_selection(
    scores: Sequence[tuple[float, bool]],
    threshold: float,
    flip_negatives: bool,
    folder: Path,
) -> Path:
    """The selection in `folder`: its figure (`Selection_0000.png`, plot_selection) and its data
    (`Selection_0000.json`, Selection), for whoever shows it, without measuring it again.
    Returns the figure's path."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{SELECTION_STEM}_0000"
    selection = selection_scores(scores, threshold, flip_negatives)
    selection.save(path.with_suffix(".json"))
    figure = plot_selection(selection)
    save_figure(figure, path.with_suffix(".png"))
    plt.close(figure)
    return path.with_suffix(".png")


class SelectionFK(Step):
    """The streams whose f-k energy runs one way enough (selection_fk). In a pipeline, ValueError
    when it keeps none; in a folder, its selection is written there, each stream's ratio and
    whether it was kept, with its figure."""

    step: Literal["SelectionFK"] = "SelectionFK"
    threshold: NonNegative = Field(le=1)
    min_velocity_m_per_s: NonNegative | None = Field(default=None, description="m/s; None: none")
    max_velocity_m_per_s: Positive | None = Field(default=None, description="m/s; None: none")
    flip_negatives: bool = False

    def __call__(self, item: Stream) -> Stream | None:
        return selection_fk(
            item,
            threshold=self.threshold,
            min_velocity_m_per_s=self.min_velocity_m_per_s,
            max_velocity_m_per_s=self.max_velocity_m_per_s,
            flip_negatives=self.flip_negatives,
        )

    @override
    def run(self, items: Sequence[Stream], folder: Path | None = None) -> list[Stream]:
        scores: list[tuple[float, bool]] = []
        kept: list[Stream] = []
        for item in items:
            ratio = fk_ratio(item, self.min_velocity_m_per_s, self.max_velocity_m_per_s)
            chosen = select_by_ratio(item, ratio, self.threshold, self.flip_negatives)
            scores.append((ratio, chosen is not None))
            if chosen is not None:
                kept.append(chosen)
        if not kept:
            # Said here: the steps after it would only find nothing to work on.
            raise ValueError(
                f"The f-k selection kept none of the {len(items)} segments (|f-k ratio| > "
                f"{self.threshold}): lower its threshold"
            )
        if folder is not None:
            _save_selection(scores, self.threshold, self.flip_negatives, folder)
        return kept


class Shift(EachStep[Stream, Stream]):
    """Each stream's time origin moved to its trigger (shift). `trigger_time_s` left to None: each
    stream's own (Stream.trigger_time_s, as its file says it), a stream whose trigger is not
    known left as recorded."""

    step: Literal["Shift"] = "Shift"
    trigger_time_s: NonNegative | None = Field(
        default=None, description="s; None: each stream's own, as its file says it"
    )

    @override
    def __call__(self, item: Stream) -> Stream:
        given_s = self.trigger_time_s
        trigger_time_s = given_s if given_s is not None else item.trigger_time_s
        return item if trigger_time_s is None else shift(item, trigger_time_s=trigger_time_s)


class StackStep(Step, ABC):
    """A step whose function stacks streams of one geometry into one, refusing others. In a
    pipeline, it stacks a geometry at a time: a stack each group of streams whose traces lie at
    the same distances from their sources (geometry_groups), in the order the groups first
    appear. A window whose traces are as far from its last receiver as from its first gives one;
    a passive-active window holding an excluded trace or relief, its near shots' and its far
    shots' (a window's report says so: stack_measures)."""

    @abstractmethod
    def __call__(self, items: Sequence[Stream]) -> Stream:
        """Its function on `items`."""

    @override
    def run(self, items: Sequence[Stream], folder: Path | None = None) -> list[Stream]:
        return [self(group) for group in geometry_groups(items)]


class StackLinear(StackStep):
    """The streams stacked into one, linearly (stack_linear)."""

    step: Literal["StackLinear"] = "StackLinear"

    @override
    def __call__(self, items: Sequence[Stream]) -> Stream:
        return stack_linear(list(items))


class StackRoot(StackStep):
    """The streams stacked into one by their nth root (stack_root)."""

    step: Literal["StackRoot"] = "StackRoot"
    root_order: int = Field(default=2, ge=1)

    @override
    def __call__(self, items: Sequence[Stream]) -> Stream:
        return stack_root(list(items), root_order=self.root_order)


class StackPhaseWeighted(StackStep):
    """The streams stacked into one, each sample weighted by how well its phase agrees across
    them (stack_phase_weighted)."""

    step: Literal["StackPhaseWeighted"] = "StackPhaseWeighted"
    coherence_power: int = Field(default=2, ge=0)

    @override
    def __call__(self, items: Sequence[Stream]) -> Stream:
        return stack_phase_weighted(list(items), coherence_power=self.coherence_power)


class WhitenOnebit(EachStep[Stream, Stream]):
    """Each trace's spectrum flattened to one (whiten_onebit)."""

    step: Literal["WhitenOnebit"] = "WhitenOnebit"

    @override
    def __call__(self, item: Stream) -> Stream:
        return whiten_onebit(item)


class WhitenOnebitApodized(EachStep[Stream, Stream]):
    """Each trace's spectrum flattened in a band, tapered at its edges (whiten_onebit_apodized).
    `max_frequency_hz` left to None: the stream's Nyquist frequency."""

    step: Literal["WhitenOnebitApodized"] = "WhitenOnebitApodized"
    min_frequency_hz: NonNegative = Field(default=0.0, description="Hz")
    max_frequency_hz: Positive | None = Field(
        default=None, description="Hz; None: the stream's Nyquist frequency"
    )
    taper_bandwidth_hz: Positive = Field(default=5.0, description="Hz")

    def max_frequency_at(self, sampling_frequency_hz: float) -> float:
        """Its band's top on a stream sampled at `sampling_frequency_hz`."""
        return (
            self.max_frequency_hz
            if self.max_frequency_hz is not None
            else sampling_frequency_hz / 2
        )

    @override
    def __call__(self, item: Stream) -> Stream:
        return whiten_onebit_apodized(
            item,
            min_frequency_hz=self.min_frequency_hz,
            max_frequency_hz=self.max_frequency_at(item.sampling_frequency_hz),
            taper_bandwidth_hz=self.taper_bandwidth_hz,
        )


class WhitenSavgol(EachStep[Stream, Stream]):
    """Each trace's spectrum divided by its smoothed self (whiten_savgol)."""

    step: Literal["WhitenSavgol"] = "WhitenSavgol"
    smoothing_bin_count: int = Field(default=11, ge=3, description="frequency bins, odd")
    smoothing_order: int = Field(default=1, ge=0)
    water_level: Positive = 1e-10

    @override
    def __call__(self, item: Stream) -> Stream:
        return whiten_savgol(
            item,
            smoothing_bin_count=self.smoothing_bin_count,
            smoothing_order=self.smoothing_order,
            water_level=self.water_level,
        )


class WhitenSTFTOnebit(EachStep[Stream, Stream]):
    """Each trace whitened to one, frame by frame (whiten_stft_onebit)."""

    step: Literal["WhitenSTFTOnebit"] = "WhitenSTFTOnebit"
    frame_duration_s: Positive = Field(description="s")

    @override
    def __call__(self, item: Stream) -> Stream:
        return whiten_stft_onebit(item, frame_duration_s=self.frame_duration_s)


class WhitenSTFTSavgol(EachStep[Stream, Stream]):
    """Each trace whitened by its smoothed spectrum, frame by frame (whiten_stft_savgol)."""

    step: Literal["WhitenSTFTSavgol"] = "WhitenSTFTSavgol"
    frame_duration_s: Positive = Field(description="s")
    smoothing_bin_count: int = Field(default=11, ge=3, description="frequency bins, odd")
    smoothing_order: int = Field(default=1, ge=0)
    water_level: Positive = 1e-10

    @override
    def __call__(self, item: Stream) -> Stream:
        return whiten_stft_savgol(
            item,
            frame_duration_s=self.frame_duration_s,
            smoothing_bin_count=self.smoothing_bin_count,
            smoothing_order=self.smoothing_order,
            water_level=self.water_level,
        )
