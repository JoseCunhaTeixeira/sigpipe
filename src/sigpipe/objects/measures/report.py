"""A unit's report, saved beside it in a run's folder, `<Kind>_Report_<index>.json` (`report_path`
says where, `reported` whether it is there and as new as the unit): its measures, each judged
against its limit as it was then (sigpipe.objects.measures.limits), and the numbers they were made of,
never a copy of the unit itself. The function that writes a unit saves its report
(`report.save(report_path(unit))`); whoever needs its checks reads it
(`SignalReport.load(report_path(unit))`, once `reported(unit)`). A record's and a window's stacked
correlations' (SignalReport), an image's (ImageReport), a picked curve's (CurveReport, the pick on
its image: PickMeasures), an inverted model's (ModelReport, what the inversion says of its
models: InversionMeasures) and a soil column's (SoilReport, PetroMeasures); the measures are made
by sigpipe.algorithms.measures."""

from pathlib import Path
from typing import Annotated, Literal

from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.inversion.inversion import ModelName
from sigpipe.objects.model import Array, Model, array_schema

# The depth bins the kept models' interfaces are counted in (m).
INTERFACE_DEPTH_STEP_M = 0.5


def report_path(unit: Path) -> Path:
    """Where the report of the unit in file `unit` is: beside it, named by the unit's kind and
    index, its name's first and last parts (Stream_0000.hdf5: Stream_Report_0000.json)."""
    parts = unit.stem.split("_")
    return unit.with_name(f"{parts[0]}_Report_{parts[-1]}.json")


def reported(unit: Path) -> bool:
    """Whether the unit in file `unit` holds its report: both saved, the report as new as the
    unit (not written again since)."""
    path = report_path(unit)
    return unit.exists() and path.exists() and path.stat().st_mtime_ns >= unit.stat().st_mtime_ns


def number_text(value: float) -> str:
    """A number as the measures' texts say it: to the hundredth, without trailing zeros."""
    return f"{round(float(value), 2):g}"


# What a measure's value is, as it is read: a number in its unit; a fraction, a part of a whole or
# a difference relative to a value (0.25: 25 %); a boolean (1 yes, 0 no); a number judged by its
# size whichever its sign (two_sided: within ±its threshold); a depth into the model whose None
# says the whole of it (whole_model: informed to its bottom), not that it could not be measured.
type MeasureKind = Literal["number", "fraction", "boolean", "two_sided", "whole_model"]


class Measure(Model):
    """One measurement against its limit: the value must stay above it (min) or below it (max);
    without one, reported only. `kind`: what its value is (MeasureKind); `unit`: its value's (""
    for none: a count, a fraction, a ratio); `of`: the object it describes (signal, spectrum,
    ...); `over`: what it covers ("52 of 96 traces, within 63.35 m of the shot")."""

    name: str
    kind: MeasureKind
    value: float | None  # None: could not be measured
    threshold: float | None = None
    bound: Literal["min", "max"] | None = None
    passed: bool
    unit: str
    of: str | None = None  # None: not said
    over: str | None = None


class Report(Model):
    """A unit's measures, each with its verdict at the limits it was judged at, and the numbers
    they were made of: what a unit's report holds, saved beside it (report_path)."""

    measures: tuple[Measure, ...]


class DirectWave(Model):
    """The direct wave's line through the first breaks nearest the shot: its time at the shot (the
    trigger's error, s), its velocity (m/s) and the breaks' scatter about it (s)."""

    trigger_error_s: float
    velocity_m_per_s: float
    scatter_s: float


class SignalReport(Report):
    """A signal's measures, and what its checks act on: where its noise was measured, its
    usable band, its first breaks' fit; a record's, each trace's SNR by its distance from the
    shot and the profile's reach it was measured within."""

    noise_window: str | None = None  # where the noise was measured, "…, before the muting" too
    median_snr_db: float | None = None
    usable_band_hz: tuple[float, float] | None = None  # Hz, the whole of it
    imaged_band_hz: tuple[float, float] | None = (
        None  # Hz, the part of it the images use, its SNR's
    )
    median_coherence: float | None = None
    direct_wave: DirectWave | None = None
    first_break_scatter_s: float | None = None  # s, of every break about a line through them all
    pulse_duration_s: float | None = None  # s
    # Each trace's distance from the shot (m) and its SNR (dB), on the record before its muting:
    # what the profile's reach is found from (profile_reach).
    trace_distances_m: Array | None = None
    trace_snrs_db: Array | None = None
    reach_m: float | None = None  # m, the profile's reach the record was measured within
    # A window's stack of correlations: its virtual source, the receiver they are taken on (a
    # window of two geometries holds a stack each, each from its own).
    virtual_source: Coordinate | None = None


class ImageReport(Report):
    """A dispersion image's measures, and what its checks act on."""

    coherent_columns: Annotated[
        Array, array_schema(1, "boolean")
    ]  # bool, by column (frequency): its peak over the level
    coherent_band_hz: tuple[float, float] | None = None  # Hz, the coherent columns' span
    # Coherent columns peaking at the grid's lowest velocity, and at its highest (among those the
    # window resolves); None: no coherent column.
    low_edge_column_count: int | None = None
    high_edge_column_count: int | None = None
    competing_columns: Annotated[Array, array_schema(1, "boolean")] | None = (
        None  # bool, by column: a second ridge
    )
    coherent_band_fraction: float | None = None  # the fraction of the usable band it covers
    usable_band_hz: tuple[float, float] | None = (
        None  # Hz, the records' usable band within the image
    )


class PickMeasures(Model):
    """The measures of mode 0's curve on its image; with no ridge (no curve, or fewer than 2 of
    the image's frequencies within its band), only how many points it was sampled on."""

    point_count: int
    band_hz: tuple[float, float] | None = None  # Hz
    sharpness: float | None = None
    prominence: float | None = None
    on_data_fraction: float | None = None
    constant_wavelength_fraction: float | None = None
    on_ridge_fraction: float | None = None


class CurveReport(Report):
    """A picked curve's measures, and what its checks act on: its points by wavelength. A value
    not measured (no curve, too few points) is None."""

    pick: PickMeasures  # the pick on its image
    frequencies_hz: Array | None = None  # the curve's, by wavelength
    velocities_m_per_s: Array | None = None
    wavelengths_m: Array | None = None
    min_wavelength_m: float | None = None  # λmin, twice the receiver spacing
    max_wavelength_m: float | None = None  # λmax, the window's reach
    aliased_fraction: float | None = None  # fraction of the curve under λmin, by metres covered
    beyond_reach_fraction: float | None = None  # ...over λmax
    wavelength_ratio: float | None = None  # the longest wavelength over the shortest
    largest_jump: float | None = None  # the largest relative step to the next point (2 at least)
    air_wave_fraction: float | None = None  # fraction in the air wave's band, by metres covered
    # Velocity against wavelength, rank correlation (3 points at least, neither flat).
    wavelength_trend_ratio: float | None = None
    # The velocities' uncertainty over the velocity, median over the points with one.
    median_relative_uncertainty: float | None = None


class BandFit(Model):
    """A model's fit to the picked curve over one band of wavelengths."""

    wavelength_band_m: tuple[float, float]  # m
    point_count: int
    normalized_rms: float | None  # RMS of (picked - modeled) / uncertainty; None: no mode there
    residual: float | None  # median (modeled - picked) / modeled: the residual, signed


class ModelFit(Model):
    """A model's forward-modeled mode 0 against the picked curve."""

    # One the measures measure (algorithms.measures.model.MODELS), or the soil column's.
    model: ModelName | Literal["petro"]
    normalized_rms: float | None  # over every point the model has a mode at; None: at none
    missing_point_count: int  # picked points at which the model has no mode 0
    bands: tuple[BandFit, ...]  # short wavelengths first
    lowest_missing_frequency_hz: float | None  # Hz, the lowest of those points'; None: none missing


class BoundFraction(Model):
    """How much of the posterior of one parameter lies at one of its prior's bounds."""

    # Each layer's Vs and thickness (shear_velocity_m_per_s_of_layer_1, ...,
    # thickness_m_of_layer_1, ...: sigpipe.objects.inversion.chains) when the layers are given;
    # when the data chose them: shear_velocity_m_per_s_of_top_layer,
    # shear_velocity_m_per_s_of_half_space, depth_m_of_deepest_interface, layer_count
    parameter: str
    bound: Literal["min", "max"]
    value: float  # the bound
    fraction: float  # of the samples within the watched edge of the prior's range


class ModeCheck(Model):
    """A picked curve against the modes of the layered median: its normalized RMS to each (its
    residuals' RMS in its picks' uncertainties; None where the mode does not exist over half its
    points), and the mode it fits best: a curve that fits another mode far better than its own
    may be that mode."""

    mode: int
    normalized_rms_by_mode: dict[int, float | None]
    best_mode: int | None


class InversionMeasures(Model):
    """One window's inversion, measured."""

    fits: tuple[ModelFit, ...]  # in the order of algorithms.measures.model.MODELS
    # Split R-hat per series (sigpipe.objects.inversion.chains' names): Vs at depths, the layers'
    # own values when given, the number of layers, the noise factor; None: not measurable.
    rhats: dict[str, float | None]
    watched_series: tuple[str, ...]  # the series whose agreement judges the chains: Vs at depths
    # Effective samples per series over every chain (rank-normalized, split chains), and the
    # chains' mean lag-1 autocorrelation of the saved samples; None: not measurable.
    effective_sample_sizes: dict[str, float | None]
    autocorrelations: dict[str, float | None]
    acceptance_fractions: tuple[float, ...]  # per chain, the fraction of its moves accepted
    # Each series' 10th, 50th and 90th percentiles over every chain: its median and where the
    # middle 80 % of its samples lie.
    percentiles: dict[str, tuple[float, float, float]]
    chain_sample_count: int  # the samples each chain kept
    bound_fractions: tuple[BoundFraction, ...]  # the most piled first
    # The depth informed, m: where the kept models' uncertainty of Vs gets too high
    # (ModelLimits.max_informed_uncertainty); None: it never does, all of the column informed.
    informed_depth_m: float | None
    max_depth_m: float  # m, the bottom of the models sigpipe builds
    depths_m: tuple[float, ...]  # m, where the monitored model's Vs is reported
    shear_velocities_m_per_s: tuple[float, ...]  # m/s, its Vs at `depths_m`
    layered_shear_velocities_m_per_s: tuple[float, ...]  # m/s, the layered median's, top down
    layered_interface_depths_m: tuple[float, ...]  # m, the layered median's interfaces
    # Per INTERFACE_DEPTH_STEP_M from the surface down to the bottom, the fraction of the kept
    # models with an interface there.
    interface_fractions: tuple[float, ...]
    mode_checks: tuple[ModeCheck, ...]  # each picked curve against the layered median's modes

    def fit(self, model: ModelName) -> ModelFit:
        return next(fit for fit in self.fits if fit.model == model)


class ModelReport(Report):
    """An inverted model's measures, and what its checks act on: the inversion measured
    (`inversion`) and what its measures were judged by."""

    inversion: InversionMeasures
    worst_rhat: float | None  # over the series watched
    min_ess: float | None  # the fewest effective samples over them
    median_acceptance_fraction: float | None  # the chains', the fraction of their moves accepted
    chains_agree: bool  # the chains agree, with enough samples each
    converged: bool  # ...and enough independent samples
    model_depth_m: float  # m, the deepest the half-space's top may be
    informed: bool  # its depth informed at least min_informed_fraction of `model_depth_m`
    least_contrast: float | None  # the least between adjacent layers
    least_contrast_layer: int | None  # the upper of those two layers, its index
    most_at_bound: BoundFraction | None  # the parameter most at a bound

    @property
    def informed_depth_m(self) -> float | None:
        """The depth informed (m; None: all of it): its inversion's measure."""
        return self.inversion.informed_depth_m


class PetroMeasures(Model):
    """One window's petrophysical inversion, measured."""

    silex_model: str
    fit: ModelFit  # the curve the soil column gives back, against the pick
    water_table_depth_m: float  # m
    depths_m: tuple[float, ...]  # m, where the rock physics' Vs is reported
    shear_velocities_m_per_s: tuple[float, ...]  # m/s, its Vs at `depths_m`
    # Hz, how far the pick was extended (a straight line) down to the model's lowest frequency
    # and up to its highest, the model taking a curve over its whole band; None in a report
    # from before they were measured.
    low_frequency_extension_hz: float | None = None
    high_frequency_extension_hz: float | None = None


class SoilReport(Report):
    """A soil column's measures, and the column they judged (`petro`)."""

    petro: PetroMeasures
