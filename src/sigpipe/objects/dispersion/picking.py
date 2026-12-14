"""The pickers' settings: a box's bounds (Box), the ridge tracker's (Picking) and the line picker's
(LineRules), in units of the image (its noise floor, its receivers' spacing and aperture) and of
velocity ratios, the same on every line; and what the line picker gives: a window's ridges
(WindowSegments) and their labels (WindowLabels), and what these say (LabelsSaid)."""

from collections.abc import Mapping
from typing import Self

import numpy as np
from pydantic import Field, model_validator

from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.model import Array, Finite, Model, NonNegative, Positive

# The shortest wavelength the tracker searches, in receiver spacings: one, a clear ridge followed
# into the aliasing zone under two (resolution.min_resolvable_wavelength), where its points are
# flagged, not cut.
PICKED_WAVELENGTH_IN_SPACINGS = 1.0
# The window's reach, the longest wavelength it reads, in window lengths: three. Its points there
# carry the wide uncertainties a window gives its longest wavelengths (lorentzian_uncertainty);
# past it the window spans under a third of a wavelength and reads a ridge's velocity too poorly:
# the line picker keeps no point there unless told to (LineRules), the tracker ends a steep climb
# there (Picking.reach_slope) and the checks flag the points there
# (resolution.longest_reached_wavelength).
REACHED_WAVELENGTH_IN_WINDOW_LENGTHS = 3.0
# m/s: under it a ridge is an artefact (a correlation's zero lag, a mute's edge), not a slower
# wave: the pickers search above it and an image's measures count nothing under it.
ARTEFACT_SPEED_M_PER_S = 30.0
# A ridge rising with frequency at this log-log slope or more, nearly a constant wavelength (1), is
# an artefact (an alias at one receiver spacing, a correlation's zero lag, the edge of what the
# window resolves), never a mode: the pickers drop it, a pick's measures count its points.
CONSTANT_WAVELENGTH_SLOPE_RATIO = 0.8
# A step steeper than this |d ln v / d ln f| is a jump onto another ridge: a ridge turns less
# steeply. The pickers link no steeper step, a curve's measures count it a mode jump.
JUMP_SLOPE = 2.0
# A point is on the data when its velocity is within this fraction of its column's brightest one:
# the data, not the tracker's smoothing, drew it.
ON_DATA_VELOCITY_FRACTION = 0.1


class Box(Model):
    """The bounds one mode is picked within, as a box tool draws them (pick_box): in frequency,
    velocity and wavelength, None for none, and a band around a modeled curve, its margin both
    ways, where the brightest ridge is another mode's (or noise) but the curve's rough shape is
    known."""

    mode: int = Field(ge=0)
    min_frequency_hz: NonNegative | None = Field(default=None, description="Hz")
    max_frequency_hz: Positive | None = Field(default=None, description="Hz")
    min_velocity_m_per_s: NonNegative | None = Field(default=None, description="m/s")
    max_velocity_m_per_s: Positive | None = Field(default=None, description="m/s")
    min_wavelength_m: NonNegative | None = Field(default=None, description="m")
    max_wavelength_m: Positive | None = Field(default=None, description="m")
    modeled_curve: DispersionCurve | None = Field(
        default=None,
        description="The curve the band follows: outside its own frequencies nothing is picked.",
    )
    modeled_velocity_margin_m_per_s: Positive | None = Field(
        default=None, description="m/s: the band's half-width around the modeled curve."
    )

    @model_validator(mode="after")
    def _a_band_and_its_margin(self) -> Self:
        if (self.modeled_curve is None) != (self.modeled_velocity_margin_m_per_s is None):
            raise ValueError("Give both a modeled curve and its velocity margin, or neither.")
        return self


class Picking(Model):
    """The ridge tracker's knobs (sigpipe.algorithms.dispersion.picking.tracking)."""

    # The descriptions say what each value is, for whoever sets it.
    threshold: Positive = Field(
        default=0.35,
        le=1,
        description="A bump is a ridge if it reaches this fraction of its column's maximum.",
    )
    corridor: Positive = Field(
        default=0.2,
        lt=1,
        description="Half-width of the corridor around a ridge, as a fraction of its velocity: "
        "also the largest step between neighbouring frequencies the ridge is followed across.",
    )
    smoothness: NonNegative = Field(
        default=1.0,
        description="Cost of a relative velocity change per Hz, squared, between neighbouring "
        "frequencies.",
    )
    min_mode_ratio: Positive = Field(
        default=1.5,
        description="A mode is kept if its kept points' median coherence reaches this multiple of "
        "the noise floor, 1/sqrt(N).",
    )
    min_on_data_fraction: NonNegative = Field(
        default=0.6,
        le=1,
        description=f"A mode whose kept points sit within {ON_DATA_VELOCITY_FRACTION:.0%} of their "
        "column's brightest velocity less often than this, or no mode, is searched again with "
        "the maxima fainter than a mode skipped where a column holds a stronger one: noise or an "
        "alias under the ridge.",
    )
    min_point_ratio: Positive = Field(
        default=1.0,
        description="A point below this multiple of the noise floor is dropped from the saved "
        "curve.",
    )
    min_relative_coherence: Positive = Field(
        default=0.5,
        le=1,
        description="A point below this fraction of its mode's median coherence is dropped too: "
        "a sidelobe or noise, not the ridge.",
    )
    max_wavelength_in_window_lengths: Positive | None = Field(
        default=None,
        description="Longest wavelength searched, as a multiple of the window length; null: no "
        "limit.",
    )
    min_wavelength_in_spacings: Positive = Field(
        default=PICKED_WAVELENGTH_IN_SPACINGS,
        description="Shortest wavelength searched, as a multiple of the receiver spacing: 1 "
        "follows a ridge into the aliasing zone (under 2, where it may be its alias), 2 stops at "
        "the spatial Nyquist limit.",
    )
    min_contrast: Positive | None = Field(
        default=0.01,
        description="A point is kept only where a perfect plane wave for the window varies by "
        "at least this fraction over the velocity grid (below, the window resolves no velocity: "
        "short windows at low frequencies); null: no floor.",
    )
    max_frequency_gap_hz: NonNegative | None = Field(
        default=2.0,
        description="The pick is its longest continuous run: columns too weak to keep are "
        "bridged over at most this many Hz, a wider gap ends the run; null: every kept point.",
    )
    break_slope: Positive = Field(
        default=4.0,
        description="A step between consecutive kept points steeper than this |d ln v / d ln f| "
        "ends the run: the pick jumped off its ridge. A ridge turning fast (a steep branch, its "
        "knee) steps less.",
    )
    reach_slope: Positive = Field(
        default=2.0,
        description="Beyond the window's reach (wavelengths over "
        f"{REACHED_WAVELENGTH_IN_WINDOW_LENGTHS:g} window lengths), a step steeper than this ends "
        "the run already: there the pick climbs the smear of a ridge the "
        "window no longer resolves.",
    )
    max_low_fall: Positive | None = Field(
        default=0.05,
        lt=1,
        description="Where the pick's wavelengths are longer than the window, a point more than "
        "this fraction slower than the fastest point above it there is dropped, from the lowest up "
        "until one is not: a mode does not slow down toward its lowest frequencies (the near "
        "field, or a ridge the window no longer resolves); at shorter wavelengths a bump or a "
        "rise stays. null: no cut.",
    )
    min_frequency_hz: NonNegative | None = Field(
        default=None,
        description="Lowest frequency searched, Hz (where a pick that jumped onto another mode "
        "is cut); null: the image's.",
    )
    max_frequency_hz: Positive | None = Field(
        default=None, description="Highest frequency searched, Hz; null: the image's."
    )
    mode_count: int = Field(
        default=1,
        ge=1,
        description=(
            "1 picks mode 0 only; above 1, each higher mode is searched above the one below."
        ),
    )
    min_point_count: int = Field(default=5, ge=2, description="Fewest kept points a mode needs.")
    wavelength_step_m: Finite = Field(
        default=1.0,
        ge=0.1,
        description="m: the kept points are resampled over wavelength at this step; a pick "
        "spanning few metres keeps more points with a finer one.",
    )
    guide_points: tuple[tuple[float, float], ...] | None = Field(
        default=None,
        description="Points (frequency in Hz, velocity in m/s) the mode 0 corridor is centerd on, "
        "instead of the lowest ridge, within their band: e.g. the neighbouring windows' median "
        "curve.",
    )
    lasso_vertices: tuple[tuple[float, float], ...] | None = Field(
        default=None,
        min_length=3,
        description="Vertices (frequency in Hz, velocity in m/s) of a polygon mode 0 is picked "
        "inside, as pick_lasso picks: the brightest peak of each column inside it, none where "
        "its edge cuts a ridge still rising, cleaned; no search. The search's bounds still hold "
        "(the band, the wavelengths). Null: the tracker.",
    )

    @model_validator(mode="after")
    def _one_way(self) -> Self:
        if self.guide_points is not None and self.lasso_vertices is not None:
            raise ValueError("Give guide points or a lasso, not both.")
        return self


class LineRules(Model):
    """How the ridges are found and labelled: in units of the image (its noise floor, its
    receivers' spacing and aperture) and of velocity ratios, the same on every line."""

    min_strength: Positive = Field(
        default=0.1, le=1, description="A peak's least height, from the floor (0) to 1."
    )
    min_fraction: Positive = Field(
        default=0.25, le=1, description="A peak's least height over its column's highest."
    )
    min_velocity_m_per_s: NonNegative = Field(
        default=ARTEFACT_SPEED_M_PER_S, description="m/s: under it, artefacts."
    )
    min_wavelength_in_spacings: Positive = Field(
        default=2.0,
        description="Shortest wavelength, in receiver spacings: λmin, under it the ridge may be its "
        "alias.",
    )
    max_wavelength_in_window_lengths: Positive | None = Field(
        default=REACHED_WAVELENGTH_IN_WINDOW_LENGTHS,
        description="Longest wavelength kept, in window lengths; null: no limit (the points past "
        f"{REACHED_WAVELENGTH_IN_WINDOW_LENGTHS:g} are beyond the window's reach, flagged).",
    )
    split: NonNegative = Field(
        default=0.08, description="A peak within this |Δ ln v| of a stronger one: its lobe."
    )
    link: Positive = Field(
        default=0.04, description="Largest |Δ ln v| between a ridge's neighbouring points."
    )
    link_slope: Positive = Field(
        default=JUMP_SLOPE, description="... or |d ln v / d ln f| between them, if larger."
    )
    bridge: Positive = Field(
        default=0.5,
        le=1,
        description="Neighbouring columns' peaks, the later slower, are one ridge however steep "
        "when the image stays this fraction of the stronger's height between them (a lobe).",
    )
    max_frequency_gap_hz: NonNegative = Field(
        default=2.0, description="Widest gap a ridge is followed over."
    )
    knee: Positive = Field(
        default=1.5,
        description="A segment is split where its log-log slope changes this much (two ridges "
        "met: a mode's steep branch running into another's flat one; one mode's pieces join).",
    )
    knee_span: Positive = Field(
        default=0.1, description="The ln f each side of a point its slopes are measured over."
    )
    min_point_count: int = Field(default=5, ge=2, description="Fewest points of a segment.")
    constant_rise: Positive = Field(
        default=CONSTANT_WAVELENGTH_SLOPE_RATIO,
        description="A segment rising this steeply with f (log-log): artefact.",
    )
    mode_count: int = Field(
        default=3, ge=1, description="Modes labelled: mode 0 up to mode <mode_count - 1>."
    )
    max_segment_count: int = Field(
        default=8, ge=1, description="Strongest segments labelled a window."
    )
    state_count: int = Field(default=64, ge=1, description="Labellings kept a window.")
    label_cost: NonNegative = Field(default=1.0, description="Each segment given a mode.")
    unexplained_cost: NonNegative = Field(
        default=1.0, description="Each unit of height left unlabelled."
    )
    missing_lower_cost: NonNegative = Field(
        default=0.1,
        description="Each point of a higher mode with no slower mode under it (one faded there).",
    )
    below_cutoff_cost: NonNegative = Field(
        default=1.0,
        description="Each point of a higher mode under the lowest frequency of the mode below it, "
        "or without it: a mode starts above the one below, mode 0 from the lowest frequencies.",
    )
    lateral_cost: NonNegative = Field(
        default=1.0, description="Each shared point of one ridge labelled differently."
    )
    jump_cost: NonNegative = Field(
        default=1.0, description="Each shared point of one mode on two different ridges."
    )
    match: Positive = Field(
        default=0.1, description="Median |Δ ln v| of two neighbours' segments: one ridge."
    )
    jumped: Positive = Field(
        default=0.25, description="Median |Δ ln v| of two neighbours' segments: two ridges."
    )
    join_rise: NonNegative = Field(
        default=0.15,
        description="A mode's next piece starts at most this much faster (ln): a small bump.",
    )
    join_fall: NonNegative = Field(
        default=0.3,
        description="... and at most this much slower (ln) than the last ended; across a gap, as "
        "much as link_slope allows over it, if more.",
    )
    min_shared_point_count: int = Field(
        default=3, ge=1, description="Points two segments share to be compared."
    )
    overlap_fraction: Positive = Field(
        default=0.25,
        le=1,
        description="Two segments of a window overlap (two modes) when they share this fraction of "
        "the shorter's points; less, they may be pieces of one.",
    )


# Curves the labelling is given, its anchors: each one's frequencies (Hz) and velocities (m/s),
# by mode number.
type AnchorCurves = Mapping[int, tuple[Array, Array]]


class Segment(Model):
    """A ridge of one image: a peak followed across frequency, its height at each point."""

    frequencies_hz: Array  # Hz, increasing
    velocities_m_per_s: Array  # m/s
    strengths: Array  # each point's, from the floor (0) to a plane wave's (1)

    @property
    def energy(self) -> float:
        return float(self.strengths.sum())

    @property
    def velocity_m_per_s(self) -> float:
        return float(np.median(self.velocities_m_per_s))


class WindowSegments(Model):
    """A window's segments, along the line at `xmid_m`, its anchors, and the verdicts a review
    gave on its pieces."""

    xmid_m: float
    segments: tuple[Segment, ...]
    anchors: AnchorCurves = Field(default_factory=dict)
    verdicts: tuple[Verdict, ...] = ()


class Verdict(Model):
    """What a review said of one piece of a window (a segment: its band, Hz, and its median
    velocity, m/s): the labels it may take, -1 none (not a ridge, or no mode)."""

    min_frequency_hz: float
    max_frequency_hz: float
    velocity_m_per_s: float
    labels: frozenset[int]


class WindowLabels(Model):
    """A window's labels: each automatic segment's mode number or None, and its margin (None:
    no labelling kept gives it another label); the segments on its anchors' ridges left out."""

    xmid_m: float
    segments: tuple[Segment, ...]
    labels: tuple[int | None, ...]
    margins: tuple[float | None, ...]
    anchors: AnchorCurves = Field(default_factory=dict)


class ModeSaid(Model):
    """What a window's labels say of one mode: the band its pieces span (Hz), and their least
    margin (how much worse the best labelling giving one of them another mode is; None: no
    labelling kept gives one another)."""

    min_frequency_hz: float
    max_frequency_hz: float
    margin: float | None = None


class LabelsSaid(Model):
    """What a window's labels say, as a record of its pick keeps them (labels_said): each mode's,
    by mode name, and its anchors' modes, by name."""

    modes: dict[str, ModeSaid]
    anchors: tuple[str, ...]
