"""The pickers' settings: a box's bounds (Box) and the ridge tracker's (Picking), in units of the
image (its noise floor, its receivers' spacing and aperture) and of velocity ratios, the same on
every profile."""

from typing import Self

from pydantic import Field, model_validator

from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.model import Finite, Model, NonNegative, Positive

# The shortest wavelength the tracker searches, in receiver spacings: one, a clear ridge followed
# into the aliasing zone under two (resolution.min_resolvable_wavelength), where its points are
# flagged, not cut.
PICKED_WAVELENGTH_IN_SPACINGS = 1.0
# The window's reach, the longest wavelength it reads, in window lengths: three. Its points there
# carry the wide uncertainties a window gives its longest wavelengths (lorentzian_uncertainty);
# past it the window spans under a third of a wavelength and reads a ridge's velocity too poorly:
# the tracker ends a steep climb there (Picking.reach_slope) and the checks flag the points there
# (resolution.longest_reached_wavelength).
REACHED_WAVELENGTH_IN_WINDOW_LENGTHS = 3.0
# m/s: under it a ridge is an artefact (a correlation's zero lag, a mute's edge), not a slower
# wave: the pickers search above it and an image's measures count nothing under it.
ARTEFACT_SPEED_M_PER_S = 30.0
# A ridge rising with frequency at this log-log slope or more, nearly a constant wavelength (1), is
# an artefact (an alias at one receiver spacing, a correlation's zero lag, the edge of what the
# window resolves), never a mode: the pickers drop it, a pick's measures count its points.
CONSTANT_WAVELENGTH_SLOPE_RATIO = 0.8
# How steeply a ridge turns over most of its band, |d ln v / d ln f|: the tracker reads a rise
# this steep onto a faster ridge it comes back from (a steep branch, its knee, turns more steeply
# over a short span, down to BREAK_SLOPE).
JUMP_SLOPE = 2.0
# The steepest a ridge falls with frequency, |d ln v / d ln f|, at a steep branch or its knee: the
# tracker's runs link no steeper step (Picking.break_slope's default), and a curve's measures read
# a steeper fall between two picks as a jump onto another ridge.
BREAK_SLOPE = 4.0
# A point is on the data when its velocity is within this fraction of its column's brightest one:
# the data, not the tracker's smoothing, drew it.
ON_DATA_VELOCITY_FRACTION = 0.1
# A picked curve is resampled over wavelength, each kept point this fraction longer than the one
# before: the wavelengths (1 + fraction)^k m, k whole, every window's points on the same ones,
# spread evenly along the curve's logarithm (Picking.wavelength_step_fraction's default); and the
# finest such fraction, which a narrow curve keeps its fewest points at.
WAVELENGTH_STEP_FRACTION = 0.1
FINEST_STEP_FRACTION = 0.01
# The coarsest: each point at most twice the one before.
COARSEST_STEP_FRACTION = 1.0
# The fewest kept points a mode needs (Picking.min_point_count's default): a narrow curve is
# resampled finer to keep them, a box's and a lasso's too.
MIN_POINT_COUNT = 5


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
        description="A mode is kept if its kept points' median coherence, over the octaves they "
        "span, reaches this multiple of the noise floor, 1/sqrt(N).",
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
        default=BREAK_SLOPE,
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
    min_point_count: int = Field(
        default=MIN_POINT_COUNT, ge=2, description="Fewest kept points a mode needs."
    )
    wavelength_step_fraction: Finite = Field(
        default=WAVELENGTH_STEP_FRACTION,
        ge=FINEST_STEP_FRACTION,
        le=COARSEST_STEP_FRACTION,
        description="The kept points are resampled over wavelength, each this fraction longer "
        "than the one before (0.1: 10 %); a curve over a narrow band keeps more points with a "
        "finer one, and is resampled finer where it would keep fewer than min_point_count.",
    )
    guide_points: tuple[tuple[float, float], ...] | None = Field(
        default=None,
        description="Points (frequency in Hz, velocity in m/s) the mode 0 corridor is centred on, "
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
