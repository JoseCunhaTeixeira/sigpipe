"""The pickers' settings: the ridge tracker's (Picking) and the line picker's (LineRules), in
units of the image (its noise floor, its receivers' spacing and aperture) and of velocity ratios,
the same on every line."""

from typing import Self

from pydantic import Field, model_validator

from sigpipe.objects.model import Model

# The shortest wavelength the tracker searches, in receiver spacings: one, a clear ridge followed
# into the aliasing zone under two (resolution.min_resolvable_wavelength), where its points are
# flagged, not cut.
PICKED_SPACINGS_M = 1.0


class Picking(Model):
    """The picker's knobs: malw-pipe's picker, adapted to Rayleigh waves."""

    # The descriptions say what each value is, for whoever sets it.
    threshold: float = Field(
        default=0.35,
        gt=0,
        le=1,
        description="A bump is a ridge if it reaches this fraction of its column's maximum "
        "(malw-pipe's value).",
    )
    corridor: float = Field(
        default=0.2,
        gt=0,
        lt=1,
        description="Half-width of the corridor around a ridge, as a fraction of its velocity: "
        "also the largest step between neighbouring frequencies the ridge is followed across.",
    )
    smoothness: float = Field(
        default=1.0,
        ge=0,
        description="Cost of a relative velocity change per Hz, squared, between neighbouring "
        "frequencies.",
    )
    min_mode_ratio: float = Field(
        default=1.5,
        gt=0,
        description="A mode is kept if its kept points' median coherence reaches this multiple of "
        "the noise floor, 1/sqrt(N).",
    )
    min_on_data_share: float = Field(
        default=0.6,
        ge=0,
        le=1,
        description="A mode whose kept points sit within 10 % of their column's brightest velocity "
        "less often than this, or no mode, is searched again with the maxima fainter than a mode "
        "skipped where a column holds a stronger one: noise or an alias under the ridge.",
    )
    min_point_ratio: float = Field(
        default=1.0,
        gt=0,
        description="A point below this multiple of the noise floor is dropped from the saved "
        "curve.",
    )
    min_relative_coherence: float = Field(
        default=0.5,
        gt=0,
        le=1,
        description="A point below this fraction of its mode's median coherence is dropped too: "
        "a sidelobe or noise, not the ridge.",
    )
    max_wavelength_in_window_lengths: float | None = Field(
        default=None,
        gt=0,
        description="Longest wavelength searched, as a multiple of the window length; null: no "
        "limit.",
    )
    min_wavelength_in_spacings: float = Field(
        default=PICKED_SPACINGS_M,
        gt=0,
        description="Shortest wavelength searched, as a multiple of the receiver spacing: 1 "
        "follows a ridge into the aliasing zone (under 2, where it may be its alias), 2 stops at "
        "the spatial Nyquist limit.",
    )
    min_contrast: float | None = Field(
        default=0.01,
        gt=0,
        description="A point is kept only where a perfect plane wave for the window varies by "
        "at least this share over the velocity grid (below, the window resolves no velocity: "
        "short windows at low frequencies); null: no floor.",
    )
    max_frequency_gap_hz: float | None = Field(
        default=2.0,
        ge=0,
        description="The pick is its longest continuous run: columns too weak to keep are "
        "bridged over at most this many Hz, a wider gap ends the run; null: every kept point.",
    )
    break_slope: float = Field(
        default=4.0,
        gt=0,
        description="A step between consecutive kept points steeper than this |d ln v / d ln f| "
        "ends the run: the pick jumped off its ridge. A ridge turning fast (a steep branch, its "
        "knee) steps less.",
    )
    reach_slope: float = Field(
        default=2.0,
        gt=0,
        description="Beyond the window's reach (wavelengths over three window lengths), a step "
        "steeper than this ends the run already: there the pick climbs the smear of a ridge the "
        "window no longer resolves.",
    )
    max_low_fall: float | None = Field(
        default=0.05,
        gt=0,
        lt=1,
        description="Where the pick's wavelengths are longer than the window, a point more than "
        "this share slower than the fastest point above it there is dropped, from the lowest up "
        "until one is not: a mode does not slow down toward its lowest frequencies (the near "
        "field, or a ridge the window no longer resolves); at shorter wavelengths a bump or a "
        "rise stays. null: no cut.",
    )
    min_frequency_hz: float | None = Field(
        default=None,
        ge=0,
        description="Lowest frequency searched, Hz (where a pick that jumped onto another mode "
        "is cut); null: the image's.",
    )
    max_frequency_hz: float | None = Field(
        default=None,
        gt=0,
        description="Highest frequency searched, Hz; null: the image's.",
    )
    mode_count: int = Field(
        default=1,
        ge=1,
        description=(
            "1 picks mode 0 only; above 1, each higher mode is searched above the one below."
        ),
    )
    min_point_count: int = Field(default=5, ge=2, description="Fewest kept points a mode needs.")
    wavelength_step_m: float = Field(
        default=1.0,
        ge=0.1,
        description="m: the kept points are resampled over wavelength at this step; a pick "
        "spanning few metres keeps more points with a finer one.",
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
            raise ValueError("guide points or a lasso, not both")
        return self


class LineRules(Model):
    """How the ridges are found and labelled: in units of the image (its noise floor, its
    receivers' spacing and aperture) and of velocity ratios, the same on every line."""

    min_strength: float = Field(
        default=0.1, gt=0, le=1, description="A peak's least height, from the floor (0) to 1."
    )
    min_share: float = Field(
        default=0.25, gt=0, le=1, description="A peak's least height over its column's highest."
    )
    min_velocity_m_per_s: float = Field(default=30.0, ge=0, description="m/s: under it, artefacts.")
    min_wavelength_in_spacings: float = Field(
        default=2.0,
        gt=0,
        description="Shortest wavelength, in receiver spacings: λmin, under it the ridge may be its "
        "alias.",
    )
    max_wavelength_in_window_lengths: float | None = Field(
        default=None,
        gt=0,
        description="Longest wavelength, in window lengths; null: no limit (the points past three "
        "are beyond the window's reach).",
    )
    split: float = Field(
        default=0.08, ge=0, description="A peak within this |Δ ln v| of a stronger one: its lobe."
    )
    link: float = Field(
        default=0.04, gt=0, description="Largest |Δ ln v| between a ridge's neighbouring points."
    )
    link_slope: float = Field(
        default=2.0, gt=0, description="... or |d ln v / d ln f| between them, if larger."
    )
    bridge: float = Field(
        default=0.5,
        gt=0,
        le=1,
        description="Neighbouring columns' peaks, the later slower, are one ridge however steep "
        "when the image stays this share of the stronger's height between them (a lobe).",
    )
    max_frequency_gap_hz: float = Field(
        default=2.0, ge=0, description="Widest gap a ridge is followed over."
    )
    knee: float = Field(
        default=1.5,
        gt=0,
        description="A segment is split where its log-log slope changes this much (two ridges "
        "met: a mode's steep branch running into another's flat one; one mode's pieces join).",
    )
    knee_span: float = Field(
        default=0.1, gt=0, description="The ln f each side of a point its slopes are measured over."
    )
    min_point_count: int = Field(default=5, ge=2, description="Fewest points of a segment.")
    constant_rise: float = Field(
        default=0.8, gt=0, description="A segment rising this steeply with f (log-log): artefact."
    )
    mode_count: int = Field(
        default=3, ge=1, description="Modes labelled: mode 0 up to mode <mode_count - 1>."
    )
    max_segment_count: int = Field(
        default=8, ge=1, description="Strongest segments labelled a window."
    )
    state_count: int = Field(default=64, ge=1, description="Labellings kept a window.")
    label_cost: float = Field(default=1.0, ge=0, description="Each segment given a mode.")
    unexplained_cost: float = Field(
        default=1.0, ge=0, description="Each unit of height left unlabelled."
    )
    missing_lower_cost: float = Field(
        default=0.1,
        ge=0,
        description="Each point of a higher mode with no slower mode under it (one faded there).",
    )
    below_cutoff_cost: float = Field(
        default=1.0,
        ge=0,
        description="Each point of a higher mode under the lowest frequency of the mode below it, "
        "or without it: a mode starts above the one below, mode 0 from the lowest frequencies.",
    )
    lateral_cost: float = Field(
        default=1.0, ge=0, description="Each shared point of one ridge labelled differently."
    )
    jump_cost: float = Field(
        default=1.0, ge=0, description="Each shared point of one mode on two different ridges."
    )
    match: float = Field(
        default=0.1, gt=0, description="Median |Δ ln v| of two neighbours' segments: one ridge."
    )
    jumped: float = Field(
        default=0.25, gt=0, description="Median |Δ ln v| of two neighbours' segments: two ridges."
    )
    join_rise: float = Field(
        default=0.15,
        ge=0,
        description="A mode's next piece starts at most this much faster (ln): a small bump.",
    )
    join_fall: float = Field(
        default=0.3, ge=0, description="... and at most this much slower (ln) than the last ended."
    )
    min_shared_point_count: int = Field(
        default=3, ge=1, description="Points two segments share to be compared."
    )
    overlap_share: float = Field(
        default=0.25,
        gt=0,
        le=1,
        description="Two segments of a window overlap (two modes) when they share this share of "
        "the shorter's points; less, they may be pieces of one.",
    )
