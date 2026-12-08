"""How each unit is measured, and the limits its measures are judged against: sigpipe's settings,
each with its default as measured on test lines; a report keeps the thresholds it was judged at
(sigpipe.objects.measures.report). A signal's (SignalLimits), an image's (ImageLimits), a pick's on its
image and a picked curve's (PickLimits, CurveLimits), an inverted model's (ModelLimits) and a soil
column's (SoilLimits)."""

from pydantic import Field

from sigpipe.objects.model import Model


class SignalLimits(Model):
    """How a signal is measured, and its limits, measured on test lines."""

    min_group_velocity_m_per_s: float = Field(
        default=80.0, gt=0, description="m/s, the slowest surface wave kept"
    )
    max_group_velocity_m_per_s: float = Field(
        default=1_500.0, gt=0, description="m/s, the fastest arrival kept"
    )
    window_padding_s: float = Field(
        default=0.05, ge=0, description="s, added on both sides of the window"
    )
    pulse_ratio: float = Field(
        default=0.1,
        gt=0,
        lt=1,
        description="The shot's pulse ends where its envelope falls back below this share of its "
        "peak",
    )
    pulse_trace_count: int = Field(
        default=3, ge=1, description="Traces nearest the shot whose pulses give the record's"
    )
    max_pulse_duration_s: float = Field(
        default=0.5, gt=0, description="s, the longest pulse searched: longer, not measured"
    )
    # A noise record's traces, and a shot's, against their neighbours' spectra: flagged, never left
    # out. On the demo, a passive trace sits 1 dB from its neighbours (3.4 at the 99th percentile);
    # a shot's, its own level taken out and the five nearest the shot aside, 1.7 (5.6).
    spectra_min_frequency_hz: float = Field(
        default=2.0, ge=0, description="Hz, where the traces' spectra are compared from"
    )
    spectra_max_frequency_nyquist_fraction: float = Field(
        default=0.8, gt=0, le=1, description="Share of Nyquist the spectra are compared up to"
    )
    spectra_neighbour_count: int = Field(
        default=2, ge=1, description="Traces on each side a trace's spectrum is compared with"
    )
    max_spectral_deviation_db: float = Field(
        default=6.0,
        gt=0,
        description="dB, a trace's spectrum's median distance from its neighbours', at most: "
        "beyond, a gain or a response of its own",
    )
    dead_band_db: float = Field(
        default=15.0, gt=0, description="dB under the neighbours' that makes a frequency dead"
    )
    max_dead_band_share: float = Field(
        default=0.1, gt=0, le=1, description="Share of the band a trace may have dead, at most"
    )
    spectra_near_trace_count: int = Field(
        default=5,
        ge=0,
        description="Traces nearest a shot left out of the comparison: louder and brighter by "
        "their distance alone",
    )
    dead_ratio: float = Field(
        default=0.01,
        gt=0,
        description="A trace whose RMS is below this share of the median is dead.",
    )
    clip_share: float = Field(
        default=0.005,
        gt=0,
        description="Share of samples at a trace's extreme that means clipping.",
    )
    rms_outlier_mad_count: float = Field(
        default=3.0, gt=0, description="RMS off the decay with offset by this many MADs, in log."
    )
    rms_outlier_factor: float = Field(
        default=2.0,
        gt=1,
        description="...and by at least this factor: a smooth decay has tiny MADs.",
    )
    min_snr_db: float = Field(
        default=6.0,
        description="dB, the traces' median SNR in their usable band: a record's, and a window's "
        "stacked correlations' measured as a shot's from their virtual source (one limit for "
        "every signal).",
    )
    reach_snr_db: float = Field(
        default=2.0,
        description="dB: the traces' median SNR, by distance from the shot, under which they carry "
        "no wave: the line's reach (line_reach), the traces a record's measures cover.",
    )
    min_fk_kept_share: float = Field(
        default=0.01,
        ge=0,
        le=1,
        description="Share of a passive window's segments its fk selection keeps, at least: good\n"
        "segments are rare.",
    )
    band_db: float = Field(
        default=6.0, gt=0, description="Signal above noise, for the usable band."
    )
    min_bandwidth_hz: float = Field(
        default=2.0,
        gt=0,
        description="Hz, the usable band's width at least: narrower, a frequency or two, no "
        "dispersion to see and no band to measure the SNR in.",
    )
    peak_db: float = Field(
        default=20.0,
        gt=0,
        description="...and within this much of the signal spectrum's peak: after the wave, the\n"
        "noise window is quieter than the signal window at every frequency.",
    )
    min_coherence: float = Field(
        default=0.5, ge=0, le=1, description="Median correlation of neighbouring traces."
    )
    max_trigger_error_s: float = Field(
        default=0.01,
        ge=0,
        description="s, the first breaks' shot time off where the muting's trigger put it: "
        "judged on a muted record alone (unmuted, a common delay changes no image).",
    )
    trigger_trace_count: int = Field(
        default=6,
        ge=4,
        description="The first breaks nearest the shot the trigger is fitted on: the direct "
        "wave's (farther, a refractor's head wave arrives first, its intercept time no "
        "trigger's).",
    )
    max_trigger_scatter_s: float = Field(
        default=0.05,
        ge=0,
        description="s, the first breaks' scatter about their line: beyond it they are no line, "
        "and no correction fixes the record.",
    )
    first_break_ratio: float = Field(
        default=5.0, gt=0, description="A first break is the first sample above this x noise RMS."
    )


class ImageLimits(Model):
    """How a dispersion image is measured, and its limits, measured on test lines."""

    coherent_level: float = Field(
        default=0.3,
        gt=0,
        lt=1,
        description="A column is coherent when its peak is this far from the noise floor\n"
        "1 / sqrt(N) towards 1, the most a plane wave gives: the same for every N.",
    )
    min_coherent_column_share: float = Field(
        default=0.5, ge=0, le=1, description="Share of the image's columns that must be coherent."
    )
    edge_share: float = Field(
        default=0.02,
        gt=0,
        lt=0.5,
        description="Share of the velocity range that counts as an edge.",
    )
    max_edge_column_share: float = Field(
        default=0.2, ge=0, le=1, description="Share of coherent columns peaking on an edge."
    )
    competing_ratio: float = Field(
        default=0.7, gt=0, lt=1, description="A second ridge at least this share of the first."
    )
    competing_separation: float = Field(
        default=0.15, gt=0, description="Its velocity at least this share away from the first's."
    )
    max_competing_column_share: float = Field(
        default=0.7,
        ge=0,
        le=1,
        description="Share of coherent columns with a second ridge: good 24-receiver windows of "
        "the\ndemo hold one in 52 to 60 % of theirs, 5-receiver ones in 87 to 95 %.",
    )
    min_band_share: float = Field(
        default=0.5, gt=0, le=1, description="Coherent band over the usable band, at least."
    )
    min_velocity_floor_m_per_s: float = Field(
        default=30.0,
        gt=0,
        description="m/s: energy peaking at a grid's lowest velocity below this is an artifact, "
        "not a slower wave.",
    )


class PickLimits(Model):
    """Limits past which a measure of the pick on its image fails.

    Tuned on the demo windows only, so recalibrate them on a reference set of windows judged by
    hand before trusting them. Sharpness and prominence are measured against a perfect plane
    wave for the same window, frequency and velocity: the demo's windows score 1.00 on both at
    every length from 5 to 24 receivers, where fixed limits would measure the array, not the
    data (a 5-receiver window cannot be as prominent as a 24-receiver one).
    """

    min_sharpness: float = Field(
        default=0.8,
        gt=0,
        description="Flag when the median peak width is below this multiple of a perfect plane "
        "wave's width for the same window (a plane wave scores 1).",
    )
    min_prominence: float = Field(
        default=0.5,
        gt=0,
        description="Flag when the median peak prominence (height above the noise floor over "
        "its column's median height) is below this multiple of a perfect plane wave's for the "
        "same window (a plane wave scores 1).",
    )
    min_on_data_share: float = Field(
        default=0.6,
        ge=0,
        le=1,
        description="Flag when a smaller share of the points sit on their column's brightest "
        "value (within 10 %).",
    )
    max_constant_wavelength_fraction: float = Field(
        default=0.4,
        ge=0,
        le=1,
        description="Flag when a larger share of the points have a velocity growing like "
        "frequency: the edge of what the window resolves, not a dispersion curve.",
    )


class CurveLimits(Model):
    """How a picked curve is measured, and its limits, measured on test lines."""

    metrics: PickLimits = Field(
        default_factory=PickLimits,
        description="Sharpness, prominence, on_data and constant wavelength.",
    )
    max_jump: float = Field(
        default=0.3,
        gt=0,
        description="Relative velocity step between points of the resampled curve consecutive "
        "in frequency, steeper than a ridge turns, or rise over a stretch where it slides onto a "
        "faster mode and does not come back, at most: beyond it the pick jumped onto another "
        "mode.",
    )
    air_wave_band_m_per_s: tuple[float, float] = Field(
        default=(330.0, 345.0), description="m/s, where the air wave sits"
    )
    max_air_wave_share: float = Field(
        default=0.5, gt=0, le=1, description="Share of the points in the air wave's band, at most."
    )
    min_point_count: int = Field(
        default=4,
        ge=2,
        description="Points of the resampled curve, at least: fewer, the pick is resampled finer "
        "or keeps more of the ridge.",
    )
    min_wavelength_ratio: float = Field(
        default=1.34,
        gt=1,
        description="The curve's longest wavelength over its shortest, at least: the inversion "
        "needs over 4/3 for its 3 layers, each at least a third of the shortest wavelength, "
        "down to half the longest. More points on a narrow span do not help.",
    )


class ModelLimits(Model):
    """How an inverted model is measured, and its limits, measured on test lines."""

    # The limits older runs saved are read too.
    max_misfit: float = Field(
        default=2.0,
        gt=0,
        description="RMS of the residuals over the curve's uncertainties, in any band, at most: "
        "about 1 is a fit within the errors.",
    )
    band_count: int = Field(
        default=3, ge=1, description="Bands of wavelength the fit is judged in."
    )
    max_rhat: float = Field(
        default=1.1,
        gt=1,
        description="Split R-hat of the models' Vs at any depth watched, at most: the chains "
        "agree.",
    )
    min_chain_sample_count: int = Field(
        default=100, ge=2, description="Models each chain keeps after the burn-in, at least."
    )
    acceptance_fraction_band: tuple[float, float] = Field(
        default=(0.2, 0.3),
        description="When the data choose the layers, the chains' median acceptance outside "
        "it is a warning, never a failure (their steps adapt in the burn-in, towards 0.3 a "
        "move); the layers given (DREAM, near 0.05 by design) report it only.",
    )
    min_ess: float = Field(
        default=200.0,
        gt=0,
        description="Effective samples of the models' Vs at any depth watched, over the chains, "
        "at least: a median and 5 to 95 % band to a few percent (a Vs that jumps between two "
        "values where an interface may be above or below holds fewer than a layer's value).",
    )
    bound_edge: float = Field(
        default=0.02,
        gt=0,
        lt=0.5,
        description="The edge of a prior's range watched at each bound, as a share of the range.",
    )
    max_bound_share: float = Field(
        default=0.1,
        gt=0,
        description="Share of a parameter's samples within the edge of a bound, at most: 5 times "
        "what a flat posterior puts there.",
    )
    useful_uncertainty: float = Field(
        default=0.25,
        gt=0,
        description="The depth informed ends where the kept models' relative uncertainty of Vs, "
        "U(z) = (P90 - P10) / (2 P50), gets above this, from the surface down (sigpipe's "
        "useful_depth_m).",
    )
    min_useful_share: float = Field(
        default=0.8,
        gt=0,
        le=1,
        description="The depth informed, at least this share of the depth the half-space's top "
        "may reach: shallower, the model is shrunk to what the data inform.",
    )
    min_contrast: float = Field(
        default=0.05,
        ge=0,
        description="Adjacent layers of the layered median whose Vs differ less, relative to "
        "their mean, are one: a model that fits loses a layer.",
    )


class SoilLimits(Model):
    """How a soil column is measured, and its limits."""

    max_misfit: float = Field(
        default=2.0,
        gt=0,
        description="RMS of the residuals over the curve's uncertainties, in any band, at most: "
        "about 1 is a fit within the errors.",
    )
    band_count: int = Field(
        default=3, ge=1, description="Bands of wavelength the fit is judged in."
    )
