"""The Silex models bundled with sigpipe, and what each was trained on, read without keras (the
silex extra): a model can be chosen, and a curve checked against it, before one is loaded."""

import importlib.resources
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d

from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.inversion.silex import RANGE_MARGIN_FRACTION, RangeGap, SilexCard

BUNDLED_MODELS_ROOT = Path(
    str(importlib.resources.files("sigpipe.algorithms.inversion.dispersion.petro") / "bundled")
)
# A Silex model's folder: its network, its card (SilexCard) and its vocabulary (Vocabulary).
NETWORK_FILE = "network.keras"
CARD_FILE = "card.json"
VOCABULARY_FILE = "vocabulary.json"
MODEL_FILES = (NETWORK_FILE, CARD_FILE, VOCABULARY_FILE)


def list_bundled_silex_models() -> list[str]:
    """Names of the Silex models bundled with sigpipe (pyproject.toml's package-data), one per
    folder of `algorithms/inversion/dispersion/petro/bundled/` holding a model's files. Each is
    named `<site>_<min_frequency>-<max_frequency>hz_<min_velocity>-<max_velocity>mps`, after what
    it was trained on, its card's name."""
    if not BUNDLED_MODELS_ROOT.is_dir():
        return []
    return sorted(
        path.name
        for path in BUNDLED_MODELS_ROOT.iterdir()
        if path.is_dir() and all((path / file).is_file() for file in MODEL_FILES)
    )


def bundled_silex_model_dir(name: str) -> Path:
    """The folder of bundled Silex model `name` (see `list_bundled_silex_models`)."""
    model_dir = BUNDLED_MODELS_ROOT / name
    if not all((model_dir / file).is_file() for file in MODEL_FILES):
        raise ValueError(
            f"Unknown bundled Silex model {name!r}. Available: {list_bundled_silex_models()}"
        )
    return model_dir


def range_gaps(card: SilexCard, curve: DispersionCurve) -> tuple[RangeGap, ...]:
    """How `curve` falls outside the range the model of `card` was trained on, beyond the
    margin; none when the model covers it. Its velocities are checked once its band is: a curve
    extrapolated over a missing band has velocities of no meaning."""
    gaps: list[RangeGap] = []
    start_by, end_from = card.band_needed
    if float(np.nanmin(curve.frequencies_hz)) > start_by:
        gaps.append("starts_late")
    if float(np.nanmax(curve.frequencies_hz)) < end_from:
        gaps.append("ends_early")
    if gaps:
        return tuple(gaps)
    slowest_m_per_s, fastest_m_per_s = card.velocities_allowed_m_per_s
    velocities_m_per_s = _on_axis(card, curve)
    if float(np.nanmin(velocities_m_per_s)) < slowest_m_per_s:
        gaps.append("too_slow")
    if float(np.nanmax(velocities_m_per_s)) > fastest_m_per_s:
        gaps.append("too_fast")
    return tuple(gaps)


def resampled_velocities(card: SilexCard, curve: DispersionCurve) -> np.ndarray:
    """`curve`'s velocities at the model's frequencies, extrapolated past its ends; raises
    ValueError when the curve falls outside the model's trained range beyond
    RANGE_MARGIN_FRACTION, in frequency or in velocity (range_gaps)."""
    gaps = range_gaps(card, curve)
    if "starts_late" in gaps or "ends_early" in gaps:
        raise ValueError(
            f"dispersion_curve frequency range [{float(np.nanmin(curve.frequencies_hz)):g}, "
            f"{float(np.nanmax(curve.frequencies_hz)):g}] Hz does not cover Silex model "
            f"{card.name}'s "
            f"trained range [{card.min_frequency_hz:g}, {card.max_frequency_hz:g}] Hz within a "
            f"{RANGE_MARGIN_FRACTION:.0%} margin"
        )
    velocities_m_per_s = _on_axis(card, curve)
    if gaps:
        raise ValueError(
            f"dispersion_curve velocity range [{float(np.nanmin(velocities_m_per_s)):.0f}, "
            f"{float(np.nanmax(velocities_m_per_s)):.0f}] m/s (resampled at the model's "
            "frequencies) "
            f"falls outside Silex model {card.name}'s trained range "
            f"[{card.min_velocity_m_per_s:.0f}, {card.max_velocity_m_per_s:.0f}] m/s within a "
            f"{RANGE_MARGIN_FRACTION:.0%} margin"
        )
    return velocities_m_per_s


def _on_axis(card: SilexCard, curve: DispersionCurve) -> np.ndarray:
    """`curve`'s velocities at the model's frequencies, extrapolated past its ends."""
    resample = interp1d(curve.frequencies_hz, curve.velocities_m_per_s, fill_value="extrapolate")  # pyright: ignore[reportArgumentType]
    return resample(card.frequencies_hz)
