"""The Silex models bundled with sigpipe, and what each was trained on, read without keras (the
silex extra): a model can be chosen, a site's own model checked, and a curve checked against it,
before one is loaded."""

import importlib.resources
import re
import zipfile
from pathlib import Path

import numpy as np
from pydantic import ValidationError
from scipy.interpolate import interp1d

from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.explaining import explain_errors
from sigpipe.objects.inversion.silex import (
    RANGE_MARGIN_FRACTION,
    RangeGap,
    SilexCard,
    Vocabulary,
)

BUNDLED_MODELS_ROOT = Path(
    str(importlib.resources.files("sigpipe.algorithms.inversion.dispersion.petro") / "bundled")
)
# A Silex model's folder: its network, its card (SilexCard) and its vocabulary (Vocabulary).
NETWORK_FILE = "network.keras"
CARD_FILE = "card.json"
VOCABULARY_FILE = "vocabulary.json"
MODEL_FILES = (NETWORK_FILE, CARD_FILE, VOCABULARY_FILE)
# What a Keras archive, the network's file, holds: its architecture and its weights.
KERAS_MEMBERS = ("config.json", "model.weights.h5")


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


def check_silex_model(folder: Path) -> SilexCard:
    """The card of the Silex model in `folder`, once the model is checked as a whole, without
    keras: its network, card and vocabulary (MODEL_FILES) there and reading, the network a Keras
    archive (a zip of its architecture and weights: keras loads it when the model runs), the
    card's name a folder's name and the vocabulary holding a word for each of the card's soils.
    ValueError saying each problem in a sentence of its own, a line each."""
    if not folder.is_dir():
        raise ValueError(f"{folder} is not a folder.")
    problems: list[str] = []
    card: SilexCard | None = None
    vocabulary: Vocabulary | None = None
    for file in MODEL_FILES:
        if not (folder / file).is_file():
            problems.append(
                f"{file} is missing: a Silex model's folder holds {', '.join(MODEL_FILES)}."
            )
        elif file == NETWORK_FILE:
            if not _is_keras_archive(folder / file):
                problems.append(
                    f"{file} is not a Keras archive: a zip holding {' and '.join(KERAS_MEMBERS)}."
                )
        elif file == CARD_FILE:
            card = _read(SilexCard, folder / file, problems)
        else:
            vocabulary = _read(Vocabulary, folder / file, problems)
    if card is not None:
        if not re.fullmatch(r"[^/\\]+", card.name) or card.name in (".", ".."):
            problems.append(f"The card's name {card.name!r} is no folder's name.")
        if vocabulary is not None:
            problems += [
                f"The vocabulary has no word for the card's soil {soil.value}."
                for soil in card.generation.soils
                if soil.value not in vocabulary.words
            ]
    if problems:
        raise ValueError("\n".join(problems))
    assert card is not None
    return card


def _is_keras_archive(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as archive:
            return all(member in archive.namelist() for member in KERAS_MEMBERS)
    except zipfile.BadZipFile:
        return False


def _read[M: (SilexCard, Vocabulary)](kind: type[M], path: Path, problems: list[str]) -> M | None:
    """The `kind` in file `path`; None, a sentence added to `problems` for each thing wrong with
    it, when it does not read."""
    try:
        return kind.load(path)
    except ValidationError as error:
        problems.extend(
            f"{path.name} does not read: {line}" for line in explain_errors(error, kind)
        )
    except ValueError as error:  # a file that is not text
        problems.append(f"{path.name} does not read: {error}.")
    return None


def range_gaps(card: SilexCard, curve: DispersionCurve) -> tuple[RangeGap, ...]:
    """How `curve` falls outside the range the model of `card` was trained on, beyond the
    margin; none when the model covers it. Its velocities are checked once its band is: a curve
    extrapolated over a missing band has velocities of no meaning."""
    gaps: list[RangeGap] = []
    latest_start_hz, earliest_end_hz = card.band_needed_hz
    if float(np.nanmin(curve.frequencies_hz)) > latest_start_hz:
        gaps.append("starts_late")
    if float(np.nanmax(curve.frequencies_hz)) < earliest_end_hz:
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
