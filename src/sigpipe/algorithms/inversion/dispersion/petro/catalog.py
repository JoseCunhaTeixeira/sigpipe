"""The Silex models sigpipe bundles (copied from silex's, their one home, into a folder of the
machine's), and what each was trained on, read without keras (the silex extra): a model can be
chosen, a site's own model checked, and a curve checked against it, before one is loaded; and
whether the silex extra is installed, looked for without importing it."""

import os
import re
import shutil
import zipfile
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from pydantic import ValidationError
from scipy.interpolate import interp1d

from sigpipe.algorithms.inversion.dispersion.petro.keras_backend import DEFAULT_KERAS_BACKEND
from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.explaining import explain_errors
from sigpipe.objects.inversion.silex import (
    RangeGap,
    SilexCard,
    Vocabulary,
)

# Where the Silex models sigpipe bundles are kept, a folder each, outside the package, so that a
# copy of sigpipe installed again (a venv synced) keeps finding them (bundled_models_root): the
# folder BUNDLED_MODELS_VARIABLE names (an image's), else BUNDLED_MODELS_FOLDER, the user's.
BUNDLED_MODELS_VARIABLE = "SIGPIPE_SILEX_MODELS"
BUNDLED_MODELS_FOLDER = Path.home() / ".local" / "share" / "sigpipe" / "silex"
# A Silex model's folder: its network, its card (SilexCard) and its vocabulary (Vocabulary).
NETWORK_FILE = "network.keras"
CARD_FILE = "card.json"
VOCABULARY_FILE = "vocabulary.json"
MODEL_FILES = (NETWORK_FILE, CARD_FILE, VOCABULARY_FILE)
# The modules a Silex network imports, of sigpipe's silex extra (keras-nlp's by its import name).
SILEX_MODULES = ("keras", "keras_nlp")
# What a Keras archive, the network's file, holds: its architecture and its weights.
KERAS_MEMBERS = ("config.json", "model.weights.h5")
# The Silex models sigpipe bundles, each by its name and the folder of silex's models/ it is
# copied from: their one home is silex's, sigpipe's git holding no copy.
BUNDLED_FROM_SILEX = {"grand_est_15-50hz_193-415mps": "[202407170928]"}
# How a machine gets them, once: copied from a silex checkout into bundled_models_root.
BUNDLE_COMMAND = "python -m sigpipe.silex bundle <silex's folder>"


def bundled_models_root() -> Path:
    """The folder holding the Silex models sigpipe bundles, a folder each: the one
    BUNDLED_MODELS_VARIABLE names, else BUNDLED_MODELS_FOLDER."""
    named = os.environ.get(BUNDLED_MODELS_VARIABLE)
    return Path(named) if named else BUNDLED_MODELS_FOLDER


def list_bundled_silex_models() -> list[str]:
    """Names of the Silex models sigpipe bundles that are on this machine, one per folder of
    bundled_models_root holding a model's files (copied from silex's: bundle_silex_models). Each
    is named `<site>_<min_frequency>-<max_frequency>hz_<min_velocity>-<max_velocity>mps`, after
    what it was trained on, its card's name."""
    root = bundled_models_root()
    if not root.is_dir():
        return []
    return sorted(
        path.name
        for path in root.iterdir()
        if path.is_dir() and all((path / file).is_file() for file in MODEL_FILES)
    )


def bundled_silex_model_folder(name: str) -> Path:
    """The folder of bundled Silex model `name` (see `list_bundled_silex_models`). ValueError
    naming those there are, or, for one sigpipe bundles that is not copied in, how to get it."""
    root = bundled_models_root()
    model_folder = root / name
    if not all((model_folder / file).is_file() for file in MODEL_FILES):
        if name in BUNDLED_FROM_SILEX:
            raise ValueError(
                f"The bundled Silex model {name!r} is not in {root}. Run `{BUNDLE_COMMAND}` once "
                f"on this machine. It copies the model there from silex's "
                f"models/{BUNDLED_FROM_SILEX[name]}."
            )
        raise ValueError(
            f"Unknown bundled Silex model {name!r}. Available: {list_bundled_silex_models()}"
        )
    return model_folder


def bundle_silex_models(silex_folder: Path, bundled_folder: Path) -> tuple[str, ...]:
    """The Silex models sigpipe bundles (BUNDLED_FROM_SILEX) copied from the silex checkout in
    `silex_folder` (its models/) into `bundled_folder` (bundled_models_root's, the machine's), each
    checked first (check_silex_model): under its bundled name, its card named so, its network and
    vocabulary as they are, each model whole or not at all. Their names. ValueError, before
    anything is copied, when silex's folder lacks one or holds it wrong."""
    sources = {
        name: silex_folder / "models" / folder for name, folder in BUNDLED_FROM_SILEX.items()
    }
    cards: dict[str, SilexCard] = {}
    for name, source in sources.items():
        if not source.is_dir():
            raise ValueError(
                f"{source} is not a folder. The silex checkout's models/ folder must hold the "
                f"model sigpipe bundles as {name}."
            )
        cards[name] = check_silex_model(source)
    for name, source in sources.items():
        partial = bundled_folder / f".{name}.partial"
        shutil.rmtree(partial, ignore_errors=True)
        partial.mkdir(parents=True)
        for file in (NETWORK_FILE, VOCABULARY_FILE):
            shutil.copyfile(source / file, partial / file)
        cards[name].replace(name=name).save(partial / CARD_FILE)
        shutil.rmtree(bundled_folder / name, ignore_errors=True)
        partial.rename(bundled_folder / name)
    return tuple(sources)


def check_silex_installed() -> None:
    """ModuleNotFoundError, saying how to install it, where a module a Silex network imports
    (SILEX_MODULES, of sigpipe's silex extra, and keras's backend) is not installed: looked for,
    not imported."""
    backend = os.environ.get("KERAS_BACKEND", DEFAULT_KERAS_BACKEND)
    missing = next((name for name in (*SILEX_MODULES, backend) if find_spec(name) is None), None)
    if missing is not None:
        raise silex_missing(missing)


def silex_missing(name: str | None) -> ModuleNotFoundError:
    """The error for module `name`, of sigpipe's silex extra, not installed: how to install it."""
    return ModuleNotFoundError(
        f"Silex needs {name}, which is not installed. Install sigpipe's silex extra with pip "
        "install 'sigpipe[silex]' or uv sync --extra silex.",
        name=name,
    )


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
    start_hz, end_hz = curve.frequency_band_hz
    if start_hz > latest_start_hz:
        gaps.append("starts_late")
    if end_hz < earliest_end_hz:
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


# How a curve falls outside a model's range, in words, by the range's ends (range_gaps_text).
RANGE_GAP_WORDS: dict[RangeGap, str] = {
    "starts_late": "starting above {start_hz:g} Hz",
    "ends_early": "ending below {end_hz:g} Hz",
    "too_slow": "slower than {slowest_m_per_s:.0f} m/s",
    "too_fast": "faster than {fastest_m_per_s:.0f} m/s",
}


def range_gaps_text(card: SilexCard, gaps: tuple[RangeGap, ...]) -> str:
    """How a curve falls outside the range the model of `card` was trained on (its `gaps`,
    range_gaps), in words with the range's ends, margin included: "starting above 22 Hz and
    ending below 43 Hz"."""
    start_hz, end_hz = card.band_needed_hz
    slowest_m_per_s, fastest_m_per_s = card.velocities_allowed_m_per_s
    return " and ".join(
        RANGE_GAP_WORDS[gap].format(
            start_hz=start_hz,
            end_hz=end_hz,
            slowest_m_per_s=slowest_m_per_s,
            fastest_m_per_s=fastest_m_per_s,
        )
        for gap in gaps
    )


def resampled_velocities(card: SilexCard, curve: DispersionCurve) -> np.ndarray:
    """`curve`'s velocities at the model's frequencies, extrapolated past its ends; raises
    ValueError when the curve falls outside the model's trained range beyond
    RANGE_MARGIN_FRACTION, in frequency or in velocity (range_gaps), saying how
    (range_gaps_text)."""
    if gaps := range_gaps(card, curve):
        raise ValueError(f"Outside Silex model {card.name}'s range: {range_gaps_text(card, gaps)}.")
    return _on_axis(card, curve)


def _on_axis(card: SilexCard, curve: DispersionCurve) -> np.ndarray:
    """`curve`'s velocities at the model's frequencies, extrapolated past its ends."""
    resample = interp1d(curve.frequencies_hz, curve.velocities_m_per_s, fill_value="extrapolate")  # pyright: ignore[reportArgumentType]
    return resample(card.frequencies_hz)
