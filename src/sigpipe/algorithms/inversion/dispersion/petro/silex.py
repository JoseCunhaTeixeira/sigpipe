"""A Silex model (SilexModel) and the petrophysical inversion by it (inversion_silex): a soil
column (a PetroModel) predicted from the phase velocities of Rayleigh waves' mode 0 by the
model's network (keras: the silex extra)."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import sys
import tempfile
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, Self, cast

import numpy as np

# keras's backend, unless the program names another: torch, keras reading it at its first
# import (here: this module is imported when Silex runs). The device keras runs on is the
# program's to choose (KERAS_TORCH_DEVICE, before this import): keras takes a GPU torch finds,
# else the CPU.
os.environ.setdefault("KERAS_BACKEND", "torch")

if "tensorflow" not in sys.modules and importlib.util.find_spec("tensorflow") is None:
    # Only where no TensorFlow is installed: a program's own is never stood in for.
    # keras-hub >=0.31 (what `keras-nlp` now re-exports) unconditionally imports
    # TF-only multimodal model converters from its top-level __init__, even
    # though we only need its 4 core NLP layers below and never touch those
    # converters. Separately, keras's own (backend-agnostic) save/load code
    # lazily probes `tf.TensorShape`/`tf.DType`/`tf.TypeSpec`/`tf.dtypes` to
    # special-case real TensorFlow tensors -- harmless to stub out, since a
    # torch-backend model never produces real instances of those. TensorFlow
    # has no Python 3.14 wheels yet, so without this stub `import keras_nlp`
    # (and keras's own model loading) is simply impossible on this project's
    # Python version. Remove once keras-hub lazy-imports those converters or
    # TensorFlow ships 3.14 wheels.
    class _StubTensorShape:
        pass

    class _StubDType:
        pass

    class _StubTypeSpec:
        pass

    _tf_stub_spec = importlib.machinery.ModuleSpec("tensorflow", loader=None)
    _tf_stub = importlib.util.module_from_spec(_tf_stub_spec)
    setattr(_tf_stub, "TensorShape", _StubTensorShape)  # noqa: B010
    setattr(_tf_stub, "DType", _StubDType)  # noqa: B010
    setattr(_tf_stub, "TypeSpec", _StubTypeSpec)  # noqa: B010
    setattr(_tf_stub, "dtypes", object())  # noqa: B010
    sys.modules["tensorflow"] = _tf_stub

try:
    import keras
    import keras_nlp  # noqa: F401  # pyright: ignore[reportUnusedImport]  import-only: registers keras-nlp's layers so keras.saving.load_model can resolve them
except ModuleNotFoundError as error:
    raise ModuleNotFoundError(
        f"Silex needs {error.name}, not installed: install sigpipe's silex extra "
        "(pip install 'sigpipe[silex]', or uv sync --extra silex)",
        name=error.name,
    ) from error

from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import DispersionCurve, mode_name
from sigpipe.objects.grounds.petro_model import PetroModel
from sigpipe.objects.inversion.silex import (
    END,
    PAD,
    START,
    SilexCard,
    Vocabulary,
    scaled_velocities,
    sentence_column,
)
from sigpipe.objects.model import Model

from .catalog import (
    CARD_FILE,
    NETWORK_FILE,
    VOCABULARY_FILE,
    check_silex_model,
    resampled_velocities,
)


class SilexModel(Model):
    """A Silex model: its encoder-decoder network, which writes a soil column's words for a
    curve's velocities, what it was trained on (`card`) and the words it writes (`vocabulary`).
    A model is one site's: trained on soil columns drawn for that site (its soils, thicknesses,
    water tables and substratum: `card.generation`), it holds there only, and every new site
    needs its own training and model (silex). Saved and loaded as a folder of its network
    (NETWORK_FILE), card and vocabulary."""

    network: keras.Model
    card: SilexCard
    vocabulary: Vocabulary

    @classmethod
    def load(cls, path: Path) -> Self:
        """The Silex model saved in folder `path`. ValueError, before keras reads anything, saying
        what is missing or wrong in it (check_silex_model)."""
        card = check_silex_model(path)
        network = cast(
            "keras.Model",
            keras.saving.load_model(path / NETWORK_FILE),  # pyright: ignore[reportUnknownMemberType]
        )
        return cls(network=network, card=card, vocabulary=Vocabulary.load(path / VOCABULARY_FILE))

    def save(self, path: Path) -> None:
        """This model written to folder `path` (made if needed), each file whole or not at all."""
        path.mkdir(parents=True, exist_ok=True)
        # keras writes a file named .keras only: written in a folder beside, then renamed.
        with tempfile.TemporaryDirectory(dir=path) as partial:
            network = Path(partial) / NETWORK_FILE
            self.network.save(network)  # pyright: ignore[reportUnknownMemberType]
            network.replace(path / NETWORK_FILE)
        self.card.save(path / CARD_FILE)
        self.vocabulary.save(path / VOCABULARY_FILE)

    def decode(self, inputs: np.ndarray) -> tuple[int, ...]:
        """The indices of the words the network writes for `inputs`, END last: a curve's
        velocities at its card's frequencies, as its network takes them (scaled_velocities). Each
        step, the likeliest word its grammar allows there (the vocabulary's forbidden indices
        masked), as silex's training taught it (keras-nlp's restrictive greedy sampler)."""
        indices = self.vocabulary.indices
        steps = self.vocabulary.forbidden_indices
        prompt = np.full((1, self.vocabulary.sequence_length), indices[PAD], dtype=np.int32)
        prompt[0, 0] = indices[START]
        curve = np.asarray(inputs, dtype=np.float32).reshape(1, -1, 1)
        decoded: list[int] = []
        for step, forbidden in enumerate(steps):
            # keras's stubs leave a model's call and convert_to_numpy too loose for pyright:
            # np.asarray gives the logits their type.
            logits: Any = self.network([curve, prompt], training=False)  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
            step_logits = np.asarray(
                keras.ops.convert_to_numpy(logits[:, step, :])[0],  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType, reportIndexIssue, reportOptionalSubscript]
                dtype=np.float32,
            )
            step_logits[list(forbidden)] = -np.inf
            word = int(np.argmax(step_logits))
            decoded.append(word)
            if word == indices[END]:
                break
            prompt[0, step + 1] = word
        return tuple(decoded)

    def predict(self, dispersion_curve: DispersionCurve, position: Coordinate) -> PetroModel:
        """The soil column under `position` the network writes for one curve of Rayleigh waves'
        fundamental mode's phase velocities: its soils, their thicknesses and coordination
        numbers and the water table's depth, each layer its card's non-slipping fraction, over
        its card's substratum (sentence_column). ValueError when the curve falls outside what it
        was trained on (resampled_velocities)."""
        card = self.card
        velocities_m_per_s = resampled_velocities(card, dispersion_curve)
        sentence = self.decode(scaled_velocities(card, velocities_m_per_s))
        return sentence_column(sentence, self.vocabulary, card.generation, position)


@lru_cache(maxsize=4)
def _load_silex_model(model_folder: Path) -> SilexModel:
    return SilexModel.load(model_folder)


def inversion_silex(
    dispersion_curves: Sequence[DispersionCurve], position: Coordinate, model_folder: Path
) -> PetroModel:
    """Predict a PetroModel from the phase velocities of Rayleigh waves' fundamental mode
    (rayleigh_0) among `dispersion_curves`, those its models were trained on (the others not
    used), using the Silex model in folder `model_folder` (loaded once and cached): one trained for
    the curves' site, a model being one site's (SilexModel). ValueError when no such curve is
    given."""
    curve = next(
        (
            one
            for one in dispersion_curves
            if (one.wave_type, one.velocity_type, one.mode) == ("rayleigh", "phase", 0)
        ),
        None,
    )
    if curve is None:
        raise ValueError(
            "Silex inverts the phase velocities of Rayleigh waves' fundamental mode, those its "
            f"models were trained on: no curve of {mode_name('rayleigh', 0)}'s phase velocities "
            "given"
        )

    model = _load_silex_model(model_folder)
    return model.predict(curve, position)
