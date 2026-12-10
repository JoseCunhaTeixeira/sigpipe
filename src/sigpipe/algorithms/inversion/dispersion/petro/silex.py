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

os.environ.setdefault("KERAS_BACKEND", "torch")
# A small network, quick on the CPU: the GPU may be serving another model, and every
# worker process would take a fraction of its memory. KERAS_TORCH_DEVICE=cuda overrides it.
os.environ.setdefault("KERAS_TORCH_DEVICE", "cpu")

if "tensorflow" not in sys.modules:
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
from sigpipe.objects.grounds.petro_model import PetroModel, SoilType
from sigpipe.objects.inversion.silex import END, PAD, START, SilexCard, Vocabulary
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
        velocities at its card's frequencies, scaled from its min_velocity_m_per_s to its
        max_velocity_m_per_s as 0 to 1. Each step, the likeliest word its grammar allows there (the
        vocabulary's forbidden indices masked), as silex's training taught it (keras-nlp's
        restrictive greedy sampler)."""
        indices = self.vocabulary.indices
        steps = self.vocabulary.forbidden_indices
        prompt = np.full((1, len(steps) + 1), indices[PAD], dtype=np.int32)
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
        its card's substratum. ValueError when the curve falls outside what it was trained on
        (resampled_velocities_m_per_s)."""
        card = self.card
        velocities_m_per_s = resampled_velocities(card, dispersion_curve)
        scaled = (velocities_m_per_s - card.min_velocity_m_per_s) / (
            card.max_velocity_m_per_s - card.min_velocity_m_per_s
        )
        words = [self.vocabulary.words[index] for index in self.decode(scaled)]
        # WATER_TABLE <depth>, then each layer's [SOILi] <soil> [THICKNESSi] <m> [Ni] <N>, END.
        layers = [words[start : start + 6] for start in range(2, len(words) - 1, 6)]
        return PetroModel(
            thicknesses_m=np.array([float(layer[3]) for layer in layers]),
            soils=tuple(SoilType(layer[1]) for layer in layers),
            coordination_numbers=np.array([float(layer[5]) for layer in layers]),
            non_slipping_fractions=np.full(len(layers), card.generation.non_slipping_fraction),
            water_table_depth_m=float(words[1]),
            substratum=card.generation.substratum,
            position=position,
        )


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
