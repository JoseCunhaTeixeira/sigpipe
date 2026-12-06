from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Self, cast

import numpy as np

os.environ.setdefault("KERAS_BACKEND", "torch")
# A small network, quick on the CPU: the GPU may be serving another model, and every
# worker process would take a share of its memory. KERAS_TORCH_DEVICE=cuda overrides it.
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

import keras
import keras_nlp  # noqa: F401  # pyright: ignore[reportUnusedImport]  import-only: registers keras-nlp's layers so keras.saving.load_model can resolve them

from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion import DispersionCurve, DispersionCurves, mode_name
from sigpipe.objects.model import Model
from sigpipe.objects.petro_model import PetroModel, SoilType

from .silex_catalog import SilexCard, bundled_silex_model_dir, load_silex_card, resampled_velocities

DEFAULT_MODEL_DIR = bundled_silex_model_dir("grand_est_15-50hz_193-415mps")
"""The Silex checkpoint used by `inversion_silex` when `model_dir` isn't given,
so sigpipe works out of the box even when installed as a dependency of another
project. Pass an explicit `model_dir` (e.g. from `bundled_silex_model_dir` for a
different bundled model, or your own retrained checkpoint) to use something
else instead."""


class SilexModel(Model):
    """Loaded Silex artifact: an encoder-decoder Keras model plus the
    vocab/normalization metadata needed to run it on a dispersion curve."""

    keras_model: keras.Model
    card: SilexCard  # what it was trained on
    word_to_index: dict[str, int]
    index_to_word: dict[int, str]
    forbidden_tokens: tuple[tuple[int, ...], ...]
    """Per-decode-step id blocklist enforcing the trained output grammar
    ([WT] <v> ([SOILi] <soil> [THICKNESSi] <v> [Ni] <v>)* [END]), copied
    verbatim from the export -- see export_legacy_model.py."""

    @classmethod
    def load(cls, path: Path) -> Self:
        """The Silex model saved in folder `path` (its network, vocabulary and card)."""
        loaded = keras.saving.load_model(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
            path / "silex.keras"
        )
        keras_model = cast("keras.Model", loaded)
        vocab = json.loads((path / "vocab.json").read_text(encoding="utf-8"))

        return cls(
            keras_model=keras_model,
            card=load_silex_card(path),
            word_to_index=vocab["word_to_index"],
            index_to_word={int(k): v for k, v in vocab["index_to_word"].items()},
            forbidden_tokens=tuple(tuple(step) for step in vocab["forbidden_tokens"]),
        )

    def _preprocess(self, dispersion_curve: DispersionCurve) -> np.ndarray:
        """Resample onto the model's fixed frequency axis and min-max normalize,
        matching the reference implementation's `misc.resamp` + `run_invertion.py` exactly.

        Raises ValueError if `dispersion_curve` doesn't cover the model's trained
        frequency/velocity range (silex_catalog.resampled_velocities): silently
        extrapolating, or normalizing far outside [0, 1], gives an unreliable
        prediction instead of a clear failure.
        """
        card = self.card
        vs_norm = (resampled_velocities(card, dispersion_curve) - card.min_vel) / (
            card.max_vel - card.min_vel
        )
        return vs_norm.reshape(1, card.n_freqs, 1).astype(np.float32)

    def _decode(self, x: np.ndarray) -> list[int]:
        """Greedy, grammar-masked autoregressive decode -- a direct reimplementation
        of `Transformer.decode_seq_restrictive`/`RestrictiveSampler` without keras-nlp's
        Sampler machinery. `forbidden_tokens[i]` masks the logits used to fill prompt
        position `i + 1`, mirroring RestrictiveSampler's `index-1`-vs-`index` bookkeeping."""
        end_id = self.word_to_index["[END]"]
        pad_id = self.word_to_index["[PAD]"]

        prompt = np.full((1, self.card.output_seq_length), pad_id, dtype=np.int32)
        prompt[0, 0] = self.word_to_index["[START]"]

        decoded: list[int] = []
        for i in range(self.card.output_seq_length - 1):
            # keras's stubs leave Model.__call__/ops.convert_to_numpy's return types
            # too loose for pyright to narrow even with an explicit Any annotation;
            # np.asarray(..., dtype=...) below re-establishes a concrete type for
            # everything downstream.
            logits: Any = self.keras_model([x, prompt], training=False)  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
            raw_step_logits = keras.ops.convert_to_numpy(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType, reportIndexIssue, reportOptionalSubscript]
                logits[:, i, :]
            )[0]
            step_logits = np.asarray(
                raw_step_logits,  # pyright: ignore[reportUnknownArgumentType]
                dtype=np.float32,
            )
            step_logits[list(self.forbidden_tokens[i])] = -np.inf
            next_id = int(np.argmax(step_logits))
            decoded.append(next_id)
            if next_id == end_id:
                break
            prompt[0, i + 1] = next_id

        return decoded

    def predict(self, dispersion_curve: DispersionCurve, position: Coordinate) -> PetroModel:
        """Predict a PetroModel from one Rayleigh fundamental-mode dispersion curve: its soils,
        their coordination numbers and the water table's depth, each layer the card's
        non-slipping fraction (its `frac`), over the card's substratum."""
        x = self._preprocess(dispersion_curve)
        decoded_ids = self._decode(x)
        words = [self.index_to_word[i] for i in decoded_ids]

        # Fixed stride-6-per-layer layout after dropping the leading [START]:
        # words[0:2] = [WT] <value>, then per layer i: [SOILi] <soil>
        # [THICKNESSi] <thickness> [Ni] <N> -- identical strides to
        # run_invertion.py's decoded_GM parsing.
        water_table_depth = float(words[1])
        soil_words = [word for word in words[3::6] if word not in ("[PAD]", "[END]")]
        thickness_words = [word for word in words[5::6] if word not in ("[PAD]", "[END]")]
        coordination_number_words = [word for word in words[7::6] if word not in ("[PAD]", "[END]")]

        return PetroModel(
            thicknesses=np.array([float(word) for word in thickness_words]),
            soils=tuple(SoilType(word) for word in soil_words),
            coordination_numbers=np.array([float(word) for word in coordination_number_words]),
            non_slipping_fractions=np.full(len(soil_words), self.card.frac),
            water_table_depth=water_table_depth,
            substratum=self.card.substratum,
            position=position,
        )


@lru_cache(maxsize=4)
def _load_silex_model(model_dir: Path) -> SilexModel:
    return SilexModel.load(model_dir)


def inversion_silex(
    dispersion_curves: DispersionCurves,
    position: Coordinate,
    model_dir: Path | None = None,
) -> PetroModel:
    """Predict a PetroModel from the fundamental mode of Rayleigh waves (rayleigh_0) in
    `dispersion_curves`, using the Silex model artifact at `model_dir`
    (loaded once and cached -- see `_load_silex_model`). Defaults to the
    checkpoint bundled with sigpipe (`DEFAULT_MODEL_DIR`) when not given. Rayleigh waves' phase
    velocities only, those its models were trained on: ValueError for a curve of Love waves or of
    group velocities."""
    curve = next((dc for dc in dispersion_curves.curves if dc.mode == 0), None)
    if curve is None:
        raise ValueError(
            "Silex inverts the fundamental mode of Rayleigh waves: no curve of "
            f"{mode_name('rayleigh', 0)} given"
        )
    if curve.wave_type != "rayleigh":
        raise ValueError(
            "Silex inverts Rayleigh waves, those its models were trained on: a curve of "
            f"{curve.wave_type} waves is not inverted"
        )
    if curve.velocity_type != "phase":
        raise ValueError(
            "Silex inverts phase velocities, those its models were trained on: "
            "a curve of group velocities is not inverted"
        )

    model = _load_silex_model(model_dir if model_dir is not None else DEFAULT_MODEL_DIR)
    return model.predict(curve, position)
