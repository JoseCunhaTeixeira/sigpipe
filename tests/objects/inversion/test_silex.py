"""Silex's objects: what a model was trained on (its card, how its training columns were drawn and
their curves computed) and the words it writes (its vocabulary), each read back as saved and
refused out of shape."""

from pathlib import Path

import numpy as np
import pytest

from sigpipe.algorithms.inversion.dispersion.petro.catalog import (
    CARD_FILE,
    VOCABULARY_FILE,
    bundled_silex_model_dir,
)
from sigpipe.objects.grounds.petro_model import SoilType
from sigpipe.objects.grounds.rock_physics import RockPhysics
from sigpipe.objects.inversion.silex import END, Generation, SilexCard, Vocabulary

GRAND_EST = "grand_est_15-50hz_193-415mps"
FOLDER = bundled_silex_model_dir(GRAND_EST)


def test_a_card_is_read_back_as_saved(tmp_path: Path) -> None:
    card = SilexCard.load(FOLDER / CARD_FILE)

    card.save(tmp_path / CARD_FILE)

    assert SilexCard.load(tmp_path / CARD_FILE).model_dump_json() == card.model_dump_json()
    np.testing.assert_array_equal(card.frequencies_hz, np.arange(15.0, 51.0))


def test_the_bundled_card_says_what_it_was_trained_on() -> None:
    card = SilexCard.load(FOLDER / CARD_FILE)
    generation = card.generation

    assert (card.name, card.min_velocity_m_per_s, card.max_velocity_m_per_s) == (
        GRAND_EST,
        192.854,
        414.835,
    )
    # Its substratum: 5 m at a Vs of 1_000 m/s over a half-space at 2_000 m/s, not drawn.
    assert generation.substratum.thicknesses_m.tolist() == [5.0, 0.0]
    assert generation.substratum.shear_velocities_m_per_s.tolist() == [1_000.0, 2_000.0]
    assert generation.soils == (SoilType.CLAY, SoilType.LOAM, SoilType.SILT, SoilType.SAND)
    assert generation.rock_physics == RockPhysics()
    assert (generation.non_slipping_fraction, generation.depth_step_m) == (0.3, 0.1)
    # Its thicknesses and water tables as its vocabulary gives them; where they come from said.
    np.testing.assert_array_equal(generation.thicknesses_m, np.arange(1.0, 21.0))
    np.testing.assert_array_equal(generation.water_table_depths_m, np.arange(0.5, 10.5, 0.5))
    assert card.generation_note is not None and "unconfirmed" in card.generation_note


def test_a_vocabulary_indexes_its_words() -> None:
    vocabulary = Vocabulary.load(FOLDER / VOCABULARY_FILE)

    assert len(vocabulary.words) == 50
    assert vocabulary.indices[END] == vocabulary.words.index(END)
    assert len(vocabulary.forbidden_indices) == 27


def test_silex_objects_out_of_shape_are_refused() -> None:
    card = SilexCard.load(FOLDER / CARD_FILE)
    vocabulary = Vocabulary.load(FOLDER / VOCABULARY_FILE)

    with pytest.raises(ValueError, match="whole steps"):
        card.replace(frequency_step_hz=1.5)
    with pytest.raises(ValueError, match="one weight a layer count"):
        Generation(
            model_count=10,
            coordination_numbers=(6,),
            non_slipping_fraction=0.3,
            layer_count_weights=(0.5, 0.5),
        )
    with pytest.raises(ValueError, match="twice"):
        vocabulary.replace(words=(*vocabulary.words[:-1], vocabulary.words[0]))
    with pytest.raises(ValueError, match="no word"):
        vocabulary.replace(forbidden_indices=((len(vocabulary.words),),))
