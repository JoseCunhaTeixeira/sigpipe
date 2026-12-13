"""Silex's objects: what a model was trained on (its card, how its training columns were drawn and
their curves computed) and the words it writes (its vocabulary), each read back as saved and
refused out of shape; a soil column written as a model's sentence and read back, and a curve
scaled as its network takes it."""

from pathlib import Path

import numpy as np
import pytest
from layered_grounds import SUBSTRATUM

from sigpipe.algorithms.inversion.dispersion.petro.catalog import (
    CARD_FILE,
    VOCABULARY_FILE,
    bundled_silex_model_folder,
)
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.grounds.petro_model import PetroModel, SoilType, soil_name
from sigpipe.objects.grounds.rock_physics import RockPhysics
from sigpipe.objects.inversion.silex import (
    END,
    PAD,
    START,
    WATER_TABLE,
    Generation,
    SilexCard,
    Vocabulary,
    column_sentence,
    column_sentences,
    generation_vocabulary,
    scaled_velocities,
    sentence_column,
)

GRAND_EST = "grand_est_15-50hz_193-415mps"
FOLDER = bundled_silex_model_folder(GRAND_EST)
HERE = Coordinate(x_m=6.0, y_m=0.0, z_m=0.0)


def _column(
    soils: tuple[SoilType, ...],
    thicknesses_m: list[float],
    coordination_numbers: list[float],
    water_table_depth_m: float,
) -> PetroModel:
    """A column as silex draws one on the bundled model's generation."""
    generation = SilexCard.load(FOLDER / CARD_FILE).generation
    return PetroModel(
        thicknesses_m=np.array(thicknesses_m),
        soils=soils,
        coordination_numbers=np.array(coordination_numbers),
        non_slipping_fractions=np.full(len(soils), generation.non_slipping_fraction),
        water_table_depth_m=water_table_depth_m,
        substratum=generation.substratum,
        position=HERE,
    )


# A column of one layer, one of two and one of the most layers the bundled model writes, four.
COLUMNS = (
    _column((SoilType.SAND,), [20.0], [10.0], 0.5),
    _column((SoilType.CLAY, SoilType.SILT), [3.0, 17.0], [6.0, 8.0], 4.5),
    _column(
        (SoilType.CLAY, SoilType.SAND, SoilType.SILT, SoilType.SAND),
        [2.0, 1.0, 1.0, 16.0],
        [6.0, 9.0, 10.0, 10.0],
        10.0,
    ),
)
# What a site gives for its training columns: its grains and its whole ground.
SITE: dict[str, object] = {
    "model_count": 10,
    "coordination_numbers": (6,),
    "non_slipping_fraction": 0.3,
    "soils": (SoilType.CLAY, SoilType.SAND),
    "max_layer_count": 2,
    "layer_count_weights": (0.3, 0.7),
    "min_thickness_m": 1.0,
    "thickness_step_m": 1.0,
    "max_depth_m": 10.0,
    "min_water_table_depth_m": 1.0,
    "max_water_table_depth_m": 5.0,
    "water_table_depth_step_m": 1.0,
    "substratum": SUBSTRATUM,
}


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

    with pytest.raises(ValueError, match="max_frequency_hz 50 is not on the frequencies grid"):
        card.replace(frequency_step_hz=1.5)
    with pytest.raises(ValueError, match="one weight for each layer count"):
        Generation.model_validate({**SITE, "layer_count_weights": (0.5, 0.2, 0.3)})
    # Every soil of its training columns a soil: no empty one among them.
    with pytest.raises(ValueError, match=r"soils\.0"):
        Generation.model_validate({**SITE, "soils": ("", SoilType.SAND)})
    with pytest.raises(ValueError, match="twice"):
        vocabulary.replace(words=(*vocabulary.words[:-1], vocabulary.words[0]))
    with pytest.raises(ValueError, match="no word"):
        vocabulary.replace(forbidden_indices=((len(vocabulary.words),),))


def test_the_bundled_models_generation_gives_its_vocabulary() -> None:
    card = SilexCard.load(FOLDER / CARD_FILE)

    assert generation_vocabulary(card.generation) == Vocabulary.load(FOLDER / VOCABULARY_FILE)


@pytest.mark.parametrize("column", COLUMNS, ids=lambda column: f"{column.layer_count} layers")
def test_a_drawn_column_is_read_back_from_its_sentence(column: PetroModel) -> None:
    generation = SilexCard.load(FOLDER / CARD_FILE).generation
    vocabulary = Vocabulary.load(FOLDER / VOCABULARY_FILE)

    sentence = column_sentence(column, vocabulary)
    read = sentence_column(sentence, vocabulary, generation, HERE)

    # START, the water table, six words a layer, END, then PAD: as long as the network's
    # sequence and START.
    words = [vocabulary.words[index] for index in sentence]
    assert len(words) == vocabulary.sequence_length + 1 == 6 * generation.max_layer_count + 5
    assert words[:3] == [START, WATER_TABLE, f"{column.water_table_depth_m:.2f}"]
    assert words[3:9] == [
        "[SOIL1]",
        soil_name(column.soils[0]),
        "[THICKNESS1]",
        f"{column.thicknesses_m[0]:.2f}",
        "[N1]",
        f"{column.coordination_numbers[0]:.2f}",
    ]
    end = 3 + 6 * column.layer_count
    assert words[end:] == [END, *[PAD] * (len(words) - end - 1)]
    # Read back as it was drawn, to the words' hundredth.
    assert (read.soils, read.position, read.substratum) == (
        column.soils,
        column.position,
        column.substratum,
    )
    for values, drawn in (
        (read.thicknesses_m, column.thicknesses_m),
        (read.coordination_numbers, column.coordination_numbers),
        (read.non_slipping_fractions, column.non_slipping_fractions),
        (np.array([read.water_table_depth_m]), np.array([column.water_table_depth_m])),
    ):
        np.testing.assert_allclose(values, drawn, atol=0.005)


def test_a_column_the_vocabulary_cannot_write_is_refused_naming_its_word() -> None:
    vocabulary = Vocabulary.load(FOLDER / VOCABULARY_FILE)
    # 0.5 m: a word (a water table's depth), never a thickness: thinner than the least, 1 m.
    thin = _column((SoilType.CLAY, SoilType.SAND), [0.5, 19.5], [6.0, 7.0], 2.0)
    unknown = _column((SoilType.CLAY_LOAM,), [20.0], [6.0], 2.0)
    deep = _column((SoilType.CLAY, SoilType.SAND) * 3, [2.0] * 5 + [10.0], [6.0] * 6, 2.0)

    with pytest.raises(ValueError, match=r"0\.50"):
        column_sentence(thin, vocabulary)
    with pytest.raises(ValueError, match="clayloam"):
        column_sentence(unknown, vocabulary)
    with pytest.raises(ValueError, match="6 layers"):
        column_sentence(deep, vocabulary)


def _at_once(columns: list[PetroModel]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """`columns` as column_sentences takes them: their water tables' depths, and their layers'
    soils' names, thicknesses and coordination numbers padded to the most layers, NaN thick past a
    column's last (its soil's name and its number there not read)."""
    most = max(column.layer_count for column in columns)

    def padded(values: np.ndarray) -> np.ndarray:
        return np.pad(values, (0, most - values.size), constant_values=np.nan)

    return (
        np.array([column.water_table_depth_m for column in columns]),
        np.array(
            [
                [*(soil_name(soil) for soil in column.soils), *[""] * (most - column.layer_count)]
                for column in columns
            ]
        ),
        np.array([padded(column.thicknesses_m) for column in columns]),
        np.array(
            [padded(np.array(column.coordination_numbers, dtype=float)) for column in columns]
        ),
    )


def test_columns_are_written_at_once_as_each_is_written() -> None:
    vocabulary = Vocabulary.load(FOLDER / VOCABULARY_FILE)

    sentences = column_sentences(*_at_once(list(COLUMNS)), vocabulary)

    assert sentences.tolist() == [list(column_sentence(column, vocabulary)) for column in COLUMNS]


def test_columns_the_vocabulary_cannot_write_are_refused_naming_the_first_and_its_word() -> None:
    vocabulary = Vocabulary.load(FOLDER / VOCABULARY_FILE)
    thin = _column((SoilType.CLAY, SoilType.SAND), [0.5, 19.5], [6.0, 7.0], 2.0)
    deep = _column((SoilType.CLAY, SoilType.SAND) * 3, [2.0] * 5 + [10.0], [6.0] * 6, 2.0)
    depths_m, soil_names, thicknesses_m, coordination_numbers = _at_once([COLUMNS[0], thin])
    # A layer past a column's last (NaN thick) before one of its own: no column's layers.
    gapped = thicknesses_m.copy()
    gapped[0, :] = [np.nan, 5.0]

    with pytest.raises(
        ValueError, match=r"^The vocabulary cannot write 0\.50 as word 6 of column 1's sentence"
    ):
        column_sentences(depths_m, soil_names, thicknesses_m, coordination_numbers, vocabulary)
    with pytest.raises(ValueError, match="Column 1 has 6 layers"):
        column_sentences(*_at_once([COLUMNS[0], deep]), vocabulary)
    with pytest.raises(ValueError, match="Column 0 has a layer after one with NaN thickness"):
        column_sentences(depths_m, soil_names, gapped, coordination_numbers, vocabulary)


def test_a_sentence_out_of_its_order_is_refused() -> None:
    generation = SilexCard.load(FOLDER / CARD_FILE).generation
    vocabulary = Vocabulary.load(FOLDER / VOCABULARY_FILE)
    sentence = list(column_sentence(COLUMNS[1], vocabulary))
    # Its first layer's soil and thickness swapped.
    sentence[4], sentence[6] = sentence[6], sentence[4]

    with pytest.raises(ValueError, match="This sentence is not a soil column"):
        sentence_column(sentence, vocabulary, generation, HERE)


def test_a_curve_is_scaled_from_its_cards_slowest_to_its_fastest() -> None:
    card = SilexCard.load(FOLDER / CARD_FILE)
    slowest_m_per_s, fastest_m_per_s = card.min_velocity_m_per_s, card.max_velocity_m_per_s
    velocities_m_per_s = np.array(
        [slowest_m_per_s, 0.5 * (slowest_m_per_s + fastest_m_per_s), fastest_m_per_s]
    )

    np.testing.assert_allclose(scaled_velocities(card, velocities_m_per_s), [0.0, 0.5, 1.0])


@pytest.mark.parametrize(
    ("changed", "refused"),
    [
        # The least thickness whole steps from 0, the depth on the thicknesses' grid: a column's
        # last layer, what is left of its depth, is then one of its thicknesses.
        ({"min_thickness_m": 1.5}, "min_thickness_m 1.5"),
        ({"max_depth_m": 10.5}, "max_depth_m 10.5"),
        ({"thickness_step_m": 0.3, "min_thickness_m": 0.9}, "max_depth_m 10"),
        ({"max_water_table_depth_m": 4.5}, "max_water_table_depth_m 4.5"),
        ({"max_frequency_hz": 99.5}, "max_frequency_hz 99.5"),
        # Its most layers, each as thin as it may be, within its depth.
        ({"min_thickness_m": 6.0}, "max_layer_count 2"),
    ],
)
def test_a_generation_refuses_what_its_grid_cannot_draw_naming_the_field(
    changed: dict[str, float], refused: str
) -> None:
    with pytest.raises(ValueError, match=refused):
        Generation.model_validate({**SITE, **changed})


def test_a_generations_thicknesses_and_water_tables_end_at_their_bounds() -> None:
    # Steps of 0.1 m, which np.arange's float noise would step past.
    generation = Generation.model_validate(
        {
            **SITE,
            "max_layer_count": 1,
            "layer_count_weights": (1.0,),
            "thickness_step_m": 0.1,
            "max_depth_m": 1.3,
            "max_water_table_depth_m": 1.3,
            "water_table_depth_step_m": 0.1,
        }
    )

    np.testing.assert_allclose(generation.thicknesses_m, [1.0, 1.1, 1.2, 1.3])
    np.testing.assert_allclose(generation.water_table_depths_m, [1.0, 1.1, 1.2, 1.3])


@pytest.mark.parametrize("missing", [name for name in SITE if name != "model_count"])
def test_a_generation_without_a_sites_ground_names_the_field_it_lacks(missing: str) -> None:
    given = {name: value for name, value in SITE.items() if name != missing}

    with pytest.raises(ValueError, match=rf"{missing}\n\s+Field required"):
        Generation.model_validate(given)


def test_a_generation_defaults_what_only_tunes_the_training() -> None:
    generation = Generation.model_validate(SITE)

    assert (generation.depth_step_m, generation.min_depth_step_m) == (0.1, 0.001)
    np.testing.assert_array_equal(generation.frequencies_hz, np.arange(5.0, 101.0))
    assert generation.rock_physics == RockPhysics()
    np.testing.assert_array_equal(generation.thicknesses_m, np.arange(1.0, 11.0))
    np.testing.assert_array_equal(generation.water_table_depths_m, np.arange(1.0, 6.0))
