"""What a Silex model holds besides its network (algorithms.inversion.dispersion.petro.silex's SilexModel):
how its training columns were drawn and their curves computed (Generation), what it was trained
on (SilexCard) and the words it writes (Vocabulary); and what its network takes and writes, once
for its training (silex) and its prediction: a generation's vocabulary (generation_vocabulary), a
soil column's sentence or a training set's at once (column_sentence, column_sentences), the column
a sentence says (sentence_column), a curve's velocities scaled as the network takes them
(scaled_velocities)."""

from collections.abc import Sequence
from typing import Literal, Self

import numpy as np
from pydantic import Field, PositiveInt, model_validator

from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.grounds.petro_model import PetroModel, SoilType, soil_name
from sigpipe.objects.grounds.rock_physics import RockPhysics
from sigpipe.objects.grounds.velocity_model import VelocityModel
from sigpipe.objects.model import Model, NonNegative, Positive

# How far a curve's band or velocities may fall short of (or overshoot) a model's trained ones, as
# a fraction of their range: a 15-50 Hz model takes a curve starting as late as 22 Hz or ending as
# early as 43 Hz. Within it, the model extrapolates a little; past it, its prediction is
# unreliable, and refused.
RANGE_MARGIN_FRACTION = 0.20

# How a curve falls outside a model's trained range.
type RangeGap = Literal["starts_late", "ends_early", "too_slow", "too_fast"]

# The words of every Silex vocabulary besides its soils, its numbers and its layers' keywords
# ([SOIL1], [THICKNESS1], [N1]...): the padding, a soil column's first and last words, and the
# keyword before its water table's depth.
PAD = "[PAD]"
START = "[START]"
END = "[END]"
WATER_TABLE = "[WT]"


# Two values are whole steps apart when their count of steps lies within this fraction of a whole
# number (of 1, under a step): float noise (0.1 m's) is whole, a part of a step never.
STEP_MARGIN_FRACTION = 1e-9


def _on_grid(name: str, value: float, grid: str, start: float, step: float) -> None:
    """ValueError naming field `name` and its `value` unless it lies whole steps of `step` from
    `start` (within STEP_MARGIN_FRACTION), on `grid`."""
    count = (value - start) / step
    if abs(count - round(count)) > STEP_MARGIN_FRACTION * max(1.0, abs(count)):
        raise ValueError(
            f"{name} {value:g} is not on the {grid} grid. It must be a whole number of steps of "
            f"{step:g} from {start:g}."
        )


def _grid(start: float, stop: float, step: float) -> np.ndarray:
    """From `start` to `stop` by `step`, both included, whole steps apart (each object's
    validator checks it): never a step past `stop`, as np.arange's float noise may be."""
    return start + step * np.arange(round((stop - start) / step) + 1)


class Generation(Model):
    """How a Silex model's training columns are drawn, and their curves computed. `model_count`
    columns of 1 to `max_layer_count` layers (as many with `layer_count_weights`' odds), each
    layer a soil of `soils` (never the one above it), a thickness of `thicknesses_m` (m), a
    coordination number of `coordination_numbers` and `non_slipping_fraction` of its grains'
    contacts not slipping, its soils reaching `max_depth_m` (m) over `substratum`, its water table
    one of `water_table_depths_m` (m) down. A column's curve: its fundamental Rayleigh mode's
    phase velocities at `frequencies_hz` (Hz), with `rock_physics`, the column sampled every
    `depth_step_m` (m), or finer while a frequency is not resolved, down to `min_depth_step_m`.

    The columns are the site's ground: a site gives every one of its fields, none has a default
    (a ground nobody gave is not the site's). What only tunes the training has one: the depth
    steps, the curves' frequencies and the rock physics' constants."""

    model_count: PositiveInt
    soils: tuple[SoilType, ...]
    max_layer_count: PositiveInt
    layer_count_weights: tuple[NonNegative, ...]
    min_thickness_m: Positive
    thickness_step_m: Positive
    max_depth_m: Positive
    min_water_table_depth_m: NonNegative
    max_water_table_depth_m: NonNegative
    water_table_depth_step_m: Positive
    coordination_numbers: tuple[PositiveInt, ...]
    non_slipping_fraction: NonNegative = Field(le=1)
    substratum: VelocityModel
    depth_step_m: Positive = 0.1
    min_depth_step_m: Positive = 0.001
    min_frequency_hz: Positive = 5.0
    max_frequency_hz: Positive = 100.0
    frequency_step_hz: Positive = 1.0
    rock_physics: RockPhysics = RockPhysics()

    @model_validator(mode="after")
    def _draws(self) -> Self:
        if len(self.layer_count_weights) != self.max_layer_count or not any(
            self.layer_count_weights
        ):
            raise ValueError(
                "layer_count_weights needs one weight for each layer count, 1 to "
                f"{self.max_layer_count}, and not all 0. Got {self.layer_count_weights}."
            )
        if not (self.soils and self.coordination_numbers):
            raise ValueError("Give at least one soil and one coordination number to draw from.")
        for name, low, high in (
            ("thicknesses", self.min_thickness_m, self.max_depth_m),
            ("water table depths", self.min_water_table_depth_m, self.max_water_table_depth_m),
            ("frequencies", self.min_frequency_hz, self.max_frequency_hz),
            ("depth steps", self.min_depth_step_m, self.depth_step_m),
        ):
            if high < low:
                raise ValueError(f"The {name} must run up from {low:g}, not down to {high:g}.")
        # Only what its grids can draw: a column's last layer, what is left of its depth, is one
        # of its thicknesses when the least thickness and the depth are whole steps from 0.
        step_m = self.thickness_step_m
        _on_grid("min_thickness_m", self.min_thickness_m, "thickness steps", 0.0, step_m)
        _on_grid("max_depth_m", self.max_depth_m, "thicknesses", self.min_thickness_m, step_m)
        _on_grid(
            "max_water_table_depth_m",
            self.max_water_table_depth_m,
            "water table depths",
            self.min_water_table_depth_m,
            self.water_table_depth_step_m,
        )
        _on_grid(
            "max_frequency_hz",
            self.max_frequency_hz,
            "frequencies",
            self.min_frequency_hz,
            self.frequency_step_hz,
        )
        # Counted in steps, whole: its most layers, each as thin as it may be, within its depth.
        if self.max_layer_count * round(self.min_thickness_m / step_m) > round(
            self.max_depth_m / step_m
        ):
            raise ValueError(
                f"max_layer_count {self.max_layer_count} layers of at least min_thickness_m "
                f"{self.min_thickness_m:g} reach below max_depth_m {self.max_depth_m:g}. Lower "
                "max_layer_count or min_thickness_m, or raise max_depth_m."
            )
        return self

    @property
    def thicknesses_m(self) -> np.ndarray:
        """The thicknesses a layer may have, m."""
        return _grid(self.min_thickness_m, self.max_depth_m, self.thickness_step_m)

    @property
    def water_table_depths_m(self) -> np.ndarray:
        """The depths the water table may lie at, m."""
        return _grid(
            self.min_water_table_depth_m,
            self.max_water_table_depth_m,
            self.water_table_depth_step_m,
        )

    @property
    def frequencies_hz(self) -> np.ndarray:
        """The frequencies of a column's curve, Hz."""
        return _grid(self.min_frequency_hz, self.max_frequency_hz, self.frequency_step_hz)


class SilexCard(Model):
    """What Silex model `name` was trained on: a curve's velocities at `frequencies_hz` (Hz,
    `min_frequency_hz` to `max_frequency_hz` by `frequency_step_hz`), scaled from
    `min_velocity_m_per_s` to `max_velocity_m_per_s` (m/s) as 0 to 1, the soil columns of
    `generation` giving them; where its generation's settings come from when they are not the
    training's own, `generation_note`."""

    name: str = Field(min_length=1)
    min_frequency_hz: Positive
    max_frequency_hz: Positive
    frequency_step_hz: Positive
    min_velocity_m_per_s: Positive
    max_velocity_m_per_s: Positive
    generation: Generation
    generation_note: str | None = None

    @model_validator(mode="after")
    def _ranges(self) -> Self:
        if not (
            self.min_frequency_hz < self.max_frequency_hz
            and self.min_velocity_m_per_s < self.max_velocity_m_per_s
        ):
            raise ValueError(
                "The frequency band and the velocities must each have some width. Got "
                f"{self.min_frequency_hz:g} to {self.max_frequency_hz:g} Hz and "
                f"{self.min_velocity_m_per_s:g} to {self.max_velocity_m_per_s:g} m/s."
            )
        _on_grid(
            "max_frequency_hz",
            self.max_frequency_hz,
            "frequencies",
            self.min_frequency_hz,
            self.frequency_step_hz,
        )
        return self

    @property
    def frequencies_hz(self) -> np.ndarray:
        """The frequencies the model takes a curve's velocities at, Hz."""
        return _grid(self.min_frequency_hz, self.max_frequency_hz, self.frequency_step_hz)

    @property
    def band_needed_hz(self) -> tuple[float, float]:
        """The latest a curve may start and the earliest it may end, Hz."""
        margin_hz = RANGE_MARGIN_FRACTION * (self.max_frequency_hz - self.min_frequency_hz)
        return self.min_frequency_hz + margin_hz, self.max_frequency_hz - margin_hz

    @property
    def velocities_allowed_m_per_s(self) -> tuple[float, float]:
        """The slowest and fastest a curve may be at the model's frequencies, m/s."""
        margin_m_per_s = RANGE_MARGIN_FRACTION * (
            self.max_velocity_m_per_s - self.min_velocity_m_per_s
        )
        return (
            self.min_velocity_m_per_s - margin_m_per_s,
            self.max_velocity_m_per_s + margin_m_per_s,
        )


class Vocabulary(Model):
    """The words a Silex model writes, in its embedding's order, and the grammar it writes them
    in: at each step after START, the indices of the words it may not write there
    (`forbidden_indices`). A soil column reads WATER_TABLE and its depth, then each layer's
    [SOILi] and soil, [THICKNESSi] and thickness (m), [Ni] and coordination number, then END."""

    words: tuple[str, ...]
    forbidden_indices: tuple[tuple[int, ...], ...]

    @model_validator(mode="after")
    def _grammar(self) -> Self:
        if len(set(self.words)) != len(self.words):
            twice = sorted({word for word in self.words if self.words.count(word) > 1})
            raise ValueError(f"Words must be unique. Written twice: {twice}.")
        if missing := [word for word in (PAD, START, END, WATER_TABLE) if word not in self.words]:
            raise ValueError(f"A Silex vocabulary must hold these words. Missing: {missing}.")
        if outside := sorted(
            {i for step in self.forbidden_indices for i in step if not 0 <= i < len(self.words)}
        ):
            raise ValueError(
                f"Forbidden indices {outside} point to no word. The vocabulary has "
                f"{len(self.words)} words."
            )
        return self

    @property
    def indices(self) -> dict[str, int]:
        """Each word's index."""
        return {word: index for index, word in enumerate(self.words)}

    @property
    def sequence_length(self) -> int:
        """How many words its network's decoder takes and writes at once: START and a word a
        step of its grammar (what it is fed), or those words and a PAD (what it learns to write).
        A column's sentence is START and the latter (column_sentence)."""
        return len(self.forbidden_indices) + 1


# A soil column's sentence, the one statement of it, which a Silex model's training writes
# (silex) and its prediction reads (SilexModel.predict): WATER_TABLE <depth>, then each layer's
# [SOILi] <soil> [THICKNESSi] <m> [Ni] <N>, then END; START before it, PAD after it.
LAYER_WORD_COUNT = 6


def _number_word(value: float) -> str:
    """The word of `value` (a depth, a thickness, a coordination number): 2 decimals."""
    return f"{value:.2f}"


def _keywords(layer: int) -> tuple[str, str, str]:
    """The words before layer `layer`'s (1 the top's) soil, thickness and coordination number."""
    return f"[SOIL{layer}]", f"[THICKNESS{layer}]", f"[N{layer}]"


def generation_vocabulary(generation: Generation) -> Vocabulary:
    """The vocabulary of a model trained on `generation`'s columns, its words in the order its
    network's embedding is trained on: PAD, START, END and WATER_TABLE; each layer's keywords
    ([SOIL1]..., [THICKNESS1]..., [N1]...); every number a column may hold (its water table's
    depths, its thicknesses and its coordination numbers, by value); its soils. And its grammar,
    a column's sentence a layer at least: the words each step may not write."""
    layers = range(1, generation.max_layer_count + 1)
    depth_words = [_number_word(depth_m) for depth_m in generation.water_table_depths_m.tolist()]
    thickness_words = [
        _number_word(thickness_m) for thickness_m in generation.thicknesses_m.tolist()
    ]
    number_words = [_number_word(number) for number in generation.coordination_numbers]
    soil_words = [soil.value for soil in generation.soils]
    words = (
        PAD,
        START,
        END,
        WATER_TABLE,
        *(_keywords(layer)[0] for layer in layers),
        *(_keywords(layer)[1] for layer in layers),
        *(_keywords(layer)[2] for layer in layers),
        *sorted({*depth_words, *thickness_words, *number_words}, key=float),
        *soil_words,
    )
    allowed: list[list[str]] = [[WATER_TABLE], depth_words]
    for layer in layers:
        soil, thickness, number = _keywords(layer)
        allowed += [
            [soil] if layer == 1 else [soil, END],
            soil_words,
            [thickness],
            thickness_words,
            [number],
            number_words,
        ]
    allowed.append([END])
    return Vocabulary(
        words=words,
        forbidden_indices=tuple(
            tuple(index for index, word in enumerate(words) if word not in set(step))
            for step in allowed
        ),
    )


def column_sentence(column: PetroModel, vocabulary: Vocabulary) -> tuple[int, ...]:
    """Soil column `column`'s sentence, its words' indices in `vocabulary`, as column_sentences
    writes it. ValueError as there (the column, column 0)."""
    sentences = column_sentences(
        np.array([column.water_table_depth_m]),
        np.array([[soil_name(soil) for soil in column.soils]]),
        column.thicknesses_m[np.newaxis],
        column.coordination_numbers[np.newaxis],
        vocabulary,
    )
    return tuple(sentences[0].tolist())


def column_sentences(
    water_table_depths_m: np.ndarray,
    soil_names: np.ndarray,
    thicknesses_m: np.ndarray,
    coordination_numbers: np.ndarray,
    vocabulary: Vocabulary,
) -> np.ndarray:
    """Soil columns' sentences, a row each, their words' indices in `vocabulary`: START,
    WATER_TABLE and its depth, each layer's [SOILi] and soil, [THICKNESSi] and thickness (m), [Ni]
    and coordination number, END, then PAD to the network's sequence and START
    (vocabulary.sequence_length + 1). The columns as their water tables' depths (m; columns) and
    their layers' soils' names (soil_name's), thicknesses (m) and coordination numbers (columns,
    layers), a column's layers past its last NaN thick (their soils and numbers not read): a
    training set's at once, or one column (column_sentence). ValueError naming the first column
    the vocabulary cannot write: a word it does not write where it stands (a soil, a thickness or
    a depth off its grids; named), more layers than its most, or a layer after one NaN thick."""
    held = ~np.isnan(thicknesses_m)
    if (gapped := np.flatnonzero((held[:, 1:] & ~held[:, :-1]).any(axis=1))).size:
        raise ValueError(
            f"Column {gapped[0]} has a layer after one with NaN thickness. A column's layers must "
            "follow with no gap."
        )
    layer_counts = held.sum(axis=1)
    steps = vocabulary.forbidden_indices
    most = (len(steps) - 3) // LAYER_WORD_COUNT
    if (deep := np.flatnonzero(layer_counts > most)).size:
        raise ValueError(
            f"Column {deep[0]} has {layer_counts[deep[0]]} layers. The vocabulary writes {most} at "
            "most."
        )
    # Each word said, by its index among the vocabulary's words, then those it does not write.
    words = list(vocabulary.words)
    indices = vocabulary.indices

    def word_indices(said: np.ndarray) -> np.ndarray:
        unique, inverse = np.unique(said, return_inverse=True)
        for word in unique.tolist():
            if word not in indices:
                indices[word] = len(words)
                words.append(word)
        return np.array([indices[word] for word in unique.tolist()], dtype=np.int32)[inverse]

    def number_indices(values: np.ndarray) -> np.ndarray:
        unique, inverse = np.unique(values, return_inverse=True)
        return word_indices(np.array([_number_word(value) for value in unique.tolist()]))[inverse]

    rows = np.full((layer_counts.size, len(steps) + 1), indices[PAD], dtype=np.int32)
    rows[:, 0] = indices[WATER_TABLE]
    rows[:, 1] = number_indices(water_table_depths_m)
    for layer in range(int(layer_counts.max(initial=0))):
        here = held[:, layer]
        first = 2 + LAYER_WORD_COUNT * layer
        soil_keyword, thickness_keyword, number_keyword = word_indices(
            np.array(_keywords(layer + 1))
        )
        rows[here, first] = soil_keyword
        rows[here, first + 1] = word_indices(soil_names[here, layer])
        rows[here, first + 2] = thickness_keyword
        rows[here, first + 3] = number_indices(thicknesses_m[here, layer])
        rows[here, first + 4] = number_keyword
        rows[here, first + 5] = number_indices(coordination_numbers[here, layer])
    ends = 2 + LAYER_WORD_COUNT * layer_counts
    rows[np.arange(layer_counts.size), ends] = indices[END]
    # The grammar: each step's words, a word the vocabulary does not write at none.
    allowed = np.zeros((len(steps), len(words)), dtype=bool)
    allowed[:, : len(vocabulary.words)] = True
    for step, forbidden in enumerate(steps):
        allowed[step, list(forbidden)] = False
    said = np.arange(len(steps)) <= ends[:, np.newaxis]
    wrong = said & ~allowed[np.arange(len(steps)), rows[:, : len(steps)]]
    if wrong.any():
        column, step = np.argwhere(wrong)[0]
        sentence = " ".join(words[index] for index in rows[column, : ends[column] + 1])
        raise ValueError(
            f"The vocabulary cannot write {words[rows[column, step]]} as word {step + 1} of column "
            f"{column}'s sentence: {sentence}"
        )
    return np.concatenate([np.full((layer_counts.size, 1), indices[START], np.int32), rows], 1)


def sentence_column(
    sentence: Sequence[int], vocabulary: Vocabulary, generation: Generation, position: Coordinate
) -> PetroModel:
    """The soil column under `position` that `sentence` says, its words' indices in `vocabulary`
    (column_sentence's, or those a network decodes; START, and what follows END, left out): its
    soils, their thicknesses (m) and coordination numbers and its water table's depth (m), each
    layer `generation`'s non-slipping fraction, over its substratum. ValueError when it is no
    soil column's sentence."""
    words = [vocabulary.words[index] for index in sentence]
    said = words[1:] if words[:1] == [START] else words
    said = said[: said.index(END)] if END in said else []
    layers = [
        said[start : start + LAYER_WORD_COUNT] for start in range(2, len(said), LAYER_WORD_COUNT)
    ]
    in_order = (
        said[:1] == [WATER_TABLE]
        and len(layers) > 0
        and len(said) == 2 + LAYER_WORD_COUNT * len(layers)
        and all(
            tuple(layer[0::2]) == _keywords(number) for number, layer in enumerate(layers, start=1)
        )
    )
    try:
        if not in_order:
            raise ValueError("The sentence's words are out of order.")
        # A word of the wrong kind in its place (a soil for a number) does not read either.
        return PetroModel(
            thicknesses_m=np.array([float(layer[3]) for layer in layers]),
            soils=tuple(SoilType(layer[1]) for layer in layers),
            coordination_numbers=np.array([float(layer[5]) for layer in layers]),
            non_slipping_fractions=np.full(len(layers), generation.non_slipping_fraction),
            water_table_depth_m=float(said[1]),
            substratum=generation.substratum,
            position=position,
        )
    except ValueError as error:
        raise ValueError(f"This sentence is not a soil column: {' '.join(words)}") from error


def scaled_velocities(card: SilexCard, velocities_m_per_s: np.ndarray) -> np.ndarray:
    """A curve's velocities (m/s, at `card`'s frequencies) as the network of `card` takes them:
    from its min_velocity_m_per_s to its max_velocity_m_per_s as 0 to 1."""
    return (velocities_m_per_s - card.min_velocity_m_per_s) / (
        card.max_velocity_m_per_s - card.min_velocity_m_per_s
    )
