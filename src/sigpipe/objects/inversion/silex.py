"""What a Silex model holds besides its network (algorithms.inversion.dispersion.petro.silex's SilexModel):
how its training columns were drawn and their curves computed (Generation), what it was trained
on (SilexCard) and the words it writes (Vocabulary)."""

from typing import Literal, Self

import numpy as np
from pydantic import Field, NonNegativeFloat, PositiveFloat, PositiveInt, model_validator

from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.grounds.petro_model import SoilType
from sigpipe.objects.grounds.rock_physics import RockPhysics
from sigpipe.objects.grounds.velocity_model import VelocityModel
from sigpipe.objects.model import Model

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

# silex's substratum: 5 m at a Vs of 1_000 m/s over a half-space at 2_000 m/s (not drawn). Under
# every soil column, it stands nowhere: at the origin, the column it lies under placing it.
SUBSTRATUM = VelocityModel(
    thicknesses_m=np.array([5.0, 0.0]),
    shear_velocities_m_per_s=np.array([1_000.0, 2_000.0]),
    compressional_velocities_m_per_s=np.array([2_000.0, 4_000.0]),
    densities_kg_per_m3=np.array([2_000.0, 2_500.0]),
    position=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
)


def _steps(start: float, stop: float, step: float) -> np.ndarray:
    """From `start` to `stop` by `step`, both included, as silex draws them."""
    return np.arange(start, stop + step, step)


def _step_count(start: float, stop: float, step: float) -> int:
    """How many steps of `step` lie from `start` to `stop`, both included; ValueError when they
    are not whole steps apart."""
    count = (stop - start) / step
    if abs(count - round(count)) > 1e-9 * max(1.0, count):
        raise ValueError(f"{start:g} to {stop:g} by {step:g}: not whole steps")
    return round(count) + 1


class Generation(Model):
    """How a Silex model's training columns are drawn, and their curves computed. `model_count`
    columns of 1 to `max_layer_count` layers (as many with `layer_count_weights`' odds), each
    layer a soil of `soils` (never the one above it), a thickness of `thicknesses_m` (m), a
    coordination number of `coordination_numbers` and `non_slipping_fraction` of its grains'
    contacts not slipping (the site's grains, given by whoever draws them), its soils reaching
    `max_depth_m` (m) over `substratum`, its water table one of `water_table_depths_m` (m) down. A
    column's curve: its fundamental Rayleigh mode's phase velocities at `frequencies_hz` (Hz), with
    `rock_physics`, the column sampled every `depth_step_m` (m), or finer while a frequency is not
    resolved, down to `min_depth_step_m`."""

    model_count: PositiveInt
    soils: tuple[SoilType, ...] = (SoilType.CLAY, SoilType.LOAM, SoilType.SILT, SoilType.SAND)
    max_layer_count: PositiveInt = 4
    layer_count_weights: tuple[NonNegativeFloat, ...] = (0.01, 0.05, 0.25, 0.69)
    min_thickness_m: PositiveFloat = 0.5
    thickness_step_m: PositiveFloat = 0.5
    max_depth_m: PositiveFloat = 20.0
    min_water_table_depth_m: NonNegativeFloat = 1.0
    max_water_table_depth_m: NonNegativeFloat = 10.0
    water_table_depth_step_m: PositiveFloat = 1.0
    coordination_numbers: tuple[PositiveInt, ...]
    non_slipping_fraction: float = Field(ge=0, le=1)
    depth_step_m: PositiveFloat = 0.1
    min_depth_step_m: PositiveFloat = 0.001
    substratum: VelocityModel = SUBSTRATUM
    min_frequency_hz: PositiveFloat = 5.0
    max_frequency_hz: PositiveFloat = 100.0
    frequency_step_hz: PositiveFloat = 1.0
    rock_physics: RockPhysics = RockPhysics()

    @model_validator(mode="after")
    def _draws(self) -> Self:
        if len(self.layer_count_weights) != self.max_layer_count or not any(
            self.layer_count_weights
        ):
            raise ValueError(
                f"one weight a layer count (1 to {self.max_layer_count}), not all 0, got "
                f"{self.layer_count_weights}"
            )
        if not (self.soils and self.coordination_numbers):
            raise ValueError("a soil and a coordination number to draw at least")
        for name, low, high in (
            ("thicknesses", self.min_thickness_m, self.max_depth_m),
            ("water table depths", self.min_water_table_depth_m, self.max_water_table_depth_m),
            ("frequencies", self.min_frequency_hz, self.max_frequency_hz),
            ("depth steps", self.min_depth_step_m, self.depth_step_m),
        ):
            if high < low:
                raise ValueError(f"the {name} run from {low:g} up, not to {high:g}")
        _step_count(self.min_frequency_hz, self.max_frequency_hz, self.frequency_step_hz)
        return self

    @property
    def thicknesses_m(self) -> np.ndarray:
        """The thicknesses a layer may have, m."""
        return _steps(self.min_thickness_m, self.max_depth_m, self.thickness_step_m)

    @property
    def water_table_depths_m(self) -> np.ndarray:
        """The depths the water table may lie at, m."""
        return _steps(
            self.min_water_table_depth_m,
            self.max_water_table_depth_m,
            self.water_table_depth_step_m,
        )

    @property
    def frequencies_hz(self) -> np.ndarray:
        """The frequencies of a column's curve, Hz."""
        count = _step_count(self.min_frequency_hz, self.max_frequency_hz, self.frequency_step_hz)
        return self.min_frequency_hz + self.frequency_step_hz * np.arange(count)


class SilexCard(Model):
    """What Silex model `name` was trained on: a curve's velocities at `frequencies_hz` (Hz,
    `min_frequency_hz` to `max_frequency_hz` by `frequency_step_hz`), scaled from
    `min_velocity_m_per_s` to `max_velocity_m_per_s` (m/s) as 0 to 1, the soil columns of
    `generation` giving them; where its generation's settings come from when they are not the
    training's own, `generation_note`."""

    name: str = Field(min_length=1)
    min_frequency_hz: PositiveFloat
    max_frequency_hz: PositiveFloat
    frequency_step_hz: PositiveFloat
    min_velocity_m_per_s: PositiveFloat
    max_velocity_m_per_s: PositiveFloat
    generation: Generation
    generation_note: str | None = None

    @model_validator(mode="after")
    def _ranges(self) -> Self:
        if not (
            self.min_frequency_hz < self.max_frequency_hz
            and self.min_velocity_m_per_s < self.max_velocity_m_per_s
        ):
            raise ValueError(
                f"a band and velocities of some width, got {self.min_frequency_hz:g} to "
                f"{self.max_frequency_hz:g} Hz, {self.min_velocity_m_per_s:g} to "
                f"{self.max_velocity_m_per_s:g} m/s"
            )
        _step_count(self.min_frequency_hz, self.max_frequency_hz, self.frequency_step_hz)
        return self

    @property
    def frequencies_hz(self) -> np.ndarray:
        """The frequencies the model takes a curve's velocities at, Hz."""
        count = _step_count(self.min_frequency_hz, self.max_frequency_hz, self.frequency_step_hz)
        return self.min_frequency_hz + self.frequency_step_hz * np.arange(count)

    @property
    def band_needed(self) -> tuple[float, float]:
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
            raise ValueError(f"words written twice: {twice}")
        if missing := [word for word in (PAD, START, END, WATER_TABLE) if word not in self.words]:
            raise ValueError(f"no word {missing}: a Silex vocabulary holds them")
        if outside := sorted(
            {i for step in self.forbidden_indices for i in step if not 0 <= i < len(self.words)}
        ):
            raise ValueError(f"no word at forbidden indices {outside} of {len(self.words)}")
        return self

    @property
    def indices(self) -> dict[str, int]:
        """Each word's index."""
        return {word: index for index, word in enumerate(self.words)}
