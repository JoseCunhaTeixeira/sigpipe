"""What the generators of records are given and give back: what a shot holds (ShotContent, each
mode's excitation a ModeExcitation), and its truth (ShotTruth); what a record holds (Quantity); the noise field around a line (PassiveField)."""

from typing import Annotated, Literal, Self

from pydantic import (
    Field,
    FiniteFloat,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

from sigpipe.objects.model import Array, Model

# What a record holds: the ground's displacement, or its first or second derivative in time.
type Quantity = Literal["displacement", "velocity", "acceleration"]
ORDER: dict[Quantity, int] = {"displacement": 0, "velocity": 1, "acceleration": 2}


class ModeExcitation(Model):
    """One mode excited over a band: `strength` between `min_frequency` and `max_frequency` (Hz),
    the wavelet's Gaussian edges outside them; a mode's excitations add up."""

    mode: NonNegativeInt
    strength: NonNegativeFloat
    min_frequency: PositiveFloat
    max_frequency: PositiveFloat

    @model_validator(mode="after")
    def _band(self) -> Self:
        if not self.min_frequency < self.max_frequency:
            raise ValueError(
                "An excitation's band must be min_frequency < max_frequency, got "
                f"{self.min_frequency} to {self.max_frequency} Hz"
            )
        return self


class ShotContent(Model):
    """What a shot holds.

    - mode_excitations: the modes excited (ModeExcitation). The wavelet's band shapes them all, so
      a mode excited over every frequency is the wavelet's own band.
    - direct_p_wave, head_waves, reflections, air_wave: the strength of each such arrival,
      relative to the peak of the mode 0 part over the gather (0: none).
    - quality_factor: the waves' quality factor, the same at every frequency (Kjartansson's model:
      see algorithms.forward.modal.attenuated_velocities)."""

    mode_excitations: tuple[ModeExcitation, ...] = (
        ModeExcitation(mode=0, strength=1.0, min_frequency=1.0, max_frequency=120.0),
    )
    direct_p_wave: NonNegativeFloat = 0.0
    head_waves: NonNegativeFloat = 0.0
    reflections: NonNegativeFloat = 0.0
    air_wave: NonNegativeFloat = 0.0
    quality_factor: PositiveFloat = 30.0


class ShotTruth(Model):
    """A shot's truth, receivers first and times (s) within its record, all read-only.

    - surface_window: (receivers, 2), the start and end between which a trace holds 99 % of its
      surface-wave energy (0.5 % before, 0.5 % after), measured; NaN on a trace that holds none.
    - arrivals: the time at each receiver, (receivers,), of each arrival the record holds, the
      wavelet's time zero (a band's onset, a zero-phase wavelet's peak; its strength in the
      shot's content above 0): "direct_p", for each interface k from the top (1: under the top
      layer) "head_p_<k>" and "head_s_<k>" (NaN before their critical distance, and everywhere
      where a layer above is as fast as the refractor) and "reflection_<k>", and "air".
    - surface: the surface waves (receivers, samples), the modes only.
    - body: every body wave and the air wave (receivers, samples).

    The shot's traces are surface + body."""

    surface_window: Array
    arrivals: dict[str, Array]
    surface: Array
    body: Array

    @model_validator(mode="after")
    def _read_only(self) -> Self:
        for array in (self.surface_window, self.surface, self.body, *self.arrivals.values()):
            array.setflags(write=False)
        return self


class PassiveField(Model):
    """Distant noise sources around a line: `source_count` of them, each from `min_distance` to
    `max_distance` (m) from the line's middle, from directions spread over
    `azimuth_spread_degrees` (360: from every direction; 30: from one side) around
    `azimuth_degrees` (the main direction, counterclockwise from the line's direction: 0 beyond
    its end, 180 beyond its start), each emitting noise of its own spectrum from `min_frequency`
    to `max_frequency` (Hz; within the modes' grid, which the passive records check). A straight
    line of receivers measures a wave arriving at θ from its axis at c / cos θ, so the
    correlations show mode 0 itself only where the field covers the axis (a spread of 180° or
    more, or a main direction within half the spread of 0° or 180°): noise from beside the line
    shows its apparent velocity."""

    source_count: PositiveInt = 30
    min_distance: NonNegativeFloat = 80.0
    max_distance: FiniteFloat = 150.0
    azimuth_spread_degrees: Annotated[float, Field(ge=0, le=360)] = 360.0
    azimuth_degrees: FiniteFloat = 0.0
    min_frequency: PositiveFloat = 5.0
    max_frequency: PositiveFloat = 50.0

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if not self.min_distance <= self.max_distance:
            raise ValueError(
                "A passive field's distances must be min_distance <= max_distance, got "
                f"{self.min_distance} and {self.max_distance}"
            )
        if not self.min_frequency < self.max_frequency:
            raise ValueError(
                "A passive field's band must be min_frequency < max_frequency, got "
                f"{self.min_frequency} and {self.max_frequency}"
            )
        return self
