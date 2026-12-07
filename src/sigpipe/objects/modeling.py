"""What the generators of records are given and give back: what a shot holds (ShotContent, each
mode's excitation a ModeExcitation), and its truth (ShotTruth); what a record holds (Quantity)."""

from typing import Literal, Self

from pydantic import NonNegativeFloat, NonNegativeInt, PositiveFloat, model_validator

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
