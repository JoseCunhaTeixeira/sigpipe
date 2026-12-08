"""What the generators of records are given and give back: what a shot holds (ShotContent, each
mode's excitation a ModeExcitation), and its truth (ShotTruth); the ground's motion a record holds
(MotionQuantity); the noise field around a line (PassiveField); SPECFEM2D's settings for the
full-wave shots (Specfem2D)."""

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
type MotionQuantity = Literal["displacement", "velocity", "acceleration"]
ORDER: dict[MotionQuantity, int] = {"displacement": 0, "velocity": 1, "acceleration": 2}


class ModeExcitation(Model):
    """One mode excited over a band: `strength` times what a vertical force at the surface excites
    of it (1: the physics alone; algorithms.forward.waveform.modal.modes) between `min_frequency_hz`
    and `max_frequency_hz` (Hz), the wavelet's Gaussian edges outside them; a mode's excitations add
    up."""

    mode: NonNegativeInt
    strength: NonNegativeFloat
    min_frequency_hz: PositiveFloat
    max_frequency_hz: PositiveFloat

    @model_validator(mode="after")
    def _band(self) -> Self:
        if not self.min_frequency_hz < self.max_frequency_hz:
            raise ValueError(
                "An excitation's band must be min_frequency_hz < max_frequency_hz, got "
                f"{self.min_frequency_hz} to {self.max_frequency_hz} Hz"
            )
        return self


class ShotContent(Model):
    """What a shot holds.

    - mode_excitations: the modes excited (ModeExcitation), each its strength times what the
      shot's force excites of it. The wavelet's band shapes them all, so a mode excited over every
      frequency spans the wavelet's own band, tilted by what the ground excites.
    - direct_p_wave, head_waves, reflections, air_wave: the strength of each such arrival,
      relative to the peak of the mode 0 part over the gather (0: none).
    - quality_factor: the waves' quality factor, the same at every frequency (Kjartansson's model:
      see algorithms.forward.waveform.modal.modes.attenuated_velocities_m_per_s)."""

    mode_excitations: tuple[ModeExcitation, ...] = (
        ModeExcitation(mode=0, strength=1.0, min_frequency_hz=1.0, max_frequency_hz=120.0),
    )
    direct_p_wave: NonNegativeFloat = 0.0
    head_waves: NonNegativeFloat = 0.0
    reflections: NonNegativeFloat = 0.0
    air_wave: NonNegativeFloat = 0.0
    quality_factor: PositiveFloat = 30.0


class ShotTruth(Model):
    """A shot's truth, receivers first and times (s) within its record, all read-only.

    - surface_window_s: (receivers, 2), the start and end between which a trace holds 99 % of its
      surface-wave energy (0.5 % before, 0.5 % after), measured; NaN on a trace that holds none.
    - arrival_times_s: the time at each receiver, (receivers,), of each arrival the record holds,
      the wavelet's time zero (a band's onset, a zero-phase wavelet's peak; its strength in the
      shot's content above 0): "direct_p", for each interface k from the top (1: under the top
      layer) "head_p_<k>" and "head_s_<k>" (NaN before their critical distance, and everywhere
      where a layer above is as fast as the refractor) and "reflection_<k>", and "air".
    - surface: the surface waves (receivers, samples), the modes only.
    - body: every body wave and the air wave (receivers, samples).

    The shot's traces are surface + body."""

    surface_window_s: Array
    arrival_times_s: dict[str, Array]
    surface: Array
    body: Array

    @model_validator(mode="after")
    def _read_only(self) -> Self:
        for array in (
            self.surface_window_s,
            self.surface,
            self.body,
            *self.arrival_times_s.values(),
        ):
            array.setflags(write=False)
        return self


class PassiveField(Model):
    """Distant noise sources around a line: `source_count` of them, each from `min_distance_m` to
    `max_distance_m` (m) from the line's middle, from directions spread over
    `azimuth_spread_degrees` (360: from every direction; 30: from one side) around
    `azimuth_degrees` (the main direction, counterclockwise from the line's direction: 0 beyond
    its end, 180 beyond its start), each emitting noise of its own spectrum from `min_frequency_hz`
    to `max_frequency_hz` (Hz; within the modes' grid, which the passive records check). A straight
    line of receivers measures a wave arriving at θ from its axis at c / cos θ, so the
    correlations show mode 0 itself only where the field covers the axis (a spread of 180° or
    more, or a main direction within half the spread of 0° or 180°): noise from beside the line
    shows its apparent velocity."""

    source_count: PositiveInt = 30
    min_distance_m: NonNegativeFloat = 80.0
    max_distance_m: FiniteFloat = 150.0
    azimuth_spread_degrees: Annotated[float, Field(ge=0, le=360)] = 360.0
    azimuth_degrees: FiniteFloat = 0.0
    min_frequency_hz: PositiveFloat = 5.0
    max_frequency_hz: PositiveFloat = 50.0

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if not self.min_distance_m <= self.max_distance_m:
            raise ValueError(
                "A passive field's distances must be min_distance_m <= max_distance_m, got "
                f"{self.min_distance_m} and {self.max_distance_m}"
            )
        if not self.min_frequency_hz < self.max_frequency_hz:
            raise ValueError(
                "A passive field's band must be min_frequency_hz < max_frequency_hz, got "
                f"{self.min_frequency_hz} and {self.max_frequency_hz}"
            )
        return self


# SPECFEM2D's settings' defaults: the standard linear solids of a viscoelastic run, the points per
# S wavelength its elements hold at the wavelet's top frequency, the absorbing layers' thickness
# in the mesh's coarsest elements and their most stretching.
STANDARD_LINEAR_SOLID_COUNT = 3
POINTS_PER_WAVELENGTH = 5.0
PML_ELEMENT_COUNT = 4
MAX_PML_STRETCHING = 5.0

# A Par_file entry passed through to SPECFEM2D: its name and its value (true and false as
# Fortran's).
type ParFileEntry = tuple[str, str | int | float | bool]


class Specfem2D(Model):
    """SPECFEM2D's settings for a line's full-wave shots (algorithms.forward.waveform.fullwave):

    - geometry: plane strain (each shot's section meshed whole, a line source across it, its
      records turned into a point source's), or axisymmetric (each side of a shot meshed from its
      own ground and spun round the shot: exact for flat layers, a shape drawn off the shot a ring
      round it, each side blind to the other's);
    - absorbing_boundary: the sides and bottom by C-PML, or in plane strain by Stacey's condition
      (the PML's elements plain ones);
    - attenuation: viscoelastic, the shear quality factor the line's and the bulk one
      bulk_quality_factor (None: the line's too), by standard_linear_solid_count standard linear
      solids (1 to 5); else elastic, and bulk_quality_factor refused;
    - source_type: a vertical force at the shot, or in plane strain a horizontal one or an
      explosion;
    - points_per_wavelength: the element size, these GLL points for each S wavelength at the
      wavelet's top frequency;
    - time_step_s (s): the mesh's stable one (None), or this, cut to a whole fraction of the
      record's sample interval; refused above the mesh's stable one;
    - pml_element_count, max_pml_stretching, pml_damping: the absorbing layers, this many of the
      mesh's coarsest elements thick (a margin of plain ones under Stacey's condition), stretched
      up to max_pml_stretching, damped this many times less than SPECFEM2D damps them (None: the
      ground's fastest P wave over its slowest S wave, 2 at least);
    - par_file_entries: any other entry of SPECFEM2D's Par_file, (name, value) each, passed
      through as given; one given twice is refused here, one the runs write themselves where a run
      is prepared (algorithms.forward.waveform.fullwave.runs.check_par_file_entries).

    A CUDA build of SPECFEM2D runs only the plane-strain runs with Stacey's condition on its GPU
    (absorbing_boundary "stacey"): SPECFEM2D runs no axisymmetric run and no C-PML on a GPU, so
    these, the default C-PML's too, run on the CPU (the runs warn of them)."""

    geometry: Literal["plane_strain", "axisymmetric"] = "plane_strain"
    absorbing_boundary: Literal["c-pml", "stacey"] = "c-pml"
    attenuation: bool = True
    bulk_quality_factor: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = None
    standard_linear_solid_count: int = Field(default=STANDARD_LINEAR_SOLID_COUNT, ge=1, le=5)
    source_type: Literal["vertical", "horizontal", "explosion"] = "vertical"
    points_per_wavelength: float = Field(default=POINTS_PER_WAVELENGTH, gt=0, allow_inf_nan=False)
    time_step_s: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = None
    pml_element_count: int = Field(default=PML_ELEMENT_COUNT, ge=1)
    max_pml_stretching: float = Field(default=MAX_PML_STRETCHING, ge=1, allow_inf_nan=False)
    pml_damping: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = None
    par_file_entries: tuple[ParFileEntry, ...] = ()

    @model_validator(mode="after")
    def _meaningful(self) -> Self:
        if self.geometry == "axisymmetric" and self.source_type != "vertical":
            raise ValueError(
                f"source_type: an axisymmetric run takes a vertical force, not a {self.source_type}"
                " source (a horizontal force is not the same all round the axis; SPECFEM2D runs"
                " no explosion there)"
            )
        if self.geometry == "axisymmetric" and self.absorbing_boundary == "stacey":
            raise ValueError(
                "absorbing_boundary: SPECFEM2D has no Stacey condition in an axisymmetric run;"
                " c-pml"
            )
        if self.bulk_quality_factor is not None and not self.attenuation:
            raise ValueError(
                "bulk_quality_factor is the attenuation's: a run without attenuation takes none"
            )
        names = [name for name, _ in self.par_file_entries]
        for name in names:
            if names.count(name) > 1:
                raise ValueError(f"par_file_entries: {name} is given twice")
        return self
