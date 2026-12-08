"""What SPECFEM2D's full-wave shots are given: the ground's motion a record holds (MotionQuantity)
and SPECFEM2D's settings (Specfem2D). SPECFEM2D is sigpipe's one waveform forward model, active
shots only."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from sigpipe.objects.model import Model

# What a record holds: the ground's displacement, or its first or second derivative in time.
type MotionQuantity = Literal["displacement", "velocity", "acceleration"]
ORDER: dict[MotionQuantity, int] = {"displacement": 0, "velocity": 1, "acceleration": 2}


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

    - geometry: plane strain (each shot's section meshed whole, a line source across it: a force
      per metre, its records a line source's), or axisymmetric (a ground the same all along, meshed
      once and spun round the shot, a point source on the axis: exact for flat layers; a ground
      that changes along the line is refused, it is run in plane strain);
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
