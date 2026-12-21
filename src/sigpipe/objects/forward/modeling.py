"""What SPECFEM2D's full-wave shots are given: the ground's motion a record holds (MotionQuantity)
and SPECFEM2D's settings (Specfem2D), and its programs as found (Programs: by
algorithms.forward.waveform.fullwave.programs' find_programs). SPECFEM2D is sigpipe's one waveform
forward model, active shots only."""

import os
import sys
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator

from sigpipe.objects.model import Finite, Model, NonNegative, Positive
from sigpipe.objects.records.stream import MotionQuantity

# Each motion a record holds (MotionQuantity), its order of derivative in time of the ground's
# displacement.
TIME_DERIVATIVE_ORDERS: dict[MotionQuantity, int] = {
    "displacement": 0,
    "velocity": 1,
    "acceleration": 2,
}
# A shot's source: a vertical force, a horizontal one (along the profile) or an explosion.
type SourceType = Literal["vertical", "horizontal", "explosion"]
# The signs (vertical, horizontal) of the motion across a shot of each SourceType from its mirror's,
# on a ground the same all along: a vertical force's or an explosion's waves keep their vertical
# motion and turn their horizontal one over; a horizontal force's turn their vertical motion over
# and keep their horizontal one.
MIRROR_SIGNS: dict[SourceType, tuple[float, float]] = {
    "vertical": (1.0, -1.0),
    "horizontal": (-1.0, 1.0),
    "explosion": (1.0, -1.0),
}
# How a run's edges absorb its waves: C-PML layers, Stacey's condition on its edges, or not at all
# (its edges free).
type AbsorbingBoundary = Literal["c-pml", "stacey", "none"]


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
# How a shot's mesh follows the ground's boundaries (algorithms.forward.waveform.fullwave.mesh):
# free-form, made by Gmsh, or in rows, straight columns and rows along the boundaries.
type Meshing = Literal["free", "rows"]


class Specfem2D(Model):
    """SPECFEM2D's settings for a profile's full-wave shots (algorithms.forward.waveform.fullwave):

    - geometry, required: plane strain (each shot's section meshed whole, a line source across it:
      a force per metre, its records a line source's), or axisymmetric (a ground the same all
      along, meshed once and spun round the shot, a point source on the axis: exact for flat
      layers; a ground that changes along the profile is refused, it is run in plane strain);
    - source_type, required: a vertical force at the shot, or in plane strain a horizontal one or
      an explosion;
    - absorbing_boundary: the sides and bottom absorbing by C-PML, a layer past them, or in plane
      strain by Stacey's condition on them, or free ("none": no condition, the waves reflecting off
      the domain's sides and bottom); without C-PML, the domain ends where its layer would begin;
    - bulk_quality_factor, standard_linear_solid_count: how the profile's attenuation is modeled, by
      standard_linear_solid_count standard linear solids (1 to 5), the bulk quality factor
      bulk_quality_factor (None: the profile's too). The profile's quality factor, the shear one of
      every layer, is the profile's (a profile without one is elastic, and takes no bulk one);
    - points_per_wavelength: the element size, these GLL points for each S wavelength at the
      wavelet's top frequency;
    - meshing: how the mesh follows the ground's boundaries: free-form (Gmsh's quadrilaterals, any
      boundary: a drawn shape, a circle), or, in plane strain only, in rows (straight columns, rows
      along the boundaries, which must each run across the ground: layers, faults, channels, a
      section's columns), most often several times cheaper to run;
    - time_step_s (s): the mesh's stable one (None), or this, cut to a whole fraction of the
      record's sample interval; refused above the mesh's stable one;
    - pml_element_count, max_pml_stretching, pml_damping: C-PML's layers, this many of the
      mesh's coarsest elements thick (Stacey's condition and free edges take none), stretched
      up to max_pml_stretching, damped this many times less than SPECFEM2D damps them (None: the
      ground's fastest P wave over its slowest S wave, 2 at least);
    - par_file_entries: any other entry of SPECFEM2D's Par_file, (name, value) each, passed
      through as given; one given twice is refused here, one the runs write themselves where a run
      is prepared (algorithms.forward.waveform.fullwave.runs.check_par_file_entries).

    A CUDA build of SPECFEM2D runs only the plane-strain runs without C-PML on its GPU
    (absorbing_boundary "stacey" or "none"): SPECFEM2D runs no axisymmetric run and no C-PML on a
    GPU, so these, the default C-PML's too, run on the CPU (the runs warn of them)."""

    geometry: Literal["plane_strain", "axisymmetric"]
    source_type: SourceType
    absorbing_boundary: AbsorbingBoundary = "c-pml"
    bulk_quality_factor: Positive | None = None
    standard_linear_solid_count: int = Field(default=STANDARD_LINEAR_SOLID_COUNT, ge=1, le=5)
    points_per_wavelength: Positive = POINTS_PER_WAVELENGTH
    meshing: Meshing = "free"
    time_step_s: Positive | None = None
    pml_element_count: int = Field(default=PML_ELEMENT_COUNT, ge=1)
    max_pml_stretching: Finite = Field(default=MAX_PML_STRETCHING, ge=1)
    pml_damping: Positive | None = None
    par_file_entries: tuple[ParFileEntry, ...] = ()

    @model_validator(mode="after")
    def _meaningful(self) -> Self:
        if self.geometry == "axisymmetric" and self.source_type != "vertical":
            raise ValueError(
                "source_type: an axisymmetric run takes only a vertical force, not a "
                f"{self.source_type} source. Set source_type to vertical."
            )
        if self.geometry == "axisymmetric" and self.absorbing_boundary == "stacey":
            raise ValueError(
                "absorbing_boundary: SPECFEM2D has no Stacey condition in an axisymmetric run. "
                "Use c-pml."
            )
        if self.geometry == "axisymmetric" and self.meshing == "rows":
            raise ValueError(
                "meshing: an axisymmetric run is meshed free-form. In rows, the source's narrow "
                "column would run down the axis into the bottom C-PML, which is unstable in "
                "SPECFEM2D's axisymmetric runs."
            )
        names = [name for name, _ in self.par_file_entries]
        for name in names:
            if names.count(name) > 1:
                raise ValueError(f"par_file_entries: {name} is given twice")
        return self


# The images the install command builds SPECFEM2D's programs in: CUDA_IMAGE built for NVIDIA's
# GPUs, else IMAGE.
IMAGE = "sigpipe-specfem2d:8.1.0"


CUDA_IMAGE = f"{IMAGE}-cuda"
# How Open MPI's mpirun launches a run's processes: unbound (bound, every run on a machine would
# share its first cores) and as many as asked, past the machine's cores too.
MPIRUN = ("mpirun", "--bind-to", "none", "--oversubscribe")
# What Open MPI's runs are told: to run as root (a container's, a notebook's: Open MPI refuses
# root otherwise), and to read the machine's layout, which mpirun hands each process in XML, with
# hwloc's own parser: libxml2 2.9's (Debian's, Ubuntu's) divides by zero as it starts, which
# SPECFEM2D's programs trap, stopping at MPI_Init.
MPI_ENVIRONMENT = {
    "OMPI_ALLOW_RUN_AS_ROOT": "1",
    "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1",
    "HWLOC_LIBXML": "0",
}
# The shared memory an image's container gives Open MPI's processes (Docker's 64 MB by default).
MPI_SHARED_MEMORY = "1g"


type ProgramsSource = Literal["variable", "installed", "path", "image"]


class Programs(Model):
    """SPECFEM2D's programs as found (find_programs): where (`source`: the folder SIGPIPE_SPECFEM2D
    names, the install command's, the PATH's, or the image), their `folder` (None in the image),
    the release (`version`, as v8.1.0) and the `commit` they were built from (None where
    unknown), whether they are built for NVIDIA's GPUs (`cuda`) and with Open MPI (`mpi`: a run
    then shares the cores it is given, split over that many processes), whether its build has
    sigpipe's fix to SPECFEM2D's C-PML under attenuation (`cpml_attenuation_fix`, as its install
    record or its image's labels say: None where not known, as of a record or an image made before
    the fix, or a build of one's own), and the build's name, under which the runs keep what it
    models (`build_name`: its release and commit, as v8.1.0-dc4b653…, where both are known, so that
    a rebuild of a release keeps its runs; else sha256- and its programs' checksum or its image's
    ID)."""

    source: ProgramsSource
    folder: Path | None
    version: str | None
    commit: str | None
    cuda: bool
    mpi: bool
    cpml_attenuation_fix: bool | None
    build_name: str

    @property
    def image(self) -> str | None:
        """The image the programs are in (None in a folder)."""
        if self.source != "image":
            return None
        return CUDA_IMAGE if self.cuda else IMAGE

    def command(self, program: str, run_folder: Path, processes: int = 1) -> list[str]:
        """The command running `program` (one of PROGRAMS) on the run in `run_folder`, from
        there, on `processes` (Open MPI's, more than one only for a build with it: ValueError
        otherwise): the folder's program, under MPIRUN for a build with Open MPI; or the image's,
        so, in a container that holds `run_folder` at /run, runs as the person running it (the
        files it writes theirs) on one thread, with the GPUs for a CUDA image, Open MPI given
        MPI_ENVIRONMENT and MPI_SHARED_MEMORY, and passes a stop's SIGTERM on to the program."""
        if processes > 1 and not self.mpi:
            raise ValueError(
                f"SPECFEM2D {self.build_name} is built without MPI: a run takes one process, not "
                f"{processes}."
            )
        launched = [*MPIRUN, "-np", str(processes)] if self.mpi else []
        if self.folder is not None:
            return [*launched, str(self.folder / program)]
        user = [] if sys.platform == "win32" else ["--user", f"{os.getuid()}:{os.getgid()}"]
        gpus = ["--gpus", "all"] if self.cuda else []
        mpi: list[str] = []
        if self.mpi:
            for name, value in MPI_ENVIRONMENT.items():
                mpi += ["--env", f"{name}={value}"]
            mpi += ["--shm-size", MPI_SHARED_MEMORY]
        return [
            "docker", "run", "--rm", "--init", *user, "--env", "OMP_NUM_THREADS=1", *mpi,
            "--volume", f"{run_folder}:/run", "--workdir", "/run", *gpus, str(self.image),
            *launched, program,
        ]  # fmt: skip


class ModelingRound(Model):
    """A round of a profile's modeling as tried (runs.time_runs): the processes of each of the runs
    it models together (`processes`: one each in a round of runs a core each), how many such rounds
    the modeling holds (`round_count`), a run's start (`start_s`: its mesher, its solver's
    preparing, from its launch to its first step) and a time step (`step_s`, the round's runs
    modeled at once), and a run's steps (`step_count`)."""

    processes: tuple[int, ...] = Field(min_length=1)
    round_count: int = Field(ge=1)
    start_s: NonNegative
    step_s: NonNegative
    step_count: int = Field(ge=1)


class ModelingTime(Model):
    """How long a profile's modeling takes on its `cores` (runs.time_runs, checks.check_shots), with
    Open MPI or without (`mpi`: SPECFEM2D's build has it, a run split over cores): its runs to
    model (`run_count`) and read from the cache (`kept_count`), the time meshing them and writing
    their files takes (`preparing_s`), its rounds as tried (`rounds`) and the whole (`duration_s`:
    the preparing, then each round's runs, their start and steps, round after round;
    runs.modeling_time's)."""

    cores: int = Field(ge=1)
    mpi: bool
    run_count: int = Field(ge=0)
    kept_count: int = Field(ge=0)
    preparing_s: NonNegative
    rounds: tuple[ModelingRound, ...]
    duration_s: NonNegative
