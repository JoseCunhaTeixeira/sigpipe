"""SPECFEM2D's runs, the full-wave shots' (shots): a run's files (prepare) from a mesh and the
settings (sigpipe.objects.forward.modeling.Specfem2D), and the runs modeled by SPECFEM2D's programs
where programs.find_programs finds them (a folder, or the image of `python -m sigpipe.specfem2d
install --docker`), or read from their cache (simulate). SPECFEM2D is sigpipe's one waveform forward
model, active shots only.

A run is a shot's ground spun round it, axisymmetric (mesh.side_mesh: SPECFEM2D's axisymmetric P-SV
mode, the source on the axis), or the section around it (section_mesh: P-SV in plane strain, the
source a line across it). Its source is at the shot, its depth below the mesh's surface there (0:
on it), the settings': a vertical force (on the axis 1 N, AXISYMMETRIC_FORCE_FACTOR; across a
section 1 N a metre, so that its record is a line source's), or across a section a horizontal one
or an explosion (the moment tensor Mxx = Mzz = 1; on the axis a horizontal force is not the same all
round, and SPECFEM2D runs forces only); its record the vertical displacement at the stations, each
at its depth below the mesh's surface where it is (SPECFEM2D places both by their x and z),
downward positive (seismotype 1's
Uz negated: SPECFEM2D's z points up, and its vertical force at anglesource 0 pushes down, -z, since
its sign fix of May 2018; the displacement along the force, its runs kept as SPECFEM2D wrote them).
A record's velocity and acceleration are its derivatives, shots': SPECFEM2D writes its own a sample
every few time steps, unfiltered, and the steps' content past the record's Nyquist frequency folds
back into it. It is viscoelastic where the profile has a quality factor (the settings'
standard_linear_solid_count standard linear solids; Qμ the quality factor, Qκ it or the settings'
bulk_quality_factor; the velocities those at Q_REFERENCE_FREQUENCY_HZ, the source's f0, about
which the solids' band is centred; a Q of NO_ATTENUATION_QUALITY_FACTOR or more SPECFEM2D's none),
or elastic where it has none (no attenuation: every Q NO_ATTENUATION_QUALITY_FACTOR, and a bulk
quality factor refused). Its ground is SPECFEM2D's model by the point
(MODEL = gll): the mesh's values at each GLL point and, viscoelastic, its Qκ and Qμ there, in the
model's files (mesh_files, and the Q's); its elements all of one material, elastic, whose own values
those replace. Its sides and bottom (beside the axis, right and bottom) absorb by C-PML, stretched
up to the settings' max_pml_stretching, or a section's by Stacey's condition at the mesh's outer
edges, with no layer past them (SPECFEM2D has no Stacey on the axis). SPECFEM2D damps its
C-PML for the ground's fastest P wave, and so it grows without bound on a layered ground whose S
waves are far slower: it is damped vpmax/vs_min times less (MIN_PML_DAMPING at least) by default, as
for a ground whose fastest wave were its slowest S wave, and a run that grows at its end anyway is
refused (_growth). Its time step is the mesh's stable one, or the settings', cut to a whole fraction
of the record's sample interval, the seismograms written at the record's rate. Its Par_file is one
template, the run's entries written over it, then the settings' other entries, passed through. The
source's time function is the wavelet's causal half-integral (W·(i2πf)^-1/2) from its onset, where
the run starts (a zero-phase wavelet's lead_time_s before its time zero): a half-space's surface
waves then keep the wavelet's band, turned by a quarter period.

A run can dump its wavefield `frame_count` times (Frames): SPECFEM2D's binary wavefield dumps
(output_wavefield_dumps) every step count over frame_count steps (NTSTEP_BETWEEN_OUTPUT_IMAGES),
of the record's quantity (imagetype_wavefield_dumps: its displacement, velocity or acceleration,
SPECFEM2D's own at each dump); a run without frames writes its files as before them. A run with
frames is kept with its dumps, as SPECFEM2D wrote them (beside its seismograms, by its key:
<key>.frames.npz), and read back with them (simulate's on_frames); the frames kept are trimmed to
MAX_KEPT_FRAMES_BYTES after each call, the least recently used first (their runs with them), never
the call's own, nor while another call reads the cache (each holds it shared from its first look
until its last read: the last call to end trims).

A run's key is the digest of every file it reads and of RUN_VERSION. It is run in a scratch
folder of its own and kept under the cache (cache_folder), in the folder of the build that ran it
(Programs.build_name: its release and commit where both are known) and of the device it ran on
(gpu or cpu), by its key; a run kept is read, not run again, by a build of its release and commit
on its device. A rebuild of a release keeps its runs; another release, another commit or the GPU
runs them again; two builds of one release share them, so that comparing two such builds takes a
cache each (SIGPIPE_SPECFEM2D_CACHE). A kept run is read through a build found, so where none is
found none is read. A CUDA build runs on its GPU only the plane-strain runs with Stacey's
condition (Run.gpu_capable; GPU_MODE written in the run's folder, not in its files), the only runs
SPECFEM2D runs there: the others go on the CPU, warned.

A build with Open MPI (Programs.mpi) runs each program under its mpirun (MPIRUN), and a run on
the processes it is given: its mesher, on one, cuts its mesh into as many pieces (SCOTCH's,
PARTITIONING_TYPE 3; NPROC written in the run's folder, not in its files: its key is the same on
any count), its ground's files are cut by them (_split_ground), and its solver runs on them all,
its records and dumps gathered on the first (its records one process's to float32's last digits,
its dumps' points in another order, a few twice where its pieces meet, with the same motion); a run
on one process has its dumps cut to its points (_dumps: SPECFEM2D pads them there). A run on
several that stops at its start (its solver at no time step: a build without build.sh's fix to
SPECFEM2D's C-PML under attenuation can, reading values it never set) is run again, then on one
process, warned."""

import hashlib
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import warnings
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

import numpy as np
from pydantic import Field
from scipy.signal import fftconvolve

from sigpipe.algorithms.forward.waveform.fullwave.programs import (
    INSTALL_COMMAND,
    PROGRAMS,
    SPECFEM2D_VERSION,
    find_programs,
)
from sigpipe.objects.forward.mesh import Mesh
from sigpipe.objects.forward.modeling import (
    MPI_ENVIRONMENT,
    MPIRUN,
    TIME_DERIVATIVE_ORDERS,
    ModelingRound,
    ModelingTime,
    ParFileEntry,
    Programs,
    Specfem2D,
)
from sigpipe.objects.forward.wavelet import Wavelet, wavelet_at
from sigpipe.objects.model import Model, replacing
from sigpipe.objects.records.stream import MotionQuantity
from sigpipe.running.locking import lock_file, unlock_file
from sigpipe.running.tasks import POLL_INTERVAL_S, ProgressCallback, Stopped, check, threaded

# The release the files are written for, and their own version: a change to either is a new key.
RUN_VERSION = f"specfem2d {SPECFEM2D_VERSION}, files 3"
# The variable naming where the runs are kept (default ~/.cache/sigpipe/specfem2d).
CACHE_VARIABLE = "SIGPIPE_SPECFEM2D_CACHE"
# The frequency (Hz) a viscoelastic run's velocities are those at, the source's f0: the standard
# linear solids' band is centered about it.
Q_REFERENCE_FREQUENCY_HZ = 10.0
# SPECFEM2D's axisymmetric equations are the 3D ones divided by 2π (per radian), so its source takes
# the factor 1/(2π) for a force of 1 N (a section's, 1: a force of 1 N a metre across it). Measured
# on 2026-12-08, against the surface waves of a vertical point force (mode 0's far field in the
# Hankel form, its amplitude `vertical_force_excitations`', Q 30), inside their windows and 20 m or
# more from the shot: without the factor an axisymmetric record was 2π times it; with it, on a
# half-space (Vs 200 m/s, 5 to 50 Hz) 0.98 times (0.96 to 0.99 in RMS), -1.7° in phase (3.3° at
# most) and 0.989 at least in the correlation of the analytic signals; on a layer (Vs 150 m/s,
# 5 m) over a half-space (450 m/s), at 12 to 25 Hz, 1.01 times (1.00 to 1.01), -1.5° (2.6° at
# most), 0.995.
AXISYMMETRIC_FORCE_FACTOR = 1 / (2 * math.pi)
# SPECFEM2D's Q of none: a material's Q of NO_ATTENUATION_QUALITY_FACTOR or more does not
# attenuate.
NO_ATTENUATION_QUALITY_FACTOR = 9_999.0
# The C-PML is damped vpmax / vs_min times less than SPECFEM2D damps it (vpmax its ground's fastest
# P wave, vs_min its slowest S wave), MIN_PML_DAMPING times at least.
MIN_PML_DAMPING = 2.0
# A run is refused where the RMS of its last tenth is more than MAX_GROWTH times that of each of
# the three tenths before and more than MIN_LOUDNESS times its loudest tenth's: SPECFEM2D's C-PML
# can grow without bound on a layered ground, and a stable record dies away by then, though a late
# echo or a slow ringing swells again after a quieter tenth.
MAX_GROWTH = 2.0
MIN_LOUDNESS = 1e-3
COMPARED_TENTH_COUNT = 3
# The lines of a failed program's output its error quotes.
_LOG_LINE_COUNT = 20
# How long a stopped run's program is given to end once asked (SIGTERM, which Docker passes on to
# its container) before it is killed (s).
_TERMINATION_TIMEOUT_S = 5.0
# The seismograms' file: the vertical displacement (seismotype 1).
_SEISMOGRAMS_FILE = "OUTPUT_FILES/Uz_file_single_d.bin"
# SPECFEM2D's mesher and solver.
_MESHER, _SOLVER = PROGRAMS
# The pieces the mesher cuts a run's mesh into (a VTK file: each element's piece, in the mesh's
# order, after CELL_DATA and its count, then its table, LOOKUP_TABLE and its name).
_PARTITION_FILE = "OUTPUT_FILES/mesh_partition_number.vtk"
# What the solver's log says of each time step it reports, then its number.
_STEP_LINE = "Time step number"
# A time step the solver reports, then its clock: the seconds since its time loop began.
_STEP_CLOCK = re.compile(
    rf"{_STEP_LINE}\s+(\d+).*?Elapsed time in seconds\s*=\s*([0-9.EeDd+-]+)", re.DOTALL
)
# The steps a trial of a modeling runs (the run's, where fewer), how often its solver reports one,
# and the most layouts a modeling's trials try (its rounds a core each, then its last).
TRIAL_STEP_COUNT = 320
TRIAL_INFO_STEP_COUNT = 64
MAX_TRIAL_COUNT = 2
# The most the runs kept keep of frames, together (bytes).
MAX_KEPT_FRAMES_BYTES = 2 * 1_024**3
# The lock each call holds on the runs kept, beside them in the cache.
_LOCK_NAME = "runs.lock"
# A kept run's frames, beside its seismograms (<key>.npy).
_FRAMES_SUFFIX = ".frames.npz"
# The points of a run's wavefield dumps (x and z, float32 each, a point after the other), and its
# dump at a step (from 1; its points' motion along x and z, float32 each, SIMULATION_TYPE 1's).
_DUMP_POINTS_FILE = "OUTPUT_FILES/wavefield_grid_for_dumps.bin"
_DUMP_FILE = "OUTPUT_FILES/wavefield{step:07d}_01.bin"
# What SPECFEM2D's solver says of its mesh's points, then their count: on one process, the
# points it dumps.
_GRID_POINT_COUNT = re.compile(r"total number of grid points in the mesh\s*\n[^\n:]*:\s*(\d+)")

_PAR_FILE = """\
title = sigpipe
SIMULATION_TYPE = 1
NOISE_TOMOGRAPHY = 0
SAVE_FORWARD = .false.
NPROC = 1
NSTEP = 1
DT = 1.0
time_stepping_scheme = 1
P_SV = .true.
AXISYM = .false.
PARTITIONING_TYPE = 3
NGNOD = 4
setup_with_binary_database = 0
MODEL = gll
SAVE_MODEL = default
ATTENUATION_VISCOELASTIC = .true.
ATTENUATION_VISCOACOUSTIC = .false.
N_SLS = 3
ATTENUATION_f0_REFERENCE = 10.0
READ_VELOCITIES_AT_f0 = .true.
USE_SOLVOPT = .false.
ATTENUATION_PORO_FLUID_PART = .false.
Q0_poroelastic = 1
freq0_poroelastic = 10
UNDO_ATTENUATION_AND_OR_PML = .false.
NT_DUMP_ATTENUATION = 500
NO_BACKWARD_RECONSTRUCTION = .false.
NSOURCES = 1
force_normal_to_surface = .false.
initialfield = .false.
add_Bielak_conditions_bottom = .false.
add_Bielak_conditions_right = .false.
add_Bielak_conditions_top = .false.
add_Bielak_conditions_left = .false.
ACOUSTIC_FORCING = .false.
noise_source_time_function_type = 4
write_moving_sources_database = .false.
seismotype = 1
NTSTEP_BETWEEN_OUTPUT_SEISMOS = 1
NTSTEP_BETWEEN_OUTPUT_SAMPLE = 1
USE_TRICK_FOR_BETTER_PRESSURE = .false.
USER_T0 = 0.0d0
save_ASCII_seismograms = .false.
save_binary_seismograms_single = .true.
save_binary_seismograms_double = .false.
SU_FORMAT = .false.
use_existing_STATIONS = .true.
nreceiversets = 1
anglerec = 0.d0
rec_normal_to_surface = .false.
nrec = 1
xdeb = 1.
zdeb = 0.
xfin = 1.
zfin = 0.
record_at_surface_same_vertical = .false.
save_ASCII_kernels = .false.
NTSTEP_BETWEEN_COMPUTE_KERNELS = 1
APPROXIMATE_HESS_KL = .false.
PML_BOUNDARY_CONDITIONS = .true.
NELEM_PML_THICKNESS = 4
ROTATE_PML_ACTIVATE = .false.
ROTATE_PML_ANGLE = 30.
K_MIN_PML = 1.0d0
K_MAX_PML = 5.0d0
damping_change_factor_acoustic = 0.5d0
damping_change_factor_elastic = 1.0d0
PML_PARAMETER_ADJUSTMENT = .false.
STACEY_ABSORBING_CONDITIONS = .false.
ADD_PERIODIC_CONDITIONS = .false.
PERIODIC_HORIZ_DIST = 4000.d0
nbmodels = 0
TOMOGRAPHY_FILE = ./DATA/tomo_file.xyz
read_external_mesh = .true.
mesh_file = ./DATA/mesh_file
nodes_coords_file = ./DATA/nodes_coords_file
materials_file = ./DATA/materials_file
free_surface_file = ./DATA/free_surface_file
axial_elements_file = ./DATA/axial_elements_file
absorbing_surface_file = ./DATA/absorbing_surface_file
acoustic_forcing_surface_file = ./DATA/acoustic_forcing_surface_file
absorbing_cpml_file = ./DATA/absorbing_cpml_file
tangential_detection_curve_file = ./DATA/courbe_eros_nodes
NTSTEP_BETWEEN_OUTPUT_INFO = 1
output_grid_Gnuplot = .false.
output_grid_ASCII = .false.
OUTPUT_ENERGY = .false.
NTSTEP_BETWEEN_OUTPUT_ENERGY = 10
COMPUTE_INTEGRATED_ENERGY_FIELD = .false.
NTSTEP_BETWEEN_OUTPUT_IMAGES = 100000000
cutsnaps = 1.
output_color_image = .false.
imagetype_JPEG = 2
factor_subsample_image = 1.0d0
USE_CONSTANT_MAX_AMPLITUDE = .false.
CONSTANT_MAX_AMPLITUDE_TO_USE = 1.17d4
POWER_DISPLAY_COLOR = 0.30d0
DRAW_SOURCES_AND_RECEIVERS = .false.
DRAW_WATER_IN_BLUE = .false.
USE_SNAPSHOT_NUMBER_IN_FILENAME = .false.
output_postscript_snapshot = .false.
imagetype_postscript = 1
meshvect = .true.
modelvect = .false.
boundvect = .true.
interpol = .true.
pointsdisp = 6
subsamp_postscript = 1
sizemax_arrows = 1.d0
US_LETTER = .false.
output_wavefield_dumps = .false.
imagetype_wavefield_dumps = 1
use_binary_for_wavefield_dumps = .false.
NUMBER_OF_SIMULTANEOUS_RUNS = 1
BROADCAST_SAME_MESH_AND_MODEL = .true.
GPU_MODE = .false.
"""

# A vertical force at the shot (x = 0), its depth below the mesh's surface (zs written from it), a
# point force on the axis or a line force across a section, its time function the file's; the other
# sources, its entries written over it.
_SOURCE = f"""\
source_surf = .false.
xs = 0.0
zs = 0.0
source_type = 1
time_function_type = 8
name_of_source_file = ./DATA/stf.txt
burst_band_width = 0.
f0 = {Q_REFERENCE_FREQUENCY_HZ!r}
tshift = 0.0
anglesource = 0.
Mxx = 1.
Mzz = 1.
Mxz = 0.
factor = 1.0
vx = 0.0
vz = 0.0
"""
_SOURCE_TYPE_ENTRIES: dict[str, tuple[tuple[str, int | float], ...]] = {
    "vertical": (),
    "horizontal": (("anglesource", 90.0),),
    "explosion": (("source_type", 2),),  # its moment tensor the file's, Mxx = Mzz = 1, Mxz = 0
}

# The Par_file's entries the runs write themselves, by what they are written from: the settings
# cannot pass them (Specfem2D.par_file_entries, check_par_file_entries).
_OWN_ENTRIES = {
    "the record settings": (
        "NSTEP", "NTSTEP_BETWEEN_OUTPUT_SEISMOS", "NTSTEP_BETWEEN_OUTPUT_SAMPLE", "USER_T0",
        "seismotype",
    ),
    "the time step": ("DT",),
    "how each shot is meshed": ("P_SV", "AXISYM"),
    "the ground and attenuation": (
        "MODEL", "nbmodels", "ATTENUATION_VISCOELASTIC", "N_SLS", "ATTENUATION_f0_REFERENCE",
        "READ_VELOCITIES_AT_f0",
    ),
    "the shot and its receivers": (
        "NSOURCES", "initialfield", "use_existing_STATIONS", "nreceiversets",
    ),
    "the domain's edges": (
        "PML_BOUNDARY_CONDITIONS", "STACEY_ABSORBING_CONDITIONS", "NELEM_PML_THICKNESS",
        "K_MAX_PML", "damping_change_factor_elastic",
    ),
    "the mesh": (
        "NGNOD", "read_external_mesh", "mesh_file", "nodes_coords_file", "materials_file",
        "free_surface_file", "axial_elements_file", "absorbing_surface_file",
        "absorbing_cpml_file", "acoustic_forcing_surface_file", "tangential_detection_curve_file",
    ),
    "the run's setup": (
        "SIMULATION_TYPE", "NOISE_TOMOGRAPHY", "SAVE_FORWARD", "NPROC",
        "NUMBER_OF_SIMULTANEOUS_RUNS", "save_ASCII_seismograms",
        "save_binary_seismograms_single", "save_binary_seismograms_double", "SU_FORMAT",
        "anglerec",
    ),
    "the SPECFEM2D build found": ("GPU_MODE",),
    "the waves' frames": (
        "output_wavefield_dumps", "use_binary_for_wavefield_dumps", "imagetype_wavefield_dumps",
        "NTSTEP_BETWEEN_OUTPUT_IMAGES",
    ),
}  # fmt: skip
# The Par_file's entries: the names before its `=`.
_PAR_FILE_ENTRIES = frozenset(
    row.split("=")[0].strip() for row in _PAR_FILE.splitlines() if "=" in row
)


def check_par_file_entries(entries: Sequence[ParFileEntry]) -> None:
    """Refuse (ValueError) each of `entries` (Specfem2D.par_file_entries) that SPECFEM2D's
    Par_file has no row for, or that the runs write themselves (the error says from what)."""
    for name, _ in entries:
        if name not in _PAR_FILE_ENTRIES:
            raise ValueError(f"par_file_entries: {name} is not an entry of SPECFEM2D's Par_file")
        for source, own_entries in _OWN_ENTRIES.items():
            if name in own_entries:
                raise ValueError(f"par_file_entries: {name} is set from {source}. Remove it.")


def check_quality_factor(quality_factor: float | None, settings: Specfem2D) -> None:
    """Refuse (ValueError) a bulk_quality_factor of the `settings` where the profile has no
    `quality_factor` (None: elastic): the bulk one is the attenuation's."""
    if quality_factor is None and settings.bulk_quality_factor is not None:
        raise ValueError(
            "An elastic profile (no quality_factor) takes no bulk_quality_factor. Remove it."
        )


class Frames(Model):
    """A run's wavefield dumped `frame_count` times (1 at least), every step count over
    frame_count steps, its points' `quantity`: the record's displacement, velocity or
    acceleration."""

    frame_count: int = Field(ge=1)
    quantity: MotionQuantity


class Run(Model):
    """One SPECFEM2D run: the files it reads (path in its folder: contents), the shape of its
    seismograms, `station_count` by `sample_count` at the record's rate, whether a CUDA build runs
    it on its GPU (`gpu_capable`: plane strain with Stacey's condition, the only runs SPECFEM2D
    runs there), its `time_step_s` (s) and the steps it dumps its wavefield at (`frame_steps`, from
    1: none without Frames), each at the time (step - 1) times the time step from the run's start,
    as its seismograms' samples."""

    files: dict[str, bytes]
    station_count: int
    sample_count: int
    gpu_capable: bool
    time_step_s: float
    frame_steps: tuple[int, ...] = ()

    @property
    def key(self) -> str:
        """The digest of RUN_VERSION and of every file the run reads."""
        digest = hashlib.sha256(RUN_VERSION.encode())
        for name in sorted(self.files):
            data = self.files[name]
            digest.update(f"\0{name}\0{len(data)}\0".encode())
            digest.update(data)
        return digest.hexdigest()


def cache_folder() -> Path:
    """Where the runs are kept and run: SIGPIPE_SPECFEM2D_CACHE, or ~/.cache/sigpipe/specfem2d."""
    named = os.environ.get(CACHE_VARIABLE)
    return Path(named).expanduser() if named else Path.home() / ".cache" / "sigpipe" / "specfem2d"


def prepare(
    mesh: Mesh,
    source_depth_m: float,
    station_positions_m: np.ndarray,
    station_depths_m: np.ndarray,
    wavelet: Wavelet,
    quality_factor: float | None,
    sampling_frequency_hz: float,
    duration_s: float,
    settings: Specfem2D,
    frames: Frames | None = None,
) -> Run:
    """The run of `mesh` (a side of a shot, or its section) recording the vertical displacement
    at `station_positions_m` (m from the shot), `station_depths_m` (m) below the mesh's surface
    there, for `duration_s` at `sampling_frequency_hz` from the `wavelet`'s onset, its source the
    wavelet's causal half-integral at the shot, `source_depth_m` (m) below the surface, and its
    quality factor `quality_factor` (None: elastic), by the `settings`, dumping its wavefield as
    `frames` say (None: never; the module says how). ValueError where the settings' time step is
    above the mesh's stable one, where their Par_file entries are refused (check_par_file_entries),
    where they hold a bulk quality factor for an elastic run (check_quality_factor), or for more
    frames than the run's steps."""
    check_par_file_entries(settings.par_file_entries)
    check_quality_factor(quality_factor, settings)
    station_positions_m = np.asarray(station_positions_m)
    source_m, stations_m = run_places(mesh, source_depth_m, station_positions_m, station_depths_m)
    heights = stations_m[:, 1].tolist()
    source_entries = (
        ("zs", float(source_m[1])),
        *_SOURCE_TYPE_ENTRIES[settings.source_type],
        ("factor", AXISYMMETRIC_FORCE_FACTOR if mesh.axisymmetric else 1.0),
    )
    sample_count = round(duration_s * sampling_frequency_hz)
    steps_in_sample = steps_per_sample(mesh, sampling_frequency_hz, settings)
    time_step_s = 1 / (sampling_frequency_hz * steps_in_sample)
    step_count = sample_count * steps_in_sample
    times_s = np.arange(step_count) * time_step_s
    shear_quality_factor, bulk_quality_factor = (
        (NO_ATTENUATION_QUALITY_FACTOR, NO_ATTENUATION_QUALITY_FACTOR)
        if quality_factor is None
        else (
            min(quality_factor, NO_ATTENUATION_QUALITY_FACTOR),
            min(settings.bulk_quality_factor or quality_factor, NO_ATTENUATION_QUALITY_FACTOR),
        )
    )
    # One of its points: the model holds each's.
    density_kg_per_m3 = float(mesh.densities_kg_per_m3[0, 0, 0])
    compressional_velocity_m_per_s = float(mesh.compressional_velocities_m_per_s[0, 0, 0])
    shear_velocity_m_per_s = float(mesh.shear_velocities_m_per_s[0, 0, 0])
    material = (
        f"1 1 {density_kg_per_m3!r} {compressional_velocity_m_per_s!r} {shear_velocity_m_per_s!r} "
        f"0 0 {bulk_quality_factor!r}"
        f" {shear_quality_factor!r} 0 0 0 0 0 0"
    )
    entries = (
        ("NSTEP", step_count),
        ("DT", time_step_s),
        ("AXISYM", mesh.axisymmetric),
        ("ATTENUATION_VISCOELASTIC", quality_factor is not None),
        ("N_SLS", settings.standard_linear_solid_count),
        ("ATTENUATION_f0_REFERENCE", Q_REFERENCE_FREQUENCY_HZ),
        ("NTSTEP_BETWEEN_OUTPUT_SEISMOS", step_count),
        ("NTSTEP_BETWEEN_OUTPUT_SAMPLE", steps_in_sample),
        ("PML_BOUNDARY_CONDITIONS", settings.absorbing_boundary == "c-pml"),
        ("NELEM_PML_THICKNESS", settings.pml_element_count),
        ("K_MAX_PML", f"{float(settings.max_pml_stretching)!r}d0"),
        ("damping_change_factor_elastic", f"{pml_damping(mesh, settings)!r}d0"),
        ("STACEY_ABSORBING_CONDITIONS", settings.absorbing_boundary == "stacey"),
        ("nbmodels", f"1\n{material}"),  # its material's row after it
        ("NTSTEP_BETWEEN_OUTPUT_INFO", step_count),
    )
    frame_steps: tuple[int, ...] = ()
    if frames is not None:
        steps_between = step_count // frames.frame_count
        if steps_between < 1:
            raise ValueError(
                f"frames: at most the run's {step_count} steps, got {frames.frame_count}"
            )
        frame_steps = tuple(steps_between * frame for frame in range(1, frames.frame_count + 1))
        entries += (
            ("output_wavefield_dumps", True),
            ("use_binary_for_wavefield_dumps", True),
            ("imagetype_wavefield_dumps", TIME_DERIVATIVE_ORDERS[frames.quantity] + 1),
            ("NTSTEP_BETWEEN_OUTPUT_IMAGES", steps_between),
        )
    texts = {
        "DATA/Par_file": _written(_written(_PAR_FILE, entries), settings.par_file_entries),
        "DATA/SOURCE": _written(_SOURCE, source_entries),
        "DATA/STATIONS": "".join(
            f"S{i + 1:04d} PA {x!r} {height!r} 0.0 0.0\n"
            for i, (x, height) in enumerate(zip(station_positions_m.tolist(), heights, strict=True))
        ),
        "DATA/stf.txt": "".join(
            f"{time_s!r} {value!r}\n"
            for time_s, value in zip(
                times_s.tolist(),
                half_integral(wavelet, time_step_s, step_count).tolist(),
                strict=True,
            )
        ),
    }
    files = {name: text.encode() for name, text in texts.items()} | mesh_files(mesh)
    if quality_factor is not None:
        shape = mesh.densities_kg_per_m3.shape
        files |= {f"DATA/proc000000_{name}.bin": _record(np.full(shape, value))
                  for name, value in (("Qkappa", bulk_quality_factor),
                                      ("Qmu", shear_quality_factor))}  # fmt: skip
    return Run(
        files=files,
        station_count=station_positions_m.size,
        sample_count=sample_count,
        gpu_capable=settings.geometry == "plane_strain" and settings.absorbing_boundary != "c-pml",
        time_step_s=time_step_s,
        frame_steps=frame_steps,
    )


def steps_per_sample(mesh: Mesh, sampling_frequency_hz: float, settings: Specfem2D) -> int:
    """The time steps a run of `mesh` takes in each of the record's samples (at
    `sampling_frequency_hz`): the fewest that keep its step at or under the mesh's stable one, or
    the settings'. ValueError where the settings' step is above the mesh's stable one."""
    time_step_s = settings.time_step_s
    if not time_step_stable(mesh, settings):
        raise ValueError(
            f"time_step_s ({time_step_s:g} s) is above the mesh's stable time step "
            f"({mesh.max_time_step_s:g} s). Use a smaller time_step_s."
        )
    return math.ceil(
        1 / (sampling_frequency_hz * (mesh.max_time_step_s if time_step_s is None else time_step_s))
    )


def time_step_stable(mesh: Mesh, settings: Specfem2D) -> bool:
    """Whether a run of `mesh` is stable at the settings' time step: none set (the mesh's own), or
    at or under the mesh's stable one."""
    return settings.time_step_s is None or settings.time_step_s <= mesh.max_time_step_s


def pml_damping(mesh: Mesh, settings: Specfem2D) -> float:
    """How many times less than SPECFEM2D damps them a run of `mesh` damps its C-PML: the
    settings', or vpmax/vs_min of its points, MIN_PML_DAMPING at least."""
    if settings.pml_damping is not None:
        return float(settings.pml_damping)
    return max(
        MIN_PML_DAMPING,
        float(mesh.compressional_velocities_m_per_s.max() / mesh.shear_velocities_m_per_s.min()),
    )


def _written(file: str, entries: Sequence[tuple[str, str | int | float | bool]]) -> str:
    """`file` (a Par_file, a SOURCE) with each of `entries` written over its own row: true and
    false as Fortran's, a float as Python writes it."""
    rows = file.splitlines()
    row_indices = {row.split("=")[0].strip(): i for i, row in enumerate(rows) if "=" in row}
    for entry, value in entries:
        if isinstance(value, bool):
            written = ".true." if value else ".false."
        else:
            written = repr(value) if isinstance(value, float) else str(value)
        rows[row_indices[entry]] = f"{entry} = {written}"
    return "\n".join(rows) + "\n"


def half_integral(wavelet: Wavelet, time_step_s: float, sample_count: int) -> np.ndarray:
    """The causal half-integral of `wavelet` at the times 0, time_step_s, ... (sample_count of
    them) from its onset (lead_time_s before its time zero): its Riemann-Liouville integral of
    order 1/2 by the product trapezoidal rule, exact for the wavelet linear between its samples;
    0 at its onset."""
    wavelet_samples = wavelet_at(
        wavelet, np.arange(sample_count) * time_step_s - wavelet.lead_time_s
    )
    indices = np.arange(1, sample_count, dtype=float)
    weights = np.ones(sample_count)
    # (indices+1)^1.5 - 2 indices^1.5 + (indices-1)^1.5, without the cancellation of its terms
    with np.errstate(divide="ignore"):
        weights[1:] = indices**1.5 * (
            np.expm1(1.5 * np.log1p(1 / indices)) + np.expm1(1.5 * np.log1p(-1 / indices))
        )
    total = fftconvolve(wavelet_samples, weights)[:sample_count]
    total[1:] += wavelet_samples[0] * (
        (indices - 1) ** 1.5 - (indices - 1.5) * indices**0.5 - weights[1:]
    )  # its first sample's
    total[0] = 0.0
    return total * time_step_s**0.5 / math.gamma(2.5)


def run_places(
    mesh: Mesh,
    source_depth_m: float,
    station_positions_m: np.ndarray,
    station_depths_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Where a run of `mesh` places its source and its stations (prepare): the source (2: r or x,
    and z in m) on the axis or at the shot, `source_depth_m` below the mesh's surface there, and
    each station (n, 2) at its position in `station_positions_m` (m from the shot),
    `station_depths_m` below the surface there."""
    r, z = mesh.surface_points_m.T
    station_positions_m = np.asarray(station_positions_m, dtype=float)
    station_elevations_m = np.interp(station_positions_m, r, z) - np.asarray(
        station_depths_m, dtype=float
    )
    return (
        np.array([0.0, float(np.interp(0.0, r, z)) - source_depth_m]),
        np.column_stack((station_positions_m, station_elevations_m)),
    )


def simulate(
    runs: Sequence[Run],
    workers: int = 1,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
    on_frames: Callable[[int, np.ndarray, np.ndarray], None] | None = None,
) -> list[np.ndarray]:
    """The seismograms of `runs` (stations, samples; float32): the vertical displacement at their
    stations, downward positive (SPECFEM2D's Uz negated: the module says why), by SPECFEM2D's
    programs found (find_programs; ProgramsMissing where none are), each read from the cache where
    they have kept it (the module says when; a run with frames, with its frames), or run on the
    `workers` cores (shared_cores: a core each, as many at once, the last round's split over them
    with Open MPI) and kept; `on_progress(done, total)` first (the runs read counted done) and as
    each is kept. Once they are, the frames of each run with frames (prepared with Frames)
    read back and handed to `on_frames(index, points_m, frames)`, in the order of `runs` (`index`
    in them): SPECFEM2D's points (n, 2: r or x, and z in m; float64) and their motion at each of
    its frame_steps (frames, n, 2: along r or x, and along z, up; float32). A CUDA build runs on
    its GPU the runs that can go there, the others on the CPU, warned. `stop`, once set, ends the
    runs going and begins no other (their folders removed), nor any frames' handing over:
    Stopped. ValueError for fewer than one core."""
    check_cores(workers)
    programs = find_programs()
    with _cache_lock() as lock:
        lock_file(lock, shared=True)  # no call trims the cache while this one reads it
        try:
            seismograms, own = _simulated(runs, programs, workers, on_progress, stop, on_frames)
        finally:
            unlock_file(lock)
        try:
            lock_file(lock, wait=False)  # no other call reading it: this one the last
        except BlockingIOError:
            return seismograms
        try:
            _trim_kept_frames(own)
        finally:
            unlock_file(lock)
    return seismograms


@contextmanager
def _cache_lock() -> Generator[BinaryIO]:
    """The file each call locks to read and trim the runs kept, beside them in the cache, open."""
    lock_path = cache_folder() / _LOCK_NAME
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock:
        yield lock


def _simulated(
    runs: Sequence[Run],
    programs: Programs,
    workers: int,
    on_progress: ProgressCallback | None,
    stop: threading.Event | None,
    on_frames: Callable[[int, np.ndarray, np.ndarray], None] | None,
) -> tuple[list[np.ndarray], set[Path]]:
    """simulate's runs read or run, their frames handed over: their seismograms, and where their
    frames are kept (the call's own)."""
    unique_runs = {run.key: run for run in runs}
    kept_paths = {key: _kept_path(run, programs) for key, run in unique_runs.items()}
    missing_runs = _missing(unique_runs, kept_paths)
    read_count, run_count = len(unique_runs) - len(missing_runs), len(unique_runs)

    def told(done: int, _: int) -> None:  # the runs read counted done
        if on_progress is not None:
            on_progress(read_count + done, run_count)

    if missing_runs:
        on_cpu = [run for run in missing_runs if not run.gpu_capable]
        if programs.cuda and on_cpu:
            warnings.warn(
                f"{len(on_cpu)} of these {len(missing_runs)} runs use the CPU. SPECFEM2D's CUDA "
                "build runs only plane strain without C-PML on the GPU (absorbing_boundary "
                '"stacey" or "none").',
                stacklevel=2,
            )
        pooled_count, last_processes = shared_cores(
            len(missing_runs), workers, _split(missing_runs, programs)
        )

        def keep(run_processes: tuple[Run, int]) -> None:
            run, processes = run_processes
            _keep(run, programs, kept_paths[run.key], stop, processes)

        def told_last(done: int, _: int) -> None:  # the last round's, after the rounds before
            if done:
                told(pooled_count + done, 0)

        pooled = [(run, 1) for run in missing_runs[:pooled_count]]
        threaded(keep, pooled, workers, told, stop)
        last = list(zip(missing_runs[pooled_count:], last_processes, strict=True))
        threaded(keep, last, len(last), told_last, stop)
    else:
        told(0, 0)  # every run read
    seismograms = [-np.load(kept_paths[run.key]) for run in runs]
    if on_frames is not None:
        for index, run in enumerate(runs):
            if run.frame_steps:
                check(stop)
                on_frames(index, *_kept_frames(kept_paths[run.key]))
    return seismograms, {_frames_path(path) for path in kept_paths.values()}


def time_runs(
    runs: Sequence[Run],
    workers: int = 1,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
) -> ModelingTime:
    """How long simulate takes to model `runs` on the `workers` cores, those it reads from the
    cache left out: its rounds (shared_cores'; at most MAX_TRIAL_COUNT layouts) each tried once,
    as many copies at once as the round models runs, each on its processes, of the first run to
    model cut to a few hundred steps (_trial), its start timed from its launch and its steps by
    SPECFEM2D's own clock (_step_clock); `on_progress(done, total)` told first and as each layout
    is tried. `stop`, once set, ends the trials (their folders removed): Stopped. RuntimeError
    where SPECFEM2D fails, or tells no step; ValueError for fewer than one core."""
    check_cores(workers)
    programs = find_programs()
    unique_runs = {run.key: run for run in runs}
    kept_paths = {key: _kept_path(run, programs) for key, run in unique_runs.items()}
    with _cache_lock() as lock:
        lock_file(lock, shared=True)  # no call trims the cache while this one reads it
        try:
            missing_runs = _missing(unique_runs, kept_paths)
        finally:
            unlock_file(lock)
    layouts = _layouts(len(missing_runs), workers, _split(missing_runs, programs))
    if on_progress is not None:
        on_progress(0, len(layouts))
    rounds: list[ModelingRound] = []
    for processes, round_count in layouts:
        start_s, step_s = _tried(_trial(missing_runs[0]), programs, processes, stop)
        rounds.append(
            ModelingRound(
                processes=processes,
                round_count=round_count,
                start_s=start_s,
                step_s=step_s,
                step_count=_entry(missing_runs[0].files["DATA/Par_file"].decode(), "NSTEP"),
            )
        )
        if on_progress is not None:
            on_progress(len(rounds), len(layouts))
    return modeling_time(
        workers,
        len(missing_runs),
        len(unique_runs) - len(missing_runs),
        rounds,
        mpi=programs.mpi,
    )


def modeling_time(
    cores: int,
    run_count: int,
    kept_count: int,
    rounds: Sequence[ModelingRound],
    preparing_s: float = 0.0,
    *,
    mpi: bool,
) -> ModelingTime:
    """The modeling of `run_count` runs (`kept_count` more read from the cache) on `cores`, with
    Open MPI or without (`mpi`), its `rounds` as tried after `preparing_s` preparing them: the
    preparing, then each round's runs, their start and their steps, round after round."""
    return ModelingTime(
        cores=cores,
        mpi=mpi,
        run_count=run_count,
        kept_count=kept_count,
        preparing_s=preparing_s,
        rounds=tuple(rounds),
        duration_s=preparing_s
        + sum(
            tried.round_count * (tried.start_s + tried.step_count * tried.step_s)
            for tried in rounds
        ),
    )


def check_cores(workers: int) -> None:
    """ValueError unless `workers` gives one core at least."""
    if workers < 1:
        raise ValueError(f"workers must be at least 1. Got {workers}.")


def shared_cores(run_count: int, cores: int, split: bool) -> tuple[int, tuple[int, ...]]:
    """How `run_count` runs share `cores`: the runs modeled a core each, `cores` at once, in rounds,
    then the processes of each run of the last round, modeled together once those are, where `split`
    (a build with Open MPI, on the CPU): the runs past the last full round split over the cores,
    as evenly as whole cores allow (13 runs on 11 cores: 11 a core each, then 6 and 5; 6 on 11:
    five of 2, one of 1); none where the rounds are full, or without `split`."""
    if not split or cores <= 1:
        return run_count, ()
    last_count = run_count % cores
    if last_count == 0:
        return run_count, ()
    share, more = divmod(cores, last_count)
    return run_count - last_count, tuple(share + (index < more) for index in range(last_count))


def _missing(unique_runs: dict[str, Run], kept_paths: dict[str, Path]) -> list[Run]:
    """The runs of `unique_runs` (by their key) not kept at `kept_paths`, or kept without their
    frames: to model."""
    return [
        run
        for key, run in unique_runs.items()
        if not kept_paths[key].exists()
        or (run.frame_steps and not _frames_path(kept_paths[key]).exists())
    ]


def _split(runs: Sequence[Run], programs: Programs) -> bool:
    """Whether `programs` split `runs` over the cores: a build with Open MPI, none of the runs on
    its GPU."""
    return programs.mpi and not any(_on_gpu(run, programs) for run in runs)


def _layouts(run_count: int, cores: int, split: bool) -> list[tuple[tuple[int, ...], int]]:
    """The layouts simulate models `run_count` runs in on `cores` (shared_cores): each's runs'
    processes, modeled together, and how many rounds it models so; its full rounds of a core each,
    then the part of one left, or the last round split over the cores."""
    pooled_count, last_processes = shared_cores(run_count, cores, split)
    full_count, part_count = divmod(pooled_count, cores)
    layouts: list[tuple[tuple[int, ...], int]] = []
    if full_count:
        layouts.append(((1,) * cores, full_count))
    if part_count:
        layouts.append(((1,) * part_count, 1))
    if last_processes:
        layouts.append((last_processes, 1))
    return layouts


def _tried(
    trial: Run, programs: Programs, processes: tuple[int, ...], stop: threading.Event | None
) -> tuple[float, float]:
    """A run's start and a time step (s) as `trial` takes them modeled `len(processes)` at once,
    each on its processes (_in_scratch): the slowest copy's."""

    def timed(copy_processes: int) -> tuple[float, float]:
        started_s = time.perf_counter()
        clock = _in_scratch(trial, programs, stop, _step_clock, copy_processes)
        wall_s = time.perf_counter() - started_s
        (first_step, first_s), (last_step, last_s) = clock[0], clock[-1]
        step_s = (
            last_s / last_step
            if last_step == first_step
            else (last_s - first_s) / (last_step - first_step)
        )
        return max(0.0, wall_s - last_step * step_s), step_s

    copies = threaded(timed, processes, len(processes), None, stop)
    return max(start_s for start_s, _ in copies), max(step_s for _, step_s in copies)


def _trial(run: Run) -> Run:
    """A trial of `run`'s modeling: its first TRIAL_STEP_COUNT steps (a whole number of its
    samples; all of them where fewer), reported every TRIAL_INFO_STEP_COUNT, without dumps."""
    par_file = run.files["DATA/Par_file"].decode()
    steps_in_sample = _entry(par_file, "NTSTEP_BETWEEN_OUTPUT_SAMPLE")
    step_count = min(
        _entry(par_file, "NSTEP"), -(-TRIAL_STEP_COUNT // steps_in_sample) * steps_in_sample
    )
    par_file = _written(
        par_file,
        [
            ("NSTEP", step_count),
            ("NTSTEP_BETWEEN_OUTPUT_SEISMOS", step_count),
            ("NTSTEP_BETWEEN_OUTPUT_INFO", TRIAL_INFO_STEP_COUNT),
            ("output_wavefield_dumps", False),
        ],
    )
    return run.replace(
        files={**run.files, "DATA/Par_file": par_file.encode()},
        sample_count=step_count // steps_in_sample,
        frame_steps=(),
    )


def _entry(par_file: str, name: str) -> int:
    """The whole number `par_file` (a Par_file's text) gives `name`."""
    found = re.search(rf"^{name}\s*=\s*(\d+)", par_file, re.MULTILINE)
    if found is None:
        raise ValueError(f"The Par_file gives no {name}.")
    return int(found.group(1))


def _step_clock(folder: Path) -> list[tuple[int, float]]:
    """The time steps SPECFEM2D's solver reported in `folder`, each with its clock (s since its
    time loop began), in order. RuntimeError where it reported none."""
    log = (folder / f"{_SOLVER}.log").read_text(errors="replace")
    clock = [
        (int(step), float(seconds.replace("D", "E").replace("d", "e")))
        for step, seconds in _STEP_CLOCK.findall(log)
    ]
    if not clock:
        raise RuntimeError(f"SPECFEM2D's {_SOLVER} told no time step in {folder}.")
    return clock


def _on_gpu(run: Run, programs: Programs) -> bool:
    """Whether `programs` run `run` on a GPU: a CUDA build's, where the run can go there."""
    return programs.cuda and run.gpu_capable


def _kept_path(run: Run, programs: Programs) -> Path:
    """Where `run`'s seismograms are kept once `programs` have run it: in the cache's folder of
    their build and of the device they run it on, by its key."""
    device = "gpu" if _on_gpu(run, programs) else "cpu"
    return cache_folder() / "runs" / f"{programs.build_name}-{device}" / f"{run.key}.npy"


def _frames_path(kept_path: Path) -> Path:
    """Where the frames of the run whose seismograms are kept at `kept_path` are kept."""
    return kept_path.with_name(f"{kept_path.stem}{_FRAMES_SUFFIX}")


def _keep(
    run: Run,
    programs: Programs,
    kept_path: Path,
    stop: threading.Event | None,
    processes: int,
) -> None:
    """Run `run` with `programs` on `processes` (_in_scratch) and keep its seismograms at
    `kept_path`, and its frames (its dumps: _dumps) beside them where it has frames: each written
    whole or not at all, the seismograms last (a run is kept once they are)."""

    def kept(folder: Path) -> None:
        seismograms = _seismograms(folder, run)
        kept_path.parent.mkdir(parents=True, exist_ok=True)
        if run.frame_steps:
            points_m, frames = _dumps(folder, run, programs.mpi)
            with replacing(_frames_path(kept_path)) as partial, partial.open("wb") as out:
                np.savez(out, points_m=points_m, frames=frames)
        with replacing(kept_path) as partial, partial.open("wb") as out:
            np.save(out, np.asarray(seismograms, dtype=np.float32))

    _in_scratch(run, programs, stop, kept, processes)


def _dumps(folder: Path, run: Run, mpi: bool) -> tuple[np.ndarray, np.ndarray]:
    """`run`'s dumps in `folder` as SPECFEM2D wrote them: its points (n, 2; m) and their motion at
    each of its frame_steps (frames, n, 2), float32; where a build with Open MPI (`mpi`) ran it on
    one process (its NPROC in the folder, as launched: a split run modeled on one process too),
    whose points SPECFEM2D 8.1.0 writes padded with zeros to its elements' points, the points its
    solver tells alone (_GRID_POINT_COUNT). RuntimeError where it tells none."""
    points_m = np.fromfile(folder / _DUMP_POINTS_FILE, dtype="<f4").reshape(-1, 2)
    frames = np.stack(
        [
            np.fromfile(folder / _DUMP_FILE.format(step=step), dtype="<f4").reshape(-1, 2)
            for step in run.frame_steps
        ]
    )
    if not mpi or _entry((folder / "DATA" / "Par_file").read_text(), "NPROC") > 1:
        return points_m, frames
    told = _GRID_POINT_COUNT.search((folder / f"{_SOLVER}.log").read_text(errors="replace"))
    if told is None:
        raise RuntimeError(f"SPECFEM2D's {_SOLVER} told not its mesh's points in {folder}.")
    count = int(told.group(1))
    return points_m[:count], frames[:, :count]


def _kept_frames(kept_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """The frames of the run whose seismograms are kept at `kept_path`: its points (n, 2; m,
    float64) and their motion (frames, n, 2; float32), marked used now (the last to be trimmed)."""
    path = _frames_path(kept_path)
    os.utime(path)
    with np.load(path) as kept:
        return kept["points_m"].astype(np.float64), kept["frames"]


def _trim_kept_frames(own: set[Path]) -> None:
    """The frames kept (every build's and device's) dropped while they hold more than
    MAX_KEPT_FRAMES_BYTES, the least recently used first, their runs with them (the seismograms
    first: a run is never kept without its frames), but those at `own` (a call's)."""
    kept: list[tuple[int, int, Path]] = []
    for path in (cache_folder() / "runs").glob(f"*/*{_FRAMES_SUFFIX}"):
        try:
            status = path.stat()
        except FileNotFoundError:  # dropped meanwhile by another call
            continue
        kept.append((status.st_mtime_ns, status.st_size, path))
    total = sum(size for _, size, _ in kept)
    for _, size, path in sorted(kept):
        if total <= MAX_KEPT_FRAMES_BYTES:
            break
        if path in own:
            continue
        path.with_name(f"{path.name.removesuffix(_FRAMES_SUFFIX)}.npy").unlink(missing_ok=True)
        path.unlink(missing_ok=True)
        total -= size


def _in_scratch[R](
    run: Run,
    programs: Programs,
    stop: threading.Event | None,
    read: Callable[[Path], R],
    processes: int,
) -> R:
    """What `read` reads of `run` in the scratch folder `programs` ran it in on `processes`
    (_executed), the folder then removed; one whose run `read` refuses left for its logs."""
    folder = _executed(run, programs, stop, processes)
    try:
        result = read(folder)
    except BaseException:
        _left(folder)
        raise
    shutil.rmtree(folder)
    return result


def _executed(run: Run, programs: Programs, stop: threading.Event | None, processes: int) -> Path:
    """The scratch folder of its own `programs` ran `run` in, on `processes` (_execute); a run on
    several that stopped at its start (its solver at no time step: _stepped) run again in another,
    then on one process, warned with its log's end (_log_end), and, where its build may lack
    sigpipe's fix to SPECFEM2D's C-PML under attenuation, how to build it fixed. A folder a stop
    ended the programs in removed, one they failed in left for its logs (_left). RuntimeError
    before any, where a build with Open MPI finds no mpirun."""
    if programs.mpi and programs.folder is not None and not shutil.which(MPIRUN[0]):
        raise RuntimeError(
            "SPECFEM2D was built with Open MPI, whose mpirun is not on the PATH: install Open MPI "
            f"again, or build SPECFEM2D again without it (`{INSTALL_COMMAND}`)."
        )
    attempts = [processes, processes, 1] if processes > 1 else [1]
    while True:
        folder = _scratch(run)
        try:
            _execute(folder, run, programs, stop, attempts.pop(0))
        except Stopped:
            shutil.rmtree(folder)
            raise
        except RuntimeError:
            if not attempts or _stepped(folder):
                _left(folder)
                raise
            said = _log_end(folder)
            shutil.rmtree(folder)
            if attempts == [1]:
                unfixed = (
                    " A build without sigpipe's fix to its C-PML under attenuation stops so; "
                    f"`{INSTALL_COMMAND}` builds it fixed."
                    if not programs.cpml_attenuation_fix
                    else ""
                )
                warnings.warn(
                    f"SPECFEM2D stopped at its start twice on {processes} processes: this run is "
                    f"modeled on one process.{unfixed} The last lines of its log:\n{said}",
                    stacklevel=2,
                )
            continue
        except BaseException:
            _left(folder)
            raise
        return folder


def _scratch(run: Run) -> Path:
    """A scratch folder of its own under the cache, holding `run`'s files."""
    scratch_folder = cache_folder() / "scratch"
    scratch_folder.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=f"{run.key[:16]}.", dir=scratch_folder))
    for name, data in run.files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return folder


def _left(folder: Path) -> None:
    """A scratch folder a run failed in left for its logs: removed where it holds none."""
    if not any(folder.glob("*.log")):
        shutil.rmtree(folder)


def _log_end(folder: Path) -> str:
    """The last lines (_LOG_LINE_COUNT) of the log of the program that ran last in `folder`, as
    its failure quotes them: its solver's where it ran, else its mesher's."""
    log_path = folder / f"{_SOLVER}.log"
    if not log_path.is_file():
        log_path = folder / f"{_MESHER}.log"
    return "\n".join(log_path.read_text(errors="replace").splitlines()[-_LOG_LINE_COUNT:])


def _stepped(folder: Path) -> bool:
    """Whether SPECFEM2D's solver went past its start in `folder`: its log says a time step."""
    log_path = folder / f"{_SOLVER}.log"
    return log_path.is_file() and _STEP_LINE in log_path.read_text(errors="replace")


def _execute(
    folder: Path,
    run: Run,
    programs: Programs,
    stop: threading.Event | None,
    processes: int,
) -> None:
    """SPECFEM2D's mesher then solver (`programs`, in their folder or their image) in `folder`,
    which holds `run`'s files: the solver on `processes` (NPROC written in the folder's Par_file
    and the ground's files cut into the mesher's pieces where several: _split_ground), the mesher
    on one; on the GPU where the programs are a CUDA build's and the run can go there (GPU_MODE
    written there too). RuntimeError where a program fails (the serial build stops with status 0
    on an error, which it writes to OUTPUT_FILES/error_message*.txt); ended once `stop` is set
    (_ended: Stopped)."""
    (folder / "OUTPUT_FILES").mkdir(exist_ok=True)
    launched: list[tuple[str, str | int | float | bool]] = []
    if _on_gpu(run, programs):
        launched.append(("GPU_MODE", True))
    if processes > 1:
        launched.append(("NPROC", processes))
    if launched:
        par_file = folder / "DATA" / "Par_file"
        par_file.write_text(_written(par_file.read_text(), launched))
    environment = {**os.environ, "OMP_NUM_THREADS": "1"}
    if programs.mpi:
        environment |= MPI_ENVIRONMENT
    for program, program_processes in ((_MESHER, 1), (_SOLVER, processes)):
        check(stop)
        if program_processes > 1:
            _split_ground(folder, program_processes)
        log_path = folder / f"{program}.log"
        with log_path.open("wb") as out:
            process = subprocess.Popen(
                programs.command(program, folder, program_processes),
                cwd=folder,
                stdout=out,
                stderr=subprocess.STDOUT,
                env=environment,
            )
            status = _ended(process, stop)
        if status != 0 or any((folder / "OUTPUT_FILES").glob("error_message*.txt")):
            raise RuntimeError(
                f"SPECFEM2D's {program} failed (status {status}) in {folder}. Last lines of its "
                f"log:\n{_log_end(folder)}"
            )


def _split_ground(folder: Path, processes: int) -> None:
    """`folder`'s ground files (DATA/proc000000_*.bin, the whole mesh's) cut into each of
    `processes`' (DATA/proc{piece:06d}_*.bin, a record each): each piece's elements in the
    mesh's order, as the mesher numbers them there, by the pieces it wrote (_PARTITION_FILE).
    RuntimeError where it wrote none, or pieces that are not the ground's elements on each of
    `processes`."""
    partition_path = folder / _PARTITION_FILE
    if not partition_path.is_file():
        raise RuntimeError(
            f"SPECFEM2D's {_MESHER} wrote no {_PARTITION_FILE} in {folder}: its pieces are unknown."
        )
    words = partition_path.read_text(errors="replace").split()
    try:
        cell_data = words.index("CELL_DATA")
        element_count = int(words[cell_data + 1])
        first = words.index("LOOKUP_TABLE", cell_data) + 2  # after the table's name
        pieces = np.array(words[first : first + element_count], dtype=np.int64)
    except ValueError:
        pieces, element_count = np.empty(0, dtype=np.int64), -1
    if pieces.size != element_count or set(pieces.tolist()) != set(range(processes)):
        raise RuntimeError(
            f"SPECFEM2D's {_MESHER} cut the mesh into pieces other than {processes} in "
            f"{partition_path}."
        )
    for path in sorted((folder / "DATA").glob("proc000000_*.bin")):
        values = np.frombuffer(path.read_bytes()[4:-4], dtype="<f4")
        if values.size % element_count:
            raise RuntimeError(
                f"{path} holds no value for each of the mesh's {element_count} elements."
            )
        values = values.reshape(element_count, -1)
        for piece in range(processes):
            name = path.name.replace("proc000000", f"proc{piece:06d}", 1)
            path.with_name(name).write_bytes(_record(values[pieces == piece]))


def _seismograms(folder: Path, run: Run) -> np.ndarray:
    """`run`'s seismograms as SPECFEM2D wrote them in `folder` (stations, samples). RuntimeError
    where they are not all there, or where they grow at their end (_growth: unstable)."""
    seismograms_path = folder / _SEISMOGRAMS_FILE
    record = (
        np.fromfile(seismograms_path, dtype=np.float32)
        if seismograms_path.exists()
        else np.empty(0)
    )
    if record.size != run.station_count * run.sample_count:
        raise RuntimeError(
            f"SPECFEM2D wrote {record.size} samples in {folder}. Expected {run.station_count} "
            f"stations of {run.sample_count} samples."
        )
    record = record.reshape(run.station_count, run.sample_count)
    growth = _growth(record)
    if growth > MAX_GROWTH:
        raise RuntimeError(
            f"SPECFEM2D's run grows at its end, to {growth:.1f} times its RMS over the tenths "
            f"before. The C-PML is unstable on this ground. The run's files are in {folder}."
        )
    return record


def _ended(process: subprocess.Popen[bytes], stop: threading.Event | None) -> int:
    """`process`'s exit status once it ends; once `stop` is set, asked to end (SIGTERM, which
    Docker passes on to its container's program), killed where it has not within
    _TERMINATION_TIMEOUT_S, and Stopped raised."""
    while True:
        try:
            return process.wait(timeout=None if stop is None else POLL_INTERVAL_S)
        except subprocess.TimeoutExpired:
            if stop is not None and stop.is_set():
                process.terminate()
                try:
                    process.wait(timeout=_TERMINATION_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise Stopped() from None


def _growth(record: np.ndarray) -> float:
    """How much a record grows at its end: the RMS of its last tenth over the loudest of the
    COMPARED_TENTH_COUNT tenths before it, 0 where its last tenth is quieter than MIN_LOUDNESS
    times its loudest."""
    tenths = np.array_split(np.asarray(record, dtype=float), 10, axis=1)
    rms_values = np.array(
        [math.sqrt(float(np.mean(part**2))) if part.size else 0.0 for part in tenths]
    )
    if not rms_values[-1] > MIN_LOUDNESS * rms_values.max():
        return 0.0
    loudest_before = float(rms_values[-1 - COMPARED_TENTH_COUNT : -1].max())
    return math.inf if loudest_before == 0 else float(rms_values[-1] / loudest_before)


def mesh_files(mesh: Mesh) -> dict[str, bytes]:
    """`mesh`'s files (path in a run's folder: contents): as xmeshfem2D reads an external mesh
    (elements and nodes from 1, all of material 1), and its values as SPECFEM2D reads a model by
    the point (MODEL = gll)."""

    def rows(array: np.ndarray) -> str:
        return "".join(" ".join(map(str, row)) + "\n" for row in array.tolist())

    twos = np.full((len(mesh.axial_edges), 1), 2)
    axis_rows = np.hstack((mesh.axial_edges[:, :1] + 1, twos, mesh.axial_edges[:, 1:] + 1))
    twos = np.full((len(mesh.absorbing_edges), 1), 2)
    edge_rows = np.hstack(
        (
            mesh.absorbing_edges[:, :1] + 1,
            twos,
            mesh.absorbing_edges[:, 1:3] + 1,
            mesh.absorbing_edges[:, 3:],
        )
    )
    pml_rows = np.column_stack((mesh.pml_regions[:, 0] + 1, mesh.pml_regions[:, 1]))
    node_rows = "".join(f"{r!r} {z!r}\n" for r, z in mesh.node_positions_m.tolist())
    texts = {
        "DATA/mesh_file": f"{len(mesh.element_nodes)}\n{rows(mesh.element_nodes + 1)}",
        "DATA/nodes_coords_file": f"{len(mesh.node_positions_m)}\n{node_rows}",
        "DATA/materials_file": "1\n" * len(mesh.element_nodes),
        "DATA/free_surface_file": "0\n",
        "DATA/axial_elements_file": f"{len(axis_rows)}\n{rows(axis_rows)}",
        "DATA/absorbing_surface_file": f"{len(edge_rows)}\n{rows(edge_rows)}",
        "DATA/absorbing_cpml_file": f"{len(pml_rows)}\n{rows(pml_rows)}",
    }
    model = {
        f"DATA/proc000000_{name}.bin": _record(values)
        for name, values in zip(
            ("rho", "vp", "vs"),
            (
                mesh.densities_kg_per_m3,
                mesh.compressional_velocities_m_per_s,
                mesh.shear_velocities_m_per_s,
            ),
            strict=True,
        )
    }
    return {name: text.encode() for name, text in texts.items()} | model


def _record(values: np.ndarray) -> bytes:
    """`values` (elements, GLL_POINT_COUNT, GLL_POINT_COUNT: [eta][xi]) as one record of a
    Fortran unformatted file, as SPECFEM2D reads a model's: its byte count, the values in single
    precision (its CUSTOM_REAL), in the order of its (NGLLX, NGLLZ, nspec) array, the count
    again."""
    data = np.ascontiguousarray(values, dtype="<f4").tobytes()
    byte_count = np.array([len(data)], dtype="<i4").tobytes()
    return byte_count + data + byte_count
