"""SPECFEM2D built for sigpipe's runs by `python -m sigpipe.specfem2d install`: programs.py's
release (SPECFEM2D_VERSION at SPECFEM2D_COMMIT), or another, warned as untested and built only
into a folder of one's own; on this system into INSTALL_FOLDER, or a folder of one's own (found
where SIGPIPE_SPECFEM2D names its bin), by build.sh, which needs git, make, gfortran, a C and a
C++ compiler (and NVIDIA's nvcc for CUDA), installs no system package and says how to get what
it misses; or with Docker (`docker`) as the image IMAGE (CUDA_IMAGE for CUDA) by the Dockerfile
beside it, which runs the same script. On Linux, macOS (Homebrew's gfortran) and Windows in WSL;
CUDA for NVIDIA's GPUs only, built for the generation named (as in a Docker build, which has no
GPU), else for this machine's GPU's (nvidia-smi says it), on which SPECFEM2D runs only
plane-strain runs without C-PML: the others, the default C-PML's too, run on the CPU."""

import shutil
import subprocess
import warnings
from pathlib import Path

from sigpipe.algorithms.forward.waveform.fullwave import programs
from sigpipe.algorithms.forward.waveform.fullwave.programs import (
    SPECFEM2D_COMMIT,
    SPECFEM2D_VERSION,
)
from sigpipe.objects.forward.modeling import CUDA_IMAGE, IMAGE, Programs
from sigpipe.running.workers import core_count

BUILD_SCRIPT = Path(__file__).with_name("build.sh")
DOCKERFILE = Path(__file__).with_name("Dockerfile")
# NVIDIA's CUDA images a CUDA image is built on and runs on.
CUDA_BUILD_BASE = "nvidia/cuda:12.6.3-devel-ubuntu24.04"
CUDA_RUN_BASE = "nvidia/cuda:12.6.3-runtime-ubuntu24.04"
# SPECFEM2D's CUDA generations (its configure's --with-cuda), newest first, each by the oldest
# compute capability it runs on: its code is built for that architecture, with its PTX, which a
# newer GPU compiles for itself.
_GENERATIONS = (
    (9.0, "cuda12"),
    (8.0, "cuda11"),
    (7.5, "cuda10"),
    (7.0, "cuda9"),
    (6.0, "cuda8"),
    (5.2, "cuda7"),
    (3.7, "cuda6"),
    (3.5, "cuda5"),
    (3.0, "cuda4"),
)


def install(
    version: str = SPECFEM2D_VERSION,
    commit: str = SPECFEM2D_COMMIT,
    folder: Path | None = None,
    docker: bool = False,
    cuda: bool | str = False,
) -> Programs:
    """SPECFEM2D's `version` (a tag or a branch) built at `commit`, which build.sh checks it is at,
    the build's progress on the terminal: the programs built. Into `folder` (INSTALL_FOLDER by
    default; one elsewhere, their source "variable", is found where SIGPIPE_SPECFEM2D names its
    bin), or with `docker` as its image; for NVIDIA's GPUs where `cuda` is True (this machine's
    GPU's generation) or names the generation (cuda12, built without asking for a GPU). Another
    release than SPECFEM2D_VERSION at SPECFEM2D_COMMIT is warned as untested and built only into
    a folder of one's own: INSTALL_FOLDER and the images are the tested release's. ValueError,
    before anything is built, for a folder given with `docker`, a generation SPECFEM2D has not,
    or another release without a folder of one's own; RuntimeError where a tool is missing
    (build.sh says which, and how to get it), where `cuda` finds no NVIDIA GPU, or where the
    build fails."""
    generations = [name for _, name in _GENERATIONS]
    if docker and folder is not None:
        raise ValueError(
            "SPECFEM2D's image holds its own folder: a folder is given to a build on this system "
            "only, without docker"
        )
    if isinstance(cuda, str) and cuda not in generations:
        raise ValueError(
            f"SPECFEM2D has no CUDA generation {cuda!r}: its generations are "
            f"{', '.join(generations)}"
        )
    # A folder of one's own, absolute (build.sh installs from inside its clone); None for the
    # install command's.
    own_folder = None if folder is None else folder.expanduser().resolve()
    if own_folder == programs.INSTALL_FOLDER.resolve():
        own_folder = None
    untested = programs.untested_warning(version, commit)
    if untested is not None and own_folder is None:
        raise ValueError(
            f"{untested} Another release is built only into a folder of one's own (--folder, not "
            f"with --docker), found where {programs.VARIABLE} names its bin: the install "
            "command's folder and images are the tested release's."
        )
    if untested is not None:
        warnings.warn(untested, stacklevel=2)
    if isinstance(cuda, str):
        generation = cuda
    else:
        generation = cuda_generation(_gpu_capability()) if cuda else None
    if docker:
        image = _build_image(generation)
        built = programs.programs_in_image(image)
        where = f"the image {image}"
    else:
        folder = programs.INSTALL_FOLDER if own_folder is None else own_folder
        _build_here(version, commit, generation, folder)
        built = programs.programs_in_folder(folder)
        where = str(folder / "bin")
    if built is None:
        raise RuntimeError(f"SPECFEM2D's build ended without its programs in {where}")
    return built


def cuda_generation(capability: str) -> str:
    """SPECFEM2D's CUDA generation for a GPU of compute capability `capability` (as nvidia-smi
    says it, 8.6): the newest that runs on it. ValueError for a GPU older than any."""
    for oldest, generation in _GENERATIONS:
        if float(capability) >= oldest:
            return generation
    raise ValueError(
        f"A GPU of compute capability {capability} is older than SPECFEM2D runs on "
        f"({_GENERATIONS[-1][0]})"
    )


def _gpu_capability() -> str:
    """The compute capability of this machine's NVIDIA GPUs (the oldest's, where they differ), as
    nvidia-smi says it. RuntimeError where there is none."""
    if shutil.which("nvidia-smi") is None:
        raise RuntimeError(
            "A CUDA build is for NVIDIA's GPUs: nvidia-smi, the tool of NVIDIA's driver, is not "
            "found here"
        )
    answer = subprocess.run(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    capabilities = answer.stdout.split()
    if answer.returncode != 0 or not capabilities:
        raise RuntimeError(f"nvidia-smi finds no NVIDIA GPU here ({answer.stderr.strip()})")
    return min(capabilities, key=float)


def _build_here(version: str, commit: str, generation: str | None, folder: Path) -> None:
    """build.sh run for `version` at `commit` into `folder` (absolute: build.sh moves into its
    clone), for CUDA's `generation` if given."""
    if shutil.which("bash") is None:
        raise RuntimeError("build.sh needs bash: on Windows, install and run sigpipe in WSL")
    command = [
        "bash", str(BUILD_SCRIPT), "--prefix", str(folder),
        "--version", version, "--commit", commit,
        "--jobs", str(core_count() or 1),
        *(["--cuda", generation] if generation else []),
    ]  # fmt: skip
    status = subprocess.run(command, check=False).returncode
    if status != 0:
        raise RuntimeError(f"SPECFEM2D's build failed (build.sh's status {status}; it said why)")


def _build_image(generation: str | None) -> str:
    """The Dockerfile built into its image, for CUDA's `generation` on NVIDIA's images if given:
    the image's name."""
    if shutil.which("docker") is None:
        raise RuntimeError(
            "Docker is not found: install it (https://docs.docker.com/get-docker/), or build "
            "SPECFEM2D on this system, without --docker"
        )
    image = CUDA_IMAGE if generation else IMAGE
    arguments = [f"SPECFEM2D_VERSION={SPECFEM2D_VERSION}", f"SPECFEM2D_COMMIT={SPECFEM2D_COMMIT}"]
    if generation:
        arguments += [
            f"SPECFEM2D_CUDA={generation}",
            f"BUILD_BASE={CUDA_BUILD_BASE}",
            f"RUN_BASE={CUDA_RUN_BASE}",
        ]
    command = [
        "docker", "build", "--tag", image, "--file", str(DOCKERFILE),
        *(part for argument in arguments for part in ("--build-arg", argument)),
        str(DOCKERFILE.parent),
    ]  # fmt: skip
    status = subprocess.run(command, check=False).returncode
    if status != 0:
        raise RuntimeError(f"SPECFEM2D's image failed to build (Docker's status {status})")
    return image
