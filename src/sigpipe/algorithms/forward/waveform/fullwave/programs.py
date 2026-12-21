"""SPECFEM2D's programs, its mesher and its solver (PROGRAMS), which the full-wave runs execute
(algorithms.forward.waveform.fullwave.runs): the release the runs are written for
(SPECFEM2D_VERSION, at SPECFEM2D_COMMIT), and where the programs are found (find_programs), in this
order:

1. the folder SIGPIPE_SPECFEM2D names (a build of one's own, the install command's into a
   folder elsewhere too: another release is warned as untested);
2. the install command's folder, INSTALL_FOLDER's bin (`python -m sigpipe.specfem2d install`,
   algorithms.forward.waveform.fullwave.installing: built on this system);
3. the PATH;
4. the image the install command builds with Docker (`install --docker`): CUDA_IMAGE, built for
   NVIDIA's GPUs (`--cuda`), else IMAGE.

A folder's release, commit, CUDA and MPI are read from the install command's record beside it
(BUILD_RECORD, in the folder's parent), with whether its build has sigpipe's fix to SPECFEM2D's
C-PML under attenuation (build.sh's), else from a source build's own files there
(setup/version.fh, the Makefile); an image's from its labels. A build is named by its release
and commit where both are known, else by its programs' checksum or its image's ID
(Programs.build_name): the runs keep what a build models under its name. A CUDA build runs only the
plane-strain runs without C-PML (Stacey's boundaries, or free edges) on its GPU, the only runs
SPECFEM2D runs there: the others, the default C-PML's too, run on the CPU (runs.py warns of
them). A build with Open MPI (built so where its Fortran compiler is found and SPECFEM2D builds
with it: build.sh) runs each program under its mpirun, a run on the processes it is given (runs.py
says how)."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import warnings
from pathlib import Path

from sigpipe.objects.forward.modeling import CUDA_IMAGE, IMAGE, Programs, ProgramsSource
from sigpipe.objects.model import Model

# The release the runs' files are written for, and its commit.
SPECFEM2D_VERSION = "v8.1.0"
SPECFEM2D_COMMIT = "dc4b65367c46b957b3a82609944ef10159f58f93"
# The mesher and the solver.
PROGRAMS = ("xmeshfem2D", "xspecfem2D")
# The variable naming a folder of SPECFEM2D's programs, a build of one's own.
VARIABLE = "SIGPIPE_SPECFEM2D"
# Where the install command builds them (its bin; its images, IMAGE and CUDA_IMAGE, are named with
# Programs).
INSTALL_FOLDER = Path.home() / ".local" / "share" / "sigpipe" / "specfem2d" / "8.1.0"
INSTALL_COMMAND = "python -m sigpipe.specfem2d install"
# The install command's record of a build, beside its bin: its release, commit, CUDA and MPI, and
# whether it has sigpipe's fix to SPECFEM2D's C-PML under attenuation.
BUILD_RECORD = "sigpipe-specfem2d.json"
# An image's labels saying its build's release and commit, and whether it has Open MPI and
# sigpipe's fix to SPECFEM2D's C-PML under attenuation ("true"); CUDA's images by their name.
VERSION_LABEL = "sigpipe.specfem2d.version"
COMMIT_LABEL = "sigpipe.specfem2d.commit"
MPI_LABEL = "sigpipe.specfem2d.mpi"
FIX_LABEL = "sigpipe.specfem2d.cpml_attenuation_fix"
# How long Docker is waited for to say whether it holds an image (s).
_DOCKER_TIMEOUT_S = 60.0


class ProgramsMissing(RuntimeError):
    """SPECFEM2D's programs are found nowhere: the message says how to install them."""


class _BuildRecord(Model):
    """The install command's record of a build (BUILD_RECORD): a record written before builds
    could have Open MPI holds no `mpi`, its build serial; one written before sigpipe's fix to
    SPECFEM2D's C-PML under attenuation no `cpml_attenuation_fix`, not known."""

    version: str
    commit: str
    cuda: bool
    mpi: bool = False
    cpml_attenuation_fix: bool | None = None


def find_programs() -> Programs:
    """SPECFEM2D's programs, where they are found first (the module's order), those of another
    release than SPECFEM2D_VERSION, or of an unknown one, warned as untested. ProgramsMissing
    where they are found nowhere, or where SIGPIPE_SPECFEM2D names a folder without them;
    RuntimeError where Docker is installed but does not answer."""
    named = os.environ.get(VARIABLE)
    if named:
        folder = Path(named).expanduser()
        if not _holds_programs(folder):
            raise ProgramsMissing(
                f"{VARIABLE} names {folder}, which does not hold {' and '.join(PROGRAMS)}. Set it "
                f"to the folder that does, or unset it to use the build from `{INSTALL_COMMAND}`."
            )
        return _warned(_in_folder("variable", folder))
    installed = programs_in_folder(INSTALL_FOLDER)
    if installed is not None:
        return _warned(installed)
    found = [shutil.which(program) for program in PROGRAMS]
    folders = {Path(path).parent for path in found if path is not None}
    if None not in found and len(folders) == 1:
        return _warned(_in_folder("path", folders.pop()))
    for image in (CUDA_IMAGE, IMAGE):  # the one built for the GPU first
        in_image = programs_in_image(image)
        if in_image is not None:
            return _warned(in_image)
    raise ProgramsMissing(
        f"SPECFEM2D is not found. Install it with `{INSTALL_COMMAND}` (add --docker for an image "
        f"or --cuda for NVIDIA GPUs), or set {VARIABLE} to the folder with "
        f"{' and '.join(PROGRAMS)}."
    )


def check() -> str:
    """What find_programs finds, in a line: SPECFEM2D's release and commit, where, for the CPU or
    for NVIDIA's GPUs (and which runs go there), and whether a run can share cores (Open MPI).
    ProgramsMissing as find_programs'."""
    return describe(find_programs())


def describe(programs: Programs) -> str:
    """`programs` in a line: their release and commit, where, for the CPU or the GPU, with Open
    MPI or without, and where known without sigpipe's fix to SPECFEM2D's C-PML under
    attenuation."""
    where = {
        "variable": f"in {programs.folder} ({VARIABLE})",
        "installed": f"in {programs.folder} (from the install command)",
        "path": f"in {programs.folder} (on the PATH)",
        "image": f"in the Docker image {programs.image}",
    }[programs.source]
    device = (
        "A CUDA build for NVIDIA GPUs. The GPU runs only plane strain without C-PML "
        '(absorbing_boundary "stacey" or "none"). Other runs, the default C-PML included, use the '
        "CPU."
        if programs.cuda
        else "A CPU build."
    )
    cores = (
        "Built with Open MPI: a run can share the cores it is given."
        if programs.mpi
        else "Built without MPI: a core a run."
    )
    unfixed = (
        " Without sigpipe's fix to its C-PML under attenuation: a run with C-PML under "
        f"attenuation may stop at its start (`{INSTALL_COMMAND}` builds it fixed)."
        if programs.cpml_attenuation_fix is False
        else ""
    )
    return f"{_release(programs.version, programs.commit)} {where}. {device} {cores}{unfixed}"


def untested_warning(version: str | None, commit: str | None) -> str | None:
    """That a build of SPECFEM2D `version` at `commit` (None where unknown) is untested, in a
    sentence; None where it is the release the runs are written for (SPECFEM2D_VERSION at
    SPECFEM2D_COMMIT, or at a commit unknown)."""
    if version == SPECFEM2D_VERSION and commit in (None, SPECFEM2D_COMMIT):
        return None
    return (
        f"{_release(version, commit)} is untested. The runs are written for "
        f"{_release(SPECFEM2D_VERSION, SPECFEM2D_COMMIT)}."
    )


def programs_in_folder(folder: Path) -> Programs | None:
    """The programs installed into `folder` (its bin, the install command's record or a source
    build's files beside it), None where they are not there: in INSTALL_FOLDER the install
    command's (their source "installed"), elsewhere a build of one's own, found where
    SIGPIPE_SPECFEM2D names its bin ("variable")."""
    bin_folder = folder / "bin"
    if not _holds_programs(bin_folder):
        return None
    return _in_folder("installed" if folder == INSTALL_FOLDER else "variable", bin_folder)


def programs_in_image(image: str) -> Programs | None:
    """The programs in `image` (IMAGE, or CUDA_IMAGE for NVIDIA's GPUs), None where Docker is not
    installed or does not hold it. RuntimeError where Docker does not answer."""
    if shutil.which("docker") is None:
        return None
    try:
        answer = subprocess.run(
            ["docker", "image", "inspect", image],
            capture_output=True,
            text=True,
            timeout=_DOCKER_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"Docker does not answer within {_DOCKER_TIMEOUT_S:g} s. Start it, or install "
            f"SPECFEM2D on this system with `{INSTALL_COMMAND}`."
        ) from None
    if answer.returncode == 0:
        (inspected,) = json.loads(answer.stdout)
        labels = inspected["Config"].get("Labels") or {}
        version, commit = labels.get(VERSION_LABEL), labels.get(COMMIT_LABEL)
        return Programs(
            source="image",
            folder=None,
            version=version,
            commit=commit,
            cuda=image == CUDA_IMAGE,
            mpi=labels.get(MPI_LABEL) == "true",
            cpml_attenuation_fix=True if labels.get(FIX_LABEL) == "true" else None,
            build_name=_build_name(version, commit)
            or f"sha256-{inspected['Id'].removeprefix('sha256:')}",
        )
    said = answer.stderr.strip()
    if "no such image" in said.lower() or "image not known" in said.lower():
        return None
    raise RuntimeError(
        f"Docker does not answer ({said}). Start it, or install SPECFEM2D on this system with "
        f"`{INSTALL_COMMAND}`."
    )


def _holds_programs(folder: Path) -> bool:
    """Whether `folder` holds every one of PROGRAMS, executable."""
    return all(os.access(folder / program, os.X_OK) for program in PROGRAMS)


def _in_folder(source: ProgramsSource, folder: Path) -> Programs:
    """The programs in `folder`, their release, commit, CUDA and MPI read beside it (the module
    says where), and whether their build has sigpipe's fix (its record's), None where unknown."""
    record = folder.parent / BUILD_RECORD
    if record.is_file():
        built = _BuildRecord.model_validate_json(record.read_text(encoding="utf-8"))
        version, commit, cuda, mpi = built.version, built.commit, built.cuda, built.mpi
        cpml_attenuation_fix = built.cpml_attenuation_fix
    else:
        versions = folder.parent / "setup" / "version.fh"
        text = versions.read_text(errors="replace") if versions.is_file() else ""
        makefile = folder.parent / "Makefile"
        made = makefile.read_text(errors="replace") if makefile.is_file() else ""
        version = _quoted(text, "git_package_version")
        commit = _quoted(text, "git_commit_version")
        cuda = re.search(r"^CUDA\s*=\s*yes\b", made, re.MULTILINE) is not None
        mpi = re.search(r"^MPI\s*=\s*yes\b", made, re.MULTILINE) is not None
        cpml_attenuation_fix = None
    return Programs(
        source=source,
        folder=folder,
        version=version,
        commit=commit,
        cuda=cuda,
        mpi=mpi,
        cpml_attenuation_fix=cpml_attenuation_fix,
        build_name=_build_name(version, commit) or f"sha256-{_programs_checksum(folder)}",
    )


def _build_name(version: str | None, commit: str | None) -> str | None:
    """A build's name from its release and commit (`version`-`commit`), None unless both are
    known."""
    return f"{version}-{commit}" if version and commit else None


def _programs_checksum(folder: Path) -> str:
    """The SHA-256 of the SHA-256s of `folder`'s PROGRAMS, in their order."""
    checksum = hashlib.sha256()
    for program in PROGRAMS:
        with (folder / program).open("rb") as file:
            checksum.update(hashlib.file_digest(file, "sha256").digest())
    return checksum.hexdigest()


def _quoted(text: str, name: str) -> str | None:
    """The quoted value of the Fortran parameter `name` in `text`, None where it is not there or
    is SPECFEM2D's "unknown" (a build outside git)."""
    found = re.search(rf'\b{name}\s*=\s*"([^"]*)"', text)
    return found.group(1) if found and found.group(1) != "unknown" else None


def _release(version: str | None, commit: str | None) -> str:
    """A build's release and commit in words (SPECFEM2D v8.1.0 (dc4b653)), either None where
    unknown."""
    release = f"SPECFEM2D {version}" if version else "SPECFEM2D of an unknown release"
    return f"{release} ({commit[:7]})" if commit else release


def _warned(programs: Programs) -> Programs:
    """`programs`, warned where they are untested (untested_warning)."""
    said = untested_warning(programs.version, programs.commit)
    if said is not None:
        warnings.warn(said, stacklevel=3)
    return programs
