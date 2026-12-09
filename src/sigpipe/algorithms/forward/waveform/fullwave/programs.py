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

A folder's release, commit and CUDA are read from the install command's record beside it
(BUILD_RECORD, in the folder's parent), else from a source build's own files there
(setup/version.fh, the Makefile); an image's from its labels. A build is named by its release
and commit where both are known, else by its programs' checksum or its image's ID
(Programs.build_name): the runs keep what a build makes under its name. A CUDA build runs only the
plane-strain runs with Stacey's boundaries on its GPU, the only runs SPECFEM2D runs there: the
others, the default C-PML's too, run on the CPU (runs.py warns of them)."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Literal

from sigpipe.objects.model import Model

# The release the runs' files are written for, and its commit.
SPECFEM2D_VERSION = "v8.1.0"
SPECFEM2D_COMMIT = "dc4b65367c46b957b3a82609944ef10159f58f93"
# The mesher and the solver.
PROGRAMS = ("xmeshfem2D", "xspecfem2D")
# The variable naming a folder of SPECFEM2D's programs, a build of one's own.
VARIABLE = "SIGPIPE_SPECFEM2D"
# Where the install command builds them (its bin) and its images.
INSTALL_FOLDER = Path.home() / ".local" / "share" / "sigpipe" / "specfem2d" / "8.1.0"
IMAGE = "sigpipe-specfem2d:8.1.0"
CUDA_IMAGE = f"{IMAGE}-cuda"
INSTALL_COMMAND = "python -m sigpipe.specfem2d install"
# The install command's record of a build, beside its bin: its release, commit and CUDA.
BUILD_RECORD = "sigpipe-specfem2d.json"
# An image's labels saying its build's release and commit (CUDA's images by their name).
VERSION_LABEL = "sigpipe.specfem2d.version"
COMMIT_LABEL = "sigpipe.specfem2d.commit"
# How long Docker is waited for to say whether it holds an image (s).
_DOCKER_TIMEOUT_S = 60.0

type ProgramsSource = Literal["variable", "installed", "path", "image"]


class ProgramsMissing(RuntimeError):
    """SPECFEM2D's programs are found nowhere: the message says how to install them."""


class Programs(Model):
    """SPECFEM2D's programs as found (find_programs): where (`source`: the folder SIGPIPE_SPECFEM2D
    names, the install command's, the PATH's, or the image), their `folder` (None in the image),
    the release (`version`, as v8.1.0) and the `commit` they were built from (None where
    unknown), whether they are built for NVIDIA's GPUs (`cuda`), and the build's name, under
    which the runs keep what it makes (`build_name`: its release and commit, as
    v8.1.0-dc4b653…, where both are known, so that a rebuild of a release keeps its runs; else
    sha256- and its programs' checksum or its image's ID)."""

    source: ProgramsSource
    folder: Path | None
    version: str | None
    commit: str | None
    cuda: bool
    build_name: str

    @property
    def image(self) -> str | None:
        """The image the programs are in (None in a folder)."""
        if self.source != "image":
            return None
        return CUDA_IMAGE if self.cuda else IMAGE

    def command(self, program: str, run_folder: Path) -> list[str]:
        """The command running `program` (one of PROGRAMS) on the run in `run_folder`, from
        there: the folder's program; or the image's, in a container that holds `run_folder` at
        /run, runs as the person running it (the files it writes theirs) on one thread, with the
        GPUs for a CUDA image, and passes a stop's SIGTERM on to the program."""
        if self.folder is not None:
            return [str(self.folder / program)]
        user = [] if sys.platform == "win32" else ["--user", f"{os.getuid()}:{os.getgid()}"]
        gpus = ["--gpus", "all"] if self.cuda else []
        return [
            "docker", "run", "--rm", "--init", *user, "--env", "OMP_NUM_THREADS=1",
            "--volume", f"{run_folder}:/run", "--workdir", "/run", *gpus, str(self.image), program,
        ]  # fmt: skip


class _BuildRecord(Model):
    """The install command's record of a build (BUILD_RECORD)."""

    version: str
    commit: str
    cuda: bool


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
                f"{VARIABLE} names {folder}, which does not hold {' and '.join(PROGRAMS)}: set it "
                f"to the folder holding them, or unset it to use `{INSTALL_COMMAND}`'s"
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
        f"SPECFEM2D is not found: install it with `{INSTALL_COMMAND}` (built on this system; "
        "--docker for an image, --cuda for NVIDIA's GPUs), or set "
        f"{VARIABLE} to the folder holding {' and '.join(PROGRAMS)}"
    )


def check() -> str:
    """What find_programs finds, in a line: SPECFEM2D's release and commit, where, and for the
    CPU or for NVIDIA's GPUs (and which runs go there). ProgramsMissing as find_programs'."""
    return describe(find_programs())


def describe(programs: Programs) -> str:
    """`programs` in a line: their release and commit, where, and for the CPU or the GPU."""
    where = {
        "variable": f"in {programs.folder} ({VARIABLE})",
        "installed": f"in {programs.folder} (the install command's)",
        "path": f"in {programs.folder} (on the PATH)",
        "image": f"in the Docker image {programs.image}",
    }[programs.source]
    device = (
        "NVIDIA CUDA: only plane-strain runs with Stacey's boundaries on the GPU "
        '(absorbing_boundary "stacey"), the others, the default C-PML\'s too, on the CPU '
        "(SPECFEM2D runs no other on a GPU)"
        if programs.cuda
        else "for the CPU"
    )
    return f"{_release(programs.version, programs.commit)} {where}, {device}"


def untested_warning(version: str | None, commit: str | None) -> str | None:
    """That a build of SPECFEM2D `version` at `commit` (None where unknown) is untested, in a
    sentence; None where it is the release the runs are written for (SPECFEM2D_VERSION at
    SPECFEM2D_COMMIT, or at a commit unknown)."""
    if version == SPECFEM2D_VERSION and commit in (None, SPECFEM2D_COMMIT):
        return None
    return (
        f"{_release(version, commit)} is untested: sigpipe's runs are written for "
        f"{_release(SPECFEM2D_VERSION, SPECFEM2D_COMMIT)}"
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
            f"Docker does not answer within {_DOCKER_TIMEOUT_S:g} s: start it, or install "
            f"SPECFEM2D on this system with `{INSTALL_COMMAND}`"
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
            build_name=_build_name(version, commit)
            or f"sha256-{inspected['Id'].removeprefix('sha256:')}",
        )
    said = answer.stderr.strip()
    if "no such image" in said.lower() or "image not known" in said.lower():
        return None
    raise RuntimeError(
        f"Docker does not answer ({said}): start it, or install SPECFEM2D on this system with "
        f"`{INSTALL_COMMAND}`"
    )


def _holds_programs(folder: Path) -> bool:
    """Whether `folder` holds every one of PROGRAMS, executable."""
    return all(os.access(folder / program, os.X_OK) for program in PROGRAMS)


def _in_folder(source: ProgramsSource, folder: Path) -> Programs:
    """The programs in `folder`, their release, commit and CUDA read beside it (the module says
    where), None where unknown."""
    record = folder.parent / BUILD_RECORD
    if record.is_file():
        built = _BuildRecord.model_validate_json(record.read_text(encoding="utf-8"))
        version, commit, cuda = built.version, built.commit, built.cuda
    else:
        versions = folder.parent / "setup" / "version.fh"
        text = versions.read_text(errors="replace") if versions.is_file() else ""
        makefile = folder.parent / "Makefile"
        made = makefile.read_text(errors="replace") if makefile.is_file() else ""
        version = _quoted(text, "git_package_version")
        commit = _quoted(text, "git_commit_version")
        cuda = re.search(r"^CUDA\s*=\s*yes\b", made, re.MULTILINE) is not None
    return Programs(
        source=source,
        folder=folder,
        version=version,
        commit=commit,
        cuda=cuda,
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
