"""SPECFEM2D's programs (algorithms.forward.waveform.fullwave.programs and installing): found in
their order, their release checked, said by check, installed by the install command (the tested
release or another, into its folder or one's own, as an image, for CUDA's generation named or
found), and run in a folder or in the image; build.sh saying how to get what it misses. Programs,
Docker and bash are stand-ins on the PATH: SPECFEM2D itself is not needed."""

import json
import os
import re
import shutil
import subprocess
import sys
import time
import warnings
from collections.abc import Mapping
from pathlib import Path

import pytest
from specfem2d_fakes import LABELS, TESTED, executable, fake_docker, fake_programs, image_id

from sigpipe.algorithms.forward.waveform.fullwave import installing, programs
from sigpipe.algorithms.forward.waveform.fullwave.programs import (
    SPECFEM2D_COMMIT,
    SPECFEM2D_VERSION,
    ProgramsMissing,
    check,
    describe,
    find_programs,
    programs_in_folder,
    untested_warning,
)
from sigpipe.objects.forward.modeling import CUDA_IMAGE, IMAGE, MPIRUN, Programs
from sigpipe.specfem2d import main

# Another release than the tested one, as the install command's record says it, and as it is
# said untested.
OTHER = {"version": "v8.0.0", "commit": "0123456789abcdef", "cuda": False}
UNTESTED = (
    "SPECFEM2D v8.0.0 (0123456) is untested. The runs are written for SPECFEM2D v8.1.0 (dc4b653)."
)


def test_programs_are_found_in_their_order(nowhere: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    named = fake_programs(nowhere / "named" / "bin", TESTED)
    installed = fake_programs(nowhere / "installed" / "bin", TESTED)
    on_path = fake_programs(nowhere / "path" / "bin", TESTED)
    docker = fake_docker(nowhere / "docker", {IMAGE: LABELS})
    monkeypatch.setenv("PATH", f"{on_path}{os.pathsep}{docker}")
    monkeypatch.setenv(programs.VARIABLE, str(named))

    found = find_programs()
    assert (found.source, found.folder, found.version, found.commit, found.cuda) == (
        "variable",
        named,
        SPECFEM2D_VERSION,
        SPECFEM2D_COMMIT,
        False,
    )
    monkeypatch.delenv(programs.VARIABLE)
    assert (find_programs().source, find_programs().folder) == ("installed", installed)
    monkeypatch.setattr(programs, "INSTALL_FOLDER", nowhere / "removed")
    assert (find_programs().source, find_programs().folder) == ("path", on_path)
    monkeypatch.setenv("PATH", str(docker))
    image = find_programs()
    assert (image.source, image.folder, image.image, image.version) == (
        "image",
        None,
        IMAGE,
        SPECFEM2D_VERSION,
    )
    fake_docker(docker, {IMAGE: LABELS, CUDA_IMAGE: LABELS})
    assert find_programs().image == CUDA_IMAGE  # the image built for the GPU first


def test_a_build_is_named_by_its_release_and_commit_else_by_its_programs(
    nowhere: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The runs a build models are kept under its name (runs.py): rebuilt, a release keeps them; a
    # build of an unknown release is told apart by its programs' checksum, an image without labels
    # by its ID.
    known = fake_programs(nowhere / "known" / "bin", TESTED)
    monkeypatch.setenv(programs.VARIABLE, str(known))
    assert find_programs().build_name == f"{SPECFEM2D_VERSION}-{SPECFEM2D_COMMIT}"
    executable(known / "xspecfem2D", "exit 1")  # rebuilt
    assert find_programs().build_name == f"{SPECFEM2D_VERSION}-{SPECFEM2D_COMMIT}"
    first = fake_programs(nowhere / "first" / "bin")  # no record: an unknown release
    second = fake_programs(nowhere / "second" / "bin")

    def name(folder: Path) -> str:
        monkeypatch.setenv(programs.VARIABLE, str(folder))
        with pytest.warns(UserWarning, match="untested"):
            return find_programs().build_name

    first_name = name(first)
    assert re.fullmatch("sha256-[0-9a-f]{64}", first_name)
    assert name(second) == first_name  # the same programs
    executable(second / "xspecfem2D", "exit 1")
    assert name(second) != first_name
    monkeypatch.delenv(programs.VARIABLE)
    docker = fake_docker(nowhere / "docker", {IMAGE: LABELS})
    monkeypatch.setenv("PATH", str(docker))
    assert find_programs().build_name == f"{SPECFEM2D_VERSION}-{SPECFEM2D_COMMIT}"
    fake_docker(docker, {IMAGE: {}})  # an image of one's own, without labels
    with pytest.warns(UserWarning, match="untested"):
        assert find_programs().build_name == f"sha256-{image_id(IMAGE)}"


def test_nothing_found_says_how_to_install(nowhere: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ProgramsMissing, match=re.escape("python -m sigpipe.specfem2d install")):
        find_programs()
    monkeypatch.setenv("PATH", str(fake_docker(nowhere / "docker", {})))  # Docker, no image
    with pytest.raises(ProgramsMissing, match=re.escape("python -m sigpipe.specfem2d install")):
        find_programs()


def test_a_variable_naming_a_folder_without_the_programs_is_refused(
    nowhere: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_programs(nowhere / "installed" / "bin", TESTED)  # not taken in its place
    monkeypatch.setenv(programs.VARIABLE, str(nowhere / "elsewhere"))

    with pytest.raises(ProgramsMissing, match="SIGPIPE_SPECFEM2D names"):
        find_programs()


def test_a_folder_is_read_as_the_install_commands_or_as_ones_own(nowhere: Path) -> None:
    assert programs_in_folder(programs.INSTALL_FOLDER) is None  # nothing built
    fake_programs(programs.INSTALL_FOLDER / "bin", TESTED)
    own = fake_programs(nowhere / "own" / "bin", OTHER)

    installed = programs_in_folder(programs.INSTALL_FOLDER)
    elsewhere = programs_in_folder(nowhere / "own")

    assert installed is not None and elsewhere is not None
    assert (installed.source, installed.folder, installed.version) == (
        "installed",
        programs.INSTALL_FOLDER / "bin",
        SPECFEM2D_VERSION,
    )
    assert (elsewhere.source, elsewhere.folder, elsewhere.version, elsewhere.commit) == (
        "variable",
        own,
        "v8.0.0",
        "0123456789abcdef",
    )


def test_another_version_is_warned_as_untested(
    nowhere: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = fake_programs(nowhere / "specfem2d" / "bin")  # a source build: its own files
    (nowhere / "specfem2d" / "setup").mkdir()
    (nowhere / "specfem2d" / "setup" / "version.fh").write_text(
        '  character(len=*), parameter :: git_package_version = "v8.0.0"\n'
        '  character(len=*), parameter :: git_commit_version = "0123456789abcdef"\n'
    )
    (nowhere / "specfem2d" / "Makefile").write_text("CUDA = no\n")
    monkeypatch.setenv(programs.VARIABLE, str(built))

    with pytest.warns(UserWarning, match=re.escape(UNTESTED)):
        found = find_programs()
    assert (found.version, found.commit, found.cuda) == ("v8.0.0", "0123456789abcdef", False)


def test_a_release_is_said_untested_unless_it_is_the_tested_one() -> None:
    assert untested_warning(SPECFEM2D_VERSION, SPECFEM2D_COMMIT) is None
    assert untested_warning(SPECFEM2D_VERSION, None) is None  # its commit unknown
    assert untested_warning("v8.0.0", "0123456789abcdef") == UNTESTED
    assert untested_warning(None, None) == (
        "SPECFEM2D of an unknown release is untested. The runs are written for "
        "SPECFEM2D v8.1.0 (dc4b653)."
    )


def test_check_says_where_which_version_and_gpu(nowhere: Path) -> None:
    folder = fake_programs(nowhere / "installed" / "bin", TESTED | {"cuda": True})

    said = check()

    assert said.startswith(f"SPECFEM2D v8.1.0 (dc4b653) in {folder} (from the install command).")
    assert "A CUDA build for NVIDIA GPUs. The GPU runs only plane strain without C-PML" in said
    assert "Other runs, the default C-PML included, use the CPU." in said
    assert said.endswith("Built without MPI: a core a run.")
    fake_programs(folder, TESTED | {"mpi": True})
    assert check().endswith("Built with Open MPI: a run can share the cores it is given.")


def test_docker_not_answering_is_an_error_naming_it(
    nowhere: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refusal = "Cannot connect to the Docker daemon. Is the docker daemon running?"
    monkeypatch.setenv("PATH", str(fake_docker(nowhere / "docker", {}, refusal)))

    with pytest.raises(RuntimeError, match=r"Docker does not answer \(Cannot connect"):
        find_programs()


def test_docker_hanging_is_an_error_naming_it_never_a_wait(
    nowhere: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executable(nowhere / "docker" / "docker", "exec /bin/sleep 5")  # a daemon that never answers
    monkeypatch.setenv("PATH", str(nowhere / "docker"))
    monkeypatch.setattr(programs, "_DOCKER_TIMEOUT_S", 0.2)
    started = time.monotonic()

    with pytest.raises(RuntimeError, match=r"Docker does not answer within 0\.2 s"):
        find_programs()
    assert time.monotonic() - started < 3.0


def test_an_image_runs_each_program_in_a_container_on_the_run_folder() -> None:
    image = Programs(
        source="image",
        folder=None,
        version=None,
        commit=None,
        cuda=False,
        mpi=False,
        cpml_attenuation_fix=None,
        build_name="an image",
    )
    user = f"{os.getuid()}:{os.getgid()}"

    assert image.command("xspecfem2D", Path("/runs/one")) == [
        "docker", "run", "--rm", "--init", "--user", user, "--env", "OMP_NUM_THREADS=1",
        "--volume", "/runs/one:/run", "--workdir", "/run", IMAGE, "xspecfem2D",
    ]  # fmt: skip
    on_gpu = image.replace(cuda=True).command("xspecfem2D", Path("/runs/one"))
    assert on_gpu[-4:] == ["--gpus", "all", CUDA_IMAGE, "xspecfem2D"]
    folder = image.replace(source="path", folder=Path("/opt/bin"))
    assert folder.command("xmeshfem2D", Path("/runs/one")) == ["/opt/bin/xmeshfem2D"]


def test_an_mpi_build_runs_each_program_under_mpirun() -> None:
    built = Programs(
        source="path",
        folder=Path("/opt/bin"),
        version=None,
        commit=None,
        cuda=False,
        mpi=True,
        cpml_attenuation_fix=None,
        build_name="a build",
    )
    run_folder = Path("/runs/one")

    assert built.command("xspecfem2D", run_folder, 4) == [
        *MPIRUN, "-np", "4", "/opt/bin/xspecfem2D",
    ]  # fmt: skip
    assert built.command("xmeshfem2D", run_folder) == [*MPIRUN, "-np", "1", "/opt/bin/xmeshfem2D"]
    assert MPIRUN == ("mpirun", "--bind-to", "none", "--oversubscribe")
    image = built.replace(source="image", folder=None).command("xspecfem2D", run_folder, 4)
    assert image[image.index("--volume") - 8 : image.index("--volume")] == [
        "--env", "OMPI_ALLOW_RUN_AS_ROOT=1", "--env", "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1",
        "--env", "HWLOC_LIBXML=0", "--shm-size", "1g",
    ]  # fmt: skip
    assert image[image.index(IMAGE) :] == [IMAGE, *MPIRUN, "-np", "4", "xspecfem2D"]
    with pytest.raises(ValueError, match="without MPI"):
        built.replace(mpi=False).command("xspecfem2D", run_folder, 2)


def test_build_script_says_how_to_get_a_compiler(tmp_path: Path) -> None:
    def build(path: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["/bin/bash", str(installing.BUILD_SCRIPT), "--prefix", str(tmp_path / "out"),
             "--version", SPECFEM2D_VERSION, "--commit", SPECFEM2D_COMMIT, *arguments],
            env={"PATH": str(path), "HOME": str(tmp_path)}, capture_output=True, text=True,
            check=False,
        )  # fmt: skip

    (tmp_path / "empty").mkdir()
    assert "not on the PATH: gfortran make git gcc g++." in build(tmp_path / "empty").stderr
    for tool in ("gcc", "make", "git", "gfortran"):
        executable(tmp_path / "tools" / tool, "exit 0")
    without_cxx = build(tmp_path / "tools")  # SPECFEM2D's configure checks a C++ compiler too
    assert without_cxx.returncode == 2
    assert "not on the PATH: g++." in without_cxx.stderr
    assert "sudo apt install gfortran gcc g++ make git" in without_cxx.stderr
    assert "sudo dnf install gcc-gfortran gcc gcc-c++ make git" in without_cxx.stderr
    (tmp_path / "tools" / "gfortran").unlink()
    executable(tmp_path / "tools" / "clang++", "exit 0")  # macOS's
    without_gfortran = build(tmp_path / "tools")
    assert without_gfortran.returncode == 2
    assert "not on the PATH: gfortran." in without_gfortran.stderr
    assert "brew install gcc" in without_gfortran.stderr
    executable(tmp_path / "tools" / "gfortran", "exit 0")
    without_nvcc = build(tmp_path / "tools", "--cuda", "cuda11")
    assert without_nvcc.returncode == 2 and "nvcc" in without_nvcc.stderr
    assert not (tmp_path / "out").exists()


def test_build_script_says_the_clone_is_not_at_the_commit_given(tmp_path: Path) -> None:
    for tool in ("gcc", "g++", "make", "gfortran"):
        executable(tmp_path / "tools" / tool, "exit 0")
    executable(  # a clone of SPECFEM2D's release at another commit
        tmp_path / "tools" / "git",
        'case "$*" in\n'
        '  *" clone "*) for last; do :; done; mkdir -p "$last" ;;\n'
        "  *rev-parse*) echo 0123456789abcdef ;;\n"
        "esac",
    )

    built = subprocess.run(
        ["/bin/bash", str(installing.BUILD_SCRIPT), "--prefix", str(tmp_path / "out"),
         "--version", SPECFEM2D_VERSION, "--commit", SPECFEM2D_COMMIT],
        env={"PATH": f"{tmp_path / 'tools'}{os.pathsep}/usr/bin{os.pathsep}/bin",
             "HOME": str(tmp_path), "TMPDIR": str(tmp_path)},
        capture_output=True, text=True, check=False,
    )  # fmt: skip

    assert built.returncode == 1
    assert (
        f"SPECFEM2D's {SPECFEM2D_VERSION} is at 0123456789abcdef, not at the commit given "
        f"({SPECFEM2D_COMMIT})"
    ) in built.stderr
    assert not (tmp_path / "out").exists()


# The system's tools build.sh and its stand-ins use, linked into a folder of their own: a PATH
# without the system's folders, which may hold Open MPI.
SYSTEM_TOOLS = ("cat", "chmod", "cp", "dirname", "grep", "mkdir", "mktemp", "rm", "tail", "touch")


def _fixed_code() -> list[str]:
    """The lines of SPECFEM2D's code build.sh's fix holds as its context (its patch's lines
    beginning with a space), as the file it fixes has them."""
    patch = installing.BUILD_SCRIPT.read_text().split("<< 'FIX'\n")[1].split("\nFIX\n")[0]
    return [line[1:] for line in patch.splitlines() if line.startswith(" ")]


def _build(
    tmp_path: Path,
    mpirun_says: str | None,
    mpi_build_fails: bool = False,
    fix_applies: bool = True,
    mpicc_says: str | None = None,
    strict_whitespace: bool = False,
) -> subprocess.CompletedProcess[str]:
    """build.sh run with stand-ins for its tools: compilers that do nothing, a make that writes its
    arguments into make.log (a line a call) and makes the programs (where `mpi_build_fails`, not
    once configured with Open MPI: its link fails), a git that writes its arguments into git.log,
    the patch it is given to apply into applied.patch (failing where not `fix_applies`), and whose
    clone holds a configure writing its arguments into configure.log (a line each, then "--"); and
    where `mpirun_says` gives what its --version prints, Open MPI's Fortran compiler and an mpirun
    saying it, and where `mpicc_says` gives the folders its --showme:incdirs prints, Open MPI's C
    compiler. Where `strict_whitespace`, the clone also holds the code the fix changes (its
    context: _fixed_code), which git itself patches as a person's settings may have it apply:
    refusing lines indented with spaces."""
    tools = tmp_path / "tools"
    for tool in ("gcc", "g++", "gfortran"):
        executable(tools / tool, "exit 0")
    failing = (
        'grep -q -- --with-mpi configured && echo "undefined reference to mpi_init_" && exit 2\n'
    )
    executable(
        tools / "make",
        f'echo "$*" >> "{tmp_path / "make.log"}"\n'
        + (failing if mpi_build_fails else "")
        + "mkdir -p bin && touch bin/xmeshfem2D bin/xspecfem2D",
    )
    log = tmp_path / "configure.log"
    configure = (
        f'#!/bin/sh\\nfor arg; do echo "$arg" >> "{log}"; done\\necho -- >> "{log}"\\n'
        'for arg; do echo "$arg"; done > configured\\n'
    )
    code = tmp_path / "prepare_attenuation.f90"
    code.write_text("".join(f"{line}\n" for line in _fixed_code()))
    cloned_code = f'mkdir -p "$last/src/specfem2D"; cp "{code}" "$last/src/specfem2D/"'
    applied = (
        f"exec {shutil.which('git')} -c core.whitespace=indent-with-non-tab "
        '-c apply.whitespace=error "$@"'
        if strict_whitespace
        else f'cat > "{tmp_path / "applied.patch"}"{"" if fix_applies else "; exit 1"}'
    )
    executable(
        tools / "git",
        f'echo "$*" >> "{tmp_path / "git.log"}"\n'
        'case "$*" in\n'
        f'  *" clone "*) for last; do :; done; mkdir -p "$last"; printf \'{configure}\' '
        f'> "$last/configure"; chmod +x "$last/configure"; {cloned_code} ;;\n'
        f"  *rev-parse*) echo {SPECFEM2D_COMMIT} ;;\n"
        f"  apply*) {applied} ;;\n"
        "esac",
    )
    if mpirun_says is not None:
        executable(tools / "mpif90", "exit 0")
        executable(tools / "mpirun", f'echo "{mpirun_says}"')
    if mpicc_says is not None:
        executable(tools / "mpicc", f'[ "$1" = --showme:incdirs ] && echo "{mpicc_says}"')
    system = tmp_path / "system"
    system.mkdir()
    for tool in SYSTEM_TOOLS:
        found = shutil.which(tool)
        assert found is not None, f"{tool} is not on this system"
        (system / tool).symlink_to(found)
    return subprocess.run(
        ["/bin/bash", str(installing.BUILD_SCRIPT), "--prefix", str(tmp_path / "out"),
         "--version", SPECFEM2D_VERSION, "--commit", SPECFEM2D_COMMIT],
        env={"PATH": f"{tools}{os.pathsep}{system}", "HOME": str(tmp_path),
             "TMPDIR": str(tmp_path)},
        capture_output=True, text=True, check=False,
    )  # fmt: skip


def test_build_script_builds_with_open_mpi_where_its_compiler_is_found(tmp_path: Path) -> None:
    built = _build(tmp_path, "mpirun (Open MPI) 5.0.11")

    assert built.returncode == 0, built.stderr
    configured = (tmp_path / "configure.log").read_text().splitlines()
    assert "--with-mpi" in configured
    assert "MPIFC=mpif90" in configured
    assert "CC=gcc -std=gnu17" in configured  # the SCOTCH it bundles, C older than C23
    # no MPI_INC where Open MPI's C compiler says no folder: configure looks where mpif90 says
    assert not [arg for arg in configured if arg.startswith("MPI_INC=")]
    assert json.loads((tmp_path / "out" / programs.BUILD_RECORD).read_text()) == {
        "version": SPECFEM2D_VERSION,
        "commit": SPECFEM2D_COMMIT,
        "cuda": False,
        "mpi": True,
        "cpml_attenuation_fix": True,
    }


def test_build_script_tells_configure_where_open_mpis_c_header_is(tmp_path: Path) -> None:
    folder = "/usr/lib/x86_64-linux-gnu/openmpi/include"  # Debian's
    built = _build(tmp_path, "mpirun (Open MPI) 5.0.7", mpicc_says=f"{folder} {folder}/openmpi")

    assert built.returncode == 0, built.stderr
    # configure looks for mpi.h where Open MPI's Fortran compiler says, which on Debian says none.
    configured = (tmp_path / "configure.log").read_text().splitlines()
    assert f"MPI_INC={folder} {folder}/openmpi" in configured


@pytest.mark.parametrize("mpirun_says", [None, "HYDRA build details:"], ids=["none", "mpich"])
def test_build_script_builds_a_core_a_run_without_open_mpi(
    tmp_path: Path, mpirun_says: str | None
) -> None:
    built = _build(tmp_path, mpirun_says)

    assert built.returncode == 0, built.stderr
    configured = (tmp_path / "configure.log").read_text().splitlines()
    assert "--with-mpi" not in configured
    assert "CC=gcc" in configured
    assert json.loads((tmp_path / "out" / programs.BUILD_RECORD).read_text())["mpi"] is False
    assert (
        "Open MPI not found: a run takes one core. To share cores, install Open MPI (sigpipe's "
        "README says how), then run the install again." in built.stdout
    )


def test_build_script_builds_a_core_a_run_where_its_build_with_open_mpi_fails(
    tmp_path: Path,
) -> None:
    built = _build(tmp_path, "mpirun (Open MPI) 5.0.11", mpi_build_fails=True)

    assert built.returncode == 0, built.stderr
    with_mpi, without, _ = (tmp_path / "configure.log").read_text().split("\n--\n")
    assert "--with-mpi" in with_mpi.splitlines()
    assert without.splitlines() == ["FC=gfortran", "CC=gcc"]  # as where Open MPI is not found
    assert (tmp_path / "make.log").read_text().splitlines() == ["-j 1 xmeshfem2D xspecfem2D"] * 2
    assert "clean -fdxq" in (tmp_path / "git.log").read_text().splitlines()  # its first build gone
    assert "building with Open MPI failed" in built.stderr
    assert "undefined reference to mpi_init_" in built.stderr  # why, its output's end
    assert "building it again without Open MPI: a run takes one core." in built.stdout
    assert json.loads((tmp_path / "out" / programs.BUILD_RECORD).read_text())["mpi"] is False


def test_build_script_fixes_specfem2d_before_configuring_it(tmp_path: Path) -> None:
    built = _build(tmp_path, "mpirun (Open MPI) 5.0.11")

    assert built.returncode == 0, built.stderr
    git_calls = (tmp_path / "git.log").read_text().splitlines()
    assert [call for call in git_calls if call.startswith("apply")]
    fix = (tmp_path / "applied.patch").read_text().splitlines()
    assert "+++ b/src/specfem2D/prepare_attenuation.f90" in fix
    # Each C-PML point's own relaxation rates, set ahead of every region's branch (SPECFEM2D sets
    # them in its corners' only).
    code = [line[1:].strip() for line in fix]
    ahead = code[
        code.index("if (ATTENUATION_VISCOELASTIC) then") + 1 : code.index(
            "if (region_CPML(ispec) == CPML_XZ) then"
        )
    ]
    assert "tauinvnu(i_sls) = inv_tau_sigma_nu1(i,j,ispec,i_sls)" in ahead
    assert "tauinvnu(i_sls+N_SLS) = inv_tau_sigma_nu2(i,j,ispec,i_sls)" in ahead
    said = built.stdout.splitlines()
    steps = [
        next(at for at, line in enumerate(said) if line.startswith(f"build.sh: {step}"))
        for step in ("cloning", "fixing", "configuring")
    ]
    assert steps == sorted(steps)


def test_build_script_builds_a_release_its_fix_does_not_apply_to_without_it(
    tmp_path: Path,
) -> None:
    built = _build(tmp_path, "mpirun (Open MPI) 5.0.11", fix_applies=False)

    assert built.returncode == 0, built.stderr
    assert (tmp_path / "out" / "bin" / "xspecfem2D").is_file()
    assert (
        f"build.sh: the fix does not apply to SPECFEM2D {SPECFEM2D_VERSION}: built without it, a "
        "run with C-PML under attenuation may stop at its start." in built.stdout
    )
    record = json.loads((tmp_path / "out" / programs.BUILD_RECORD).read_text())
    assert record["cpml_attenuation_fix"] is False


def test_build_script_applies_its_fix_whatever_gits_whitespace_settings(tmp_path: Path) -> None:
    # git itself patching, refusing lines indented with spaces, as a person's settings may say
    built = _build(tmp_path, "mpirun (Open MPI) 5.0.11", strict_whitespace=True)

    assert built.returncode == 0, built.stderr
    assert "the fix does not apply" not in built.stdout
    record = json.loads((tmp_path / "out" / programs.BUILD_RECORD).read_text())
    assert record["cpml_attenuation_fix"] is True


def test_a_build_says_where_it_lacks_sigpipes_fix(
    nowhere: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def found(name: str, record: Mapping[str, object]) -> Programs:
        built = programs_in_folder(fake_programs(nowhere / name / "bin", record).parent)
        assert built is not None
        return built

    fixed = found("fixed", TESTED | {"cpml_attenuation_fix": True})
    unfixed = found("unfixed", TESTED | {"cpml_attenuation_fix": False})
    before = found("before", TESTED)  # a record written before the fix: not known

    assert [built.cpml_attenuation_fix for built in (fixed, unfixed, before)] == [True, False, None]
    lacking = "Without sigpipe's fix to its C-PML under attenuation"
    assert lacking in describe(unfixed)
    assert lacking not in describe(fixed)
    assert lacking not in describe(before)
    docker = fake_docker(nowhere / "docker", {IMAGE: LABELS | {programs.FIX_LABEL: "true"}})
    monkeypatch.setenv("PATH", str(docker))
    image = programs.programs_in_image(IMAGE)
    assert image is not None and image.cpml_attenuation_fix is True
    fake_docker(docker, {IMAGE: LABELS})  # an image from before: not known
    image = programs.programs_in_image(IMAGE)
    assert image is not None and image.cpml_attenuation_fix is None


def test_a_build_says_whether_its_runs_share_cores(
    nowhere: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with_mpi = programs_in_folder(
        fake_programs(nowhere / "mpi" / "bin", TESTED | {"mpi": True}).parent
    )
    before_mpi = programs_in_folder(fake_programs(nowhere / "before" / "bin", TESTED).parent)
    assert with_mpi is not None and with_mpi.mpi
    assert before_mpi is not None and not before_mpi.mpi  # a record from before: serial
    for said, split in (("yes", True), ("no", False)):  # a source build: its Makefile says
        source = nowhere / f"source-{said}"
        fake_programs(source / "bin")
        (source / "setup").mkdir()
        (source / "setup" / "version.fh").write_text(
            f'  character(len=*), parameter :: git_package_version = "{SPECFEM2D_VERSION}"\n'
            f'  character(len=*), parameter :: git_commit_version = "{SPECFEM2D_COMMIT}"\n'
        )
        (source / "Makefile").write_text(f"CUDA = no\nMPI = {said}\n")
        built = programs_in_folder(source)
        assert built is not None and built.mpi is split
    docker = fake_docker(nowhere / "docker", {IMAGE: LABELS | {programs.MPI_LABEL: "true"}})
    monkeypatch.setenv("PATH", str(docker))
    image = programs.programs_in_image(IMAGE)
    assert image is not None and image.mpi
    fake_docker(docker, {IMAGE: LABELS})  # an image from before: serial
    image = programs.programs_in_image(IMAGE)
    assert image is not None and not image.mpi


@pytest.fixture
def build_log(nowhere: Path) -> Path:
    """The file a bash on the PATH writes the arguments it is given into, one a line: build.sh's,
    which it does not run."""
    log = nowhere / "build.log"
    bash = nowhere / "empty" / "bash"
    bash.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "from pathlib import Path\n"
        f"Path({str(log)!r}).write_text('\\n'.join(sys.argv[1:]))\n"
    )
    bash.chmod(0o755)
    return log


def test_install_builds_on_this_system_into_its_folder(build_log: Path) -> None:
    folder = programs.INSTALL_FOLDER
    fake_programs(folder / "bin", TESTED)  # as if it built them

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the tested release, not warned
        installed = installing.install()

    assert (installed.source, installed.folder) == ("installed", folder / "bin")
    asked = build_log.read_text().splitlines()
    assert asked[0] == str(installing.BUILD_SCRIPT)
    assert asked[1:7] == ["--prefix", str(folder), "--version", SPECFEM2D_VERSION, "--commit",
                          SPECFEM2D_COMMIT]  # fmt: skip
    assert "--cuda" not in asked


def test_another_release_is_built_into_a_folder_of_ones_own_warned_as_untested(
    nowhere: Path, build_log: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    own = fake_programs(nowhere / "own" / "bin", OTHER)

    with pytest.warns(UserWarning, match=re.escape(UNTESTED)):
        installed = installing.install(
            version="v8.0.0", commit="0123456789abcdef", folder=nowhere / "own"
        )

    assert (installed.source, installed.folder, installed.version) == ("variable", own, "v8.0.0")
    assert build_log.read_text().splitlines()[1:7] == [
        "--prefix", str(nowhere / "own"), "--version", "v8.0.0", "--commit", "0123456789abcdef",
    ]  # fmt: skip
    monkeypatch.setenv(programs.VARIABLE, str(own))
    with pytest.warns(UserWarning, match=re.escape(UNTESTED)):
        assert find_programs().folder == own


def test_another_release_is_refused_the_tested_ones_folder_and_images(
    nowhere: Path, build_log: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docker = fake_docker(nowhere / "docker", {IMAGE: LABELS, CUDA_IMAGE: LABELS})
    monkeypatch.setenv("PATH", f"{nowhere / 'empty'}{os.pathsep}{docker}")
    (nowhere / "link").symlink_to(programs.INSTALL_FOLDER)  # a folder resolving to it
    refused = re.escape(f"{UNTESTED} Another release is built only into a folder of one's own")

    with pytest.raises(ValueError, match=refused):
        installing.install(version="v8.0.0", commit="0123456789abcdef")
    with pytest.raises(ValueError, match=refused):
        installing.install(version="v8.0.0", commit="0123456789abcdef", folder=nowhere / "link")
    with pytest.raises(ValueError, match=refused):
        installing.install(version="v8.0.0", commit="0123456789abcdef", docker=True)
    with pytest.raises(ValueError, match=refused):
        installing.install(version="v8.0.0", commit="0123456789abcdef", docker=True, cuda="cuda12")

    assert not build_log.exists() and not (docker / "docker.log").exists()  # nothing built


def test_a_folder_elsewhere_is_found_through_the_variable_the_command_says(
    nowhere: Path,
    build_log: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    own = fake_programs(nowhere / "own" / "bin", TESTED)
    monkeypatch.chdir(nowhere)

    installed = installing.install(folder=Path("own"))

    assert (installed.source, installed.folder) == ("variable", own)
    # Made absolute: build.sh installs from inside its clone.
    assert build_log.read_text().splitlines()[1:3] == ["--prefix", str(nowhere / "own")]
    assert main(["install", "--folder", "own"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"SPECFEM2D v8.1.0 (dc4b653) in {own} (SIGPIPE_SPECFEM2D). A CPU build. Built without "
        "MPI: a core a run.",
        f"Set SIGPIPE_SPECFEM2D to {own} for sigpipe's runs to find it",
    ]
    monkeypatch.setenv(programs.VARIABLE, str(own))
    assert find_programs().folder == own


def test_install_with_docker_builds_its_image(
    nowhere: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docker = fake_docker(nowhere / "docker", {IMAGE: LABELS, CUDA_IMAGE: LABELS})
    monkeypatch.setenv("PATH", str(docker))

    def built() -> list[str]:
        """The arguments of the last image Docker was asked to build."""
        log = (docker / "docker.log").read_text().splitlines()
        return [line for line in log if line.startswith("build ")][-1].split()

    installed = installing.install(docker=True)

    assert installed.image == IMAGE
    assert built()[:3] == ["build", "--tag", IMAGE]
    assert f"SPECFEM2D_VERSION={SPECFEM2D_VERSION}" in built()
    assert f"SPECFEM2D_COMMIT={SPECFEM2D_COMMIT}" in built()
    assert built()[-1] == str(installing.DOCKERFILE.parent)
    installing.install(docker=True, cuda="cuda12")  # no nvidia-smi here
    assert built()[:3] == ["build", "--tag", CUDA_IMAGE]
    assert {
        f"SPECFEM2D_VERSION={SPECFEM2D_VERSION}", f"SPECFEM2D_COMMIT={SPECFEM2D_COMMIT}",
        "SPECFEM2D_CUDA=cuda12", f"BUILD_BASE={installing.CUDA_BUILD_BASE}",
        f"RUN_BASE={installing.CUDA_RUN_BASE}",
    } <= set(built())  # fmt: skip


def test_a_cuda_build_is_made_for_the_gpus_generation(
    nowhere: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(RuntimeError, match="nvidia-smi"):
        installing.install(cuda=True)  # no NVIDIA GPU here
    docker = fake_docker(nowhere / "docker", {CUDA_IMAGE: LABELS})
    executable(docker / "nvidia-smi", "echo 8.6")  # an Ampere GPU (a GeForce RTX 30)
    monkeypatch.setenv("PATH", str(docker))

    installing.install(docker=True, cuda=True)

    built = (docker / "docker.log").read_text().splitlines()[0].split()
    assert built[:3] == ["build", "--tag", CUDA_IMAGE]
    assert "SPECFEM2D_CUDA=cuda11" in built
    assert any(argument.startswith("BUILD_BASE=nvidia/cuda:") for argument in built)


def test_a_cuda_build_for_the_generation_named_asks_for_no_gpu(build_log: Path) -> None:
    fake_programs(programs.INSTALL_FOLDER / "bin", TESTED | {"cuda": True})

    installed = installing.install(cuda="cuda12")  # no nvidia-smi here, as in a Docker build

    assert installed.cuda
    assert build_log.read_text().splitlines()[-2:] == ["--cuda", "cuda12"]


def test_the_command_line_refuses_what_install_refuses(
    build_log: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["install", "--docker", "--folder", "own"]) == 1
    assert "a folder is given to a build on this system only" in capsys.readouterr().err
    assert main(["install", "--cuda", "cuda13"]) == 1
    assert "no CUDA generation 'cuda13': its generations are cuda12, cuda11," in (
        capsys.readouterr().err
    )
    assert main(["install", "--cuda"]) == 1  # this machine's GPU, which nvidia-smi does not find
    assert "nvidia-smi" in capsys.readouterr().err
    assert main(["install", "--version", "v8.0.0", "--commit", "0123456789abcdef"]) == 1
    assert "a folder of one's own (--folder, not with --docker)" in capsys.readouterr().err
    assert not build_log.exists()


@pytest.mark.parametrize(
    ("capability", "generation"),
    [("12.0", "cuda12"), ("9.0", "cuda12"), ("8.9", "cuda11"), ("8.0", "cuda11"),
     ("7.5", "cuda10"), ("7.0", "cuda9"), ("6.1", "cuda8"), ("6.0", "cuda8"), ("5.2", "cuda7"),
     ("3.7", "cuda6"), ("3.5", "cuda5")],
)  # fmt: skip
def test_a_gpu_takes_the_newest_generation_it_runs(capability: str, generation: str) -> None:
    assert installing.cuda_generation(capability) == generation


def test_the_command_line_checks_and_says_how_to_install(
    nowhere: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["check"]) == 1
    assert "python -m sigpipe.specfem2d install" in capsys.readouterr().err
    folder = fake_programs(nowhere / "installed" / "bin", TESTED)

    assert main(["check"]) == 0
    assert capsys.readouterr().out == f"SPECFEM2D v8.1.0 (dc4b653) in {folder} " + (
        "(from the install command). A CPU build. Built without MPI: a core a run.\n"
    )
