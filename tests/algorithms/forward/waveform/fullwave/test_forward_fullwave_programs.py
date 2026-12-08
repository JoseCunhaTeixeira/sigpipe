"""SPECFEM2D's programs (algorithms.forward.waveform.fullwave.programs and installing): found in
their order, their release checked, said by check, installed by the install command, and run in a
folder or in the image; build.sh saying how to get what it misses. Programs, Docker and bash are
stand-ins on the PATH: SPECFEM2D itself is not needed."""

import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest
from specfem2d_fakes import LABELS, TESTED, executable, fake_docker, fake_programs, image_id

from sigpipe.algorithms.forward.waveform.fullwave import installing, programs
from sigpipe.algorithms.forward.waveform.fullwave.programs import (
    CUDA_IMAGE,
    IMAGE,
    SPECFEM2D_COMMIT,
    SPECFEM2D_VERSION,
    Programs,
    ProgramsMissing,
    check,
    find_programs,
)
from sigpipe.specfem2d import main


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
    # The runs a build makes are kept under its name (runs.py): rebuilt, a release keeps them
    # (the user, 2026-12-07, by survey); a build of an unknown release is told apart by its
    # programs' checksum, an image without labels by its ID.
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

    with pytest.warns(UserWarning, match=r"SPECFEM2D v8\.0\.0 \(0123456\) .* is untested"):
        found = find_programs()
    assert (found.version, found.commit, found.cuda) == ("v8.0.0", "0123456789abcdef", False)


def test_check_says_where_which_version_and_gpu(nowhere: Path) -> None:
    folder = fake_programs(nowhere / "installed" / "bin", TESTED | {"cuda": True})

    said = check()

    assert said.startswith(f"SPECFEM2D v8.1.0 (dc4b653) in {folder} (the install command's)")
    assert "NVIDIA CUDA: only plane-strain runs with Stacey's boundaries on the GPU" in said
    assert "the default C-PML's too, on the CPU" in said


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
        source="image", folder=None, version=None, commit=None, cuda=False, build_name="an image"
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


def test_install_builds_on_this_system_into_its_folder(nowhere: Path) -> None:
    folder = programs.INSTALL_FOLDER
    bash = nowhere / "empty" / "bash"  # it logs its arguments
    bash.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "from pathlib import Path\n"
        f"Path({str(nowhere / 'bash.log')!r}).write_text(' '.join(sys.argv[1:]))\n"
    )
    bash.chmod(0o755)
    fake_programs(folder / "bin", TESTED)  # as if it built them

    installed = installing.install()

    assert (installed.source, installed.folder) == ("installed", folder / "bin")
    asked = (nowhere / "bash.log").read_text().split()
    assert asked[0] == str(installing.BUILD_SCRIPT)
    assert asked[1:7] == ["--prefix", str(folder), "--version", SPECFEM2D_VERSION, "--commit",
                          SPECFEM2D_COMMIT]  # fmt: skip
    assert "--cuda" not in asked


def test_install_with_docker_builds_its_image(
    nowhere: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docker = fake_docker(nowhere / "docker", {IMAGE: LABELS})
    monkeypatch.setenv("PATH", str(docker))

    installed = installing.install(docker=True)

    assert installed.image == IMAGE
    built = (docker / "docker.log").read_text().splitlines()[0].split()
    assert built[:3] == ["build", "--tag", IMAGE]
    assert f"SPECFEM2D_VERSION={SPECFEM2D_VERSION}" in built
    assert f"SPECFEM2D_COMMIT={SPECFEM2D_COMMIT}" in built
    assert built[-1] == str(installing.DOCKERFILE.parent)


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
        "(the install command's), for the CPU\n"
    )
