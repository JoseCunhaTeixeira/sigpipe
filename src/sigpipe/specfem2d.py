"""SPECFEM2D for sigpipe's full-wave runs, on the command line: `python -m sigpipe.specfem2d
install` builds it on this system (programs.py's tested release, into the install command's
folder or --folder; another, --version at --commit, only into a --folder of one's own; --docker:
as a Docker image; --cuda: for NVIDIA's GPUs, this machine's or the generation named, which run
only plane-strain runs with Stacey's boundaries, the others on the CPU), and `python -m
sigpipe.specfem2d check` says what the runs find (algorithms.forward.waveform.fullwave's
installing and programs)."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from sigpipe.algorithms.forward.waveform.fullwave.installing import install
from sigpipe.algorithms.forward.waveform.fullwave.programs import (
    INSTALL_FOLDER,
    SPECFEM2D_COMMIT,
    SPECFEM2D_VERSION,
    VARIABLE,
    check,
    describe,
)


def main(arguments: Sequence[str] | None = None) -> int:
    """The command line's work, said on the standard output: 0 once done, 1 where SPECFEM2D is
    not found or not built, or an option is refused (why, on the standard error)."""
    parser = argparse.ArgumentParser(
        prog="python -m sigpipe.specfem2d", description="SPECFEM2D for sigpipe's full-wave runs"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    installing = commands.add_parser("install", help="build SPECFEM2D for sigpipe's runs")
    installing.add_argument(
        "--version",
        default=SPECFEM2D_VERSION,
        help=(
            f"SPECFEM2D's release, a tag or a branch, at its --commit ({SPECFEM2D_VERSION} by "
            "default, the release sigpipe's runs are written for: another is untested, built "
            "only into a --folder of one's own)"
        ),
    )
    installing.add_argument(
        "--commit",
        default=SPECFEM2D_COMMIT,
        help=(
            f"the commit --version is at, which the build checks ({SPECFEM2D_COMMIT[:7]} by "
            "default)"
        ),
    )
    installing.add_argument(
        "--folder",
        type=Path,
        help=(
            f"where it is built into ({INSTALL_FOLDER} by default, the tested release's; "
            f"sigpipe's runs find a folder elsewhere where {VARIABLE} names its bin), not with "
            "--docker"
        ),
    )
    installing.add_argument(
        "--docker", action="store_true", help="as a Docker image, built here by the same script"
    )
    installing.add_argument(
        "--cuda",
        nargs="?",
        const=True,
        default=False,
        metavar="GENERATION",
        help=(
            "for NVIDIA's GPUs (NVIDIA's CUDA): this machine's (nvidia-smi says its generation), "
            "or the generation named (cuda12, say), built without a GPU, as in a Docker build; "
            "SPECFEM2D runs only plane-strain runs with Stacey's boundaries on a GPU "
            "(absorbing_boundary stacey), the others, the default C-PML's too, on the CPU"
        ),
    )
    commands.add_parser("check", help="say where SPECFEM2D is found, its release, CPU or GPU")
    given = parser.parse_args(arguments)
    try:
        if given.command == "install":
            built = install(
                version=given.version,
                commit=given.commit,
                folder=given.folder,
                docker=given.docker,
                cuda=given.cuda,
            )
            said = describe(built)
            if built.source == "variable":  # a folder elsewhere
                said += f"\nSet {VARIABLE} to {built.folder} for sigpipe's runs to find it"
        else:
            said = check()
    except (RuntimeError, ValueError) as error:  # programs.ProgramsMissing too
        print(error, file=sys.stderr)
        return 1
    print(said)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
