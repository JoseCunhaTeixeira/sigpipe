"""SPECFEM2D for sigpipe's full-wave runs, on the command line: `python -m sigpipe.specfem2d
install` builds it on this system (--docker: as a Docker image; --cuda: for this machine's NVIDIA
GPU, which runs only plane-strain runs with Stacey's boundaries, the others on the CPU), and
`python -m sigpipe.specfem2d check` says what the runs find (algorithms.forward.waveform.fullwave's
installing and programs)."""

import argparse
import sys
from collections.abc import Sequence

from sigpipe.algorithms.forward.waveform.fullwave.installing import install
from sigpipe.algorithms.forward.waveform.fullwave.programs import check, describe


def main(arguments: Sequence[str] | None = None) -> int:
    """The command line's work, said on the standard output: 0 once done, 1 where SPECFEM2D is
    not found or not built (why, on the standard error)."""
    parser = argparse.ArgumentParser(
        prog="python -m sigpipe.specfem2d", description="SPECFEM2D for sigpipe's full-wave runs"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    installing = commands.add_parser("install", help="build SPECFEM2D for sigpipe's runs")
    installing.add_argument(
        "--docker", action="store_true", help="as a Docker image, built here by the same script"
    )
    installing.add_argument(
        "--cuda",
        action="store_true",
        help=(
            "for this machine's NVIDIA GPU (NVIDIA's CUDA): SPECFEM2D runs only plane-strain runs "
            "with Stacey's boundaries on it (absorbing_boundary stacey), the others, the default "
            "C-PML's too, on the CPU"
        ),
    )
    commands.add_parser("check", help="say where SPECFEM2D is found, its release, CPU or GPU")
    given = parser.parse_args(arguments)
    try:
        if given.command == "install":
            said = describe(install(docker=given.docker, cuda=given.cuda))
        else:
            said = check()
    except RuntimeError as error:  # programs.ProgramsMissing too
        print(error, file=sys.stderr)
        return 1
    print(said)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
