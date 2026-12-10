"""The Silex models sigpipe bundles, on the command line: `python -m sigpipe.silex bundle <silex's
folder>` copies them from a silex checkout's models/, their one home, into the package
(algorithms.inversion.dispersion.petro.catalog's bundle_silex_models), before each release and
once after cloning sigpipe, whose git holds no copy."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from sigpipe.algorithms.inversion.dispersion.petro.catalog import (
    BUNDLED_MODELS_ROOT,
    bundle_silex_models,
)


def main(arguments: Sequence[str] | None = None) -> int:
    """The command line's work, said on the standard output: 0 once done, 1 where silex's folder
    lacks a model or holds it wrong (why, on the standard error)."""
    parser = argparse.ArgumentParser(
        prog="python -m sigpipe.silex", description="The Silex models sigpipe bundles"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    bundling = commands.add_parser(
        "bundle", help="copy the Silex models sigpipe bundles from a silex checkout"
    )
    bundling.add_argument("silex_folder", type=Path, help="the silex checkout's folder")
    given = parser.parse_args(arguments)
    try:
        names = bundle_silex_models(given.silex_folder, BUNDLED_MODELS_ROOT)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    print(f"Bundled into {BUNDLED_MODELS_ROOT}: {', '.join(names)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
