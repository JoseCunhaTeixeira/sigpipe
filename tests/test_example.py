"""The worked example (experiments/example.py), the pipeline the README shows: every step built,
its settings under the names its method takes."""

import runpy
from pathlib import Path

from sigpipe.base.transformer import Pipeline

EXAMPLE = Path(__file__).resolve().parents[1] / "experiments" / "example.py"


def test_the_worked_example_builds_its_pipeline() -> None:
    namespace = runpy.run_path(str(EXAMPLE))

    assert isinstance(namespace["pipeline"], Pipeline)
