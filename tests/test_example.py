"""The worked example (experiments/example.py), the pipeline the README shows: every step built,
its settings under the names its function takes, written as YAML and read back the same."""

import runpy
from pathlib import Path

from sigpipe.pipelines.pipeline import Pipeline

EXAMPLE = Path(__file__).resolve().parents[1] / "experiments" / "example.py"


def test_the_worked_example_builds_its_pipeline(tmp_path: Path) -> None:
    namespace = runpy.run_path(str(EXAMPLE))
    pipeline = namespace["pipeline"]

    assert isinstance(pipeline, Pipeline)
    pipeline.save(tmp_path / "pipeline.yaml")
    assert Pipeline.load(tmp_path / "pipeline.yaml") == pipeline
