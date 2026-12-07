"""The presets are a file: each mode's stages, and what each stage offers of its registry."""

import pytest
from pydantic import ValidationError

from sigpipe.algorithms.presets import STAGES
from sigpipe.algorithms.presets.stages import Stage
from sigpipe.algorithms.registries import FILTERING_METHODS
from sigpipe.objects.profile import ProcessingMode


def test_the_presets_and_their_stages_are_read_from_their_file() -> None:
    assert list(STAGES[ProcessingMode.ACTIVE]) == [
        "trigger",
        "muting",
        "filtering",
        "dispersion",
        "image_stacking",
    ]
    assert list(STAGES[ProcessingMode.PASSIVE])[:3] == ["filtering", "slicing", "selection"]
    assert STAGES[ProcessingMode.PASSIVE]["filtering"].functions == {
        "iir": FILTERING_METHODS["iir"]
    }
    assert STAGES[ProcessingMode.PASSIVE]["selection"].fixed == frozenset({"flip_negatives"})


def test_a_stage_offering_what_its_registry_lacks_is_refused() -> None:
    with pytest.raises(ValidationError, match="FILTERING_METHODS has no method fir"):
        Stage(registry="FILTERING_METHODS", methods=("fir",))
    with pytest.raises(ValidationError, match="no registry FILTERS"):
        Stage(registry="FILTERS", methods=("iir",))
