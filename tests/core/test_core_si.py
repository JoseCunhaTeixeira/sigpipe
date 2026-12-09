"""The core computes in SI: no km, km/s or g/cm³ inside it, nor a conversion at its boundary; what
it shares with Python, it holds as Python does."""

import re
from pathlib import Path

from sigpipe.objects.grounds.velocity_model import HALF_SPACE_THICKNESS_M

CORE = Path(__file__).parents[2] / "core"
NOT_SI = re.compile(r"KM|_km\b|\bkm\b|km/s|g/cm|SI_PER_CPS")


def test_the_core_computes_in_si() -> None:
    found = [
        f"{path.name}:{number} {line.strip()}"
        for path in (*sorted((CORE / "src").glob("*.rs")), CORE / "sigpipe_core.pyi")
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        if NOT_SI.search(line)
    ]
    assert found == []


def test_the_cores_half_space_is_the_one_python_gives_its_columns() -> None:
    # The core cannot import Python's constant: its own is kept equal to it.
    source = (CORE / "src" / "data.rs").read_text(encoding="utf-8")
    (core_m,) = re.findall(r"pub const HALF_SPACE_M: f64 = ([\d_.]+);", source)

    assert float(core_m.replace("_", "")) == HALF_SPACE_THICKNESS_M
