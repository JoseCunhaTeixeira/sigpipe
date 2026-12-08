"""The core computes in SI: no km, km/s or g/cm³ inside it, nor a conversion at its boundary."""

import re
from pathlib import Path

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
