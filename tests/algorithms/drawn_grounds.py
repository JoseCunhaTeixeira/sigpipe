"""Layered grounds of seven families (data/drawn_grounds.json: each family's draws 0 and 1, and
draws where mode 0's branch folds), drawn once and kept as numbers, and the frequency grid the root
search is checked on."""

import json
from pathlib import Path
from typing import Any

import numpy as np

GRID = np.arange(1.0, 120.5, 0.5)  # Hz
GRID.flags.writeable = False
FAMILIES = (
    "gradient",
    "steps",
    "inversion",
    "stiff_crust",
    "thin_layers",
    "shallow_bedrock",
    "deep_bedrock",
)
_DRAWN: dict[tuple[str, int], dict[str, Any]] = {
    (ground["family"], ground["seed"]): ground
    for ground in json.loads(
        (Path(__file__).parent / "data" / "drawn_grounds.json").read_text(encoding="utf-8")
    )
}


def drawn(family: str, seed: int) -> tuple[list[float], list[float], list[float], list[float]]:
    """The family's draw `seed`: thicknesses (m, the half-space's last), compressional and shear
    velocities (m/s), densities (kg/m³)."""
    ground = _DRAWN[(family, seed)]
    return (
        ground["thicknesses"],
        ground["compressional_velocities"],
        ground["shear_velocities"],
        ground["densities"],
    )
