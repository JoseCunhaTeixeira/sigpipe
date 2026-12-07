"""The Silex models bundled with sigpipe, and what each was trained on, read without keras (the
silex extra): a model can be chosen, and a curve checked against it, before one is loaded."""

import importlib.resources
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.interpolate import interp1d

from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion import DispersionCurve
from sigpipe.objects.model import Model
from sigpipe.objects.rock_physics import EffectivePressure, RockPhysics
from sigpipe.objects.velocity_model import VelocityModel

BUNDLED_MODELS_ROOT = Path(str(importlib.resources.files("sigpipe") / "models" / "silex"))
REQUIRED_FILES = ("silex.keras", "silex_params.json", "vocab.json")
# How far a curve's frequency or velocity range may fall short of (or overshoot) a model's
# trained range, as a fraction of that range's width: a 15-50 Hz model takes a curve starting as
# late as 22 Hz or ending as early as 43 Hz. Within the margin, the model extrapolates a little;
# past it, its prediction is unreliable, and refused.
RANGE_MARGIN_FRACTION = 0.20

# How a curve falls outside a model's trained range.
type RangeGap = Literal["starts_late", "ends_early", "too_slow", "too_fast"]
# The effective pressures by the number silex_params.json gives each.
SILEX_PRESSURES: dict[int, EffectivePressure] = {
    1: "constant",
    2: "overburden",
    3: "suction",
}


class SilexCard(Model):
    """What a Silex model was trained on (its silex_params.json)."""

    name: str
    min_freq: float  # Hz, the model's frequency axis
    max_freq: float
    d_freq: float
    n_freqs: int
    min_vel: float  # m/s, the phase velocities it was trained on
    max_vel: float
    output_seq_length: int
    # The elastic column every training sample sat on, its half-space not drawn: a curve
    # forward-modelled from a prediction needs it under the soil column.
    substratum: VelocityModel
    frac: float  # the share of the grains' contacts that do not slip, in every layer
    soils: tuple[str, ...]  # the soil types it predicts
    max_layers: int
    max_depth: float  # m, the deepest its soil columns reach
    water_table: tuple[float, float]  # m, the depths it was trained on
    # How its training curves were computed (forward.rock_physics' soil_dispersion): the rock
    # physics' constants, sampled every `dz` (m), or a tenth of it while a curve was not
    # resolved, down to `min_dz`.
    rock_physics: RockPhysics
    dz: float
    min_dz: float

    @property
    def band_needed(self) -> tuple[float, float]:
        """The latest a curve may start and the earliest it may end, Hz."""
        margin = RANGE_MARGIN_FRACTION * (self.max_freq - self.min_freq)
        return self.min_freq + margin, self.max_freq - margin

    @property
    def velocities_allowed(self) -> tuple[float, float]:
        """The slowest and fastest a curve may be on the model's frequency axis, m/s."""
        margin = RANGE_MARGIN_FRACTION * (self.max_vel - self.min_vel)
        return self.min_vel - margin, self.max_vel + margin


def list_bundled_silex_models() -> list[str]:
    """Names of the Silex models bundled with sigpipe (pyproject.toml's package-data), one per
    folder of `models/silex/` holding a model's three files. Each is named
    `<site>_<min_freq>-<max_freq>hz_<min_vel>-<max_vel>mps`, after what it was trained on."""
    if not BUNDLED_MODELS_ROOT.is_dir():
        return []
    return sorted(
        path.name
        for path in BUNDLED_MODELS_ROOT.iterdir()
        if path.is_dir() and all((path / file).is_file() for file in REQUIRED_FILES)
    )


def bundled_silex_model_dir(name: str) -> Path:
    """The folder of bundled Silex model `name` (see `list_bundled_silex_models`)."""
    model_dir = BUNDLED_MODELS_ROOT / name
    if not all((model_dir / file).is_file() for file in REQUIRED_FILES):
        raise ValueError(
            f"Unknown bundled Silex model {name!r}. Available: {list_bundled_silex_models()}"
        )
    return model_dir


def text_column(text: str) -> VelocityModel:
    """The elastic column of `text`, as GPDC writes one (silex_params.json's substratum): a layer
    a line, its thickness (m), Vp and Vs (m/s) and density (kg/m³), the last line's thickness 0
    (the half-space, not drawn). At the origin: a column under a soil column (PetroModel's
    substratum) is placed by it, its own position unread."""
    rows = np.array([line.split() for line in text.splitlines() if line.strip()], dtype=float)
    thicknesses, compressional_velocities, shear_velocities, densities = rows.T
    return VelocityModel(
        thicknesses=thicknesses,
        shear_velocities=shear_velocities,
        compressional_velocities=compressional_velocities,
        densities=densities,
        position=Coordinate(x=0.0, y=0.0, z=0.0),
    )


def silex_rock_physics(raw: Mapping[str, float]) -> RockPhysics:
    """The rock physics' constants as silex_params.json names them (the grains' moduli in GPa,
    the effective pressure by its number, SILEX_PRESSURES), as sigpipe takes them."""
    giga = 1e9
    return RockPhysics(
        clay_shear_modulus=raw["mu_clay"] * giga,
        silt_shear_modulus=raw["mu_silt"] * giga,
        sand_shear_modulus=raw["mu_sand"] * giga,
        clay_bulk_modulus=raw["k_clay"] * giga,
        silt_bulk_modulus=raw["k_silt"] * giga,
        sand_bulk_modulus=raw["k_sand"] * giga,
        clay_density=raw["rho_clay"],
        silt_density=raw["rho_silt"],
        sand_density=raw["rho_sand"],
        water_density=raw["rho_water"],
        air_density=raw["rho_air"],
        water_bulk_modulus=raw["k_water"],
        air_bulk_modulus=raw["k_air"],
        gravity=raw["gravity"],
        effective_pressure=SILEX_PRESSURES[int(raw["pressure_model"])],
    )


def load_silex_card(model_dir: Path) -> SilexCard:
    """What the Silex model in `model_dir` was trained on."""
    params: dict[str, Any] = json.loads(
        (model_dir / "silex_params.json").read_text(encoding="utf-8")
    )
    generation: dict[str, Any] = params["generation_config"]
    return SilexCard(
        name=model_dir.name,
        min_freq=float(params["min_freq"]),
        max_freq=float(params["max_freq"]),
        d_freq=float(params["d_freq"]),
        n_freqs=int(params["n_freqs"]),
        min_vel=float(params["min_vel"]),
        max_vel=float(params["max_vel"]),
        output_seq_length=int(params["output_seq_length"]),
        substratum=text_column(str(generation["under_layers"])),
        frac=float(generation["frac"]),
        soils=tuple(str(soil) for soil in generation["soils"]),
        max_layers=int(generation["max_n_layers"]),
        max_depth=float(generation["max_depth"]),
        water_table=(float(generation["min_water_table"]), float(generation["max_water_table"])),
        rock_physics=silex_rock_physics(generation["rock_physics"]),
        dz=float(generation["dz"]),
        min_dz=float(generation["min_dz"]),
    )


def range_gaps(card: SilexCard, curve: DispersionCurve) -> tuple[RangeGap, ...]:
    """How `curve` falls outside the range the model of `card` was trained on, beyond the
    margin; none when the model covers it. Its velocities are checked once its band is: a curve
    extrapolated over a missing band has velocities of no meaning."""
    gaps: list[RangeGap] = []
    start_by, end_from = card.band_needed
    if float(np.nanmin(curve.frequencies)) > start_by:
        gaps.append("starts_late")
    if float(np.nanmax(curve.frequencies)) < end_from:
        gaps.append("ends_early")
    if gaps:
        return tuple(gaps)
    slowest, fastest = card.velocities_allowed
    velocities = _on_axis(card, curve)
    if float(np.nanmin(velocities)) < slowest:
        gaps.append("too_slow")
    if float(np.nanmax(velocities)) > fastest:
        gaps.append("too_fast")
    return tuple(gaps)


def resampled_velocities(card: SilexCard, curve: DispersionCurve) -> np.ndarray:
    """`curve`'s velocities on the model's frequency axis, extrapolated past its ends; raises
    ValueError when the curve falls outside the model's trained range beyond
    RANGE_MARGIN_FRACTION, in frequency or in velocity (range_gaps)."""
    gaps = range_gaps(card, curve)
    if "starts_late" in gaps or "ends_early" in gaps:
        raise ValueError(
            f"dispersion_curve frequency range [{float(np.nanmin(curve.frequencies)):g}, "
            f"{float(np.nanmax(curve.frequencies)):g}] Hz does not cover Silex model {card.name}'s "
            f"trained range [{card.min_freq:g}, {card.max_freq:g}] Hz within a "
            f"{RANGE_MARGIN_FRACTION:.0%} margin"
        )
    velocities = _on_axis(card, curve)
    if gaps:
        raise ValueError(
            f"dispersion_curve velocity range [{float(np.nanmin(velocities)):.0f}, "
            f"{float(np.nanmax(velocities)):.0f}] m/s (resampled onto the model's frequency "
            f"axis) falls outside Silex model {card.name}'s trained range "
            f"[{card.min_vel:.0f}, {card.max_vel:.0f}] m/s within a "
            f"{RANGE_MARGIN_FRACTION:.0%} margin"
        )
    return velocities


def _on_axis(card: SilexCard, curve: DispersionCurve) -> np.ndarray:
    """`curve`'s velocities on the model's frequency axis, extrapolated past its ends."""
    fs_grid = card.min_freq + np.arange(card.n_freqs) * card.d_freq
    resample = interp1d(curve.frequencies, curve.velocities, fill_value="extrapolate")  # pyright: ignore[reportArgumentType]
    return resample(fs_grid)
