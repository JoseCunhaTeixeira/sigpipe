"""A window's inversion as saved beside its curves: the values every window is inverted and read
back with, its files' names, and what writes and reads each (the parameters it ran with, its
kept models, their curves' and their shear velocities' spreads)."""

import warnings
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import ConfigDict, Field

from sigpipe.algorithms.inversion.measuring import SPREAD_PERCENTILES, ShearVelocitySpread
from sigpipe.algorithms.inversion.seismic.parameters import (
    InversionParameters,
    SavedInversionParameters,
)
from sigpipe.base.inversion import InversionResult, LayeredSamples
from sigpipe.objects.dispersion import DispersionCurves, VelocityType, WaveType
from sigpipe.objects.model import Array, Model

# The inversion's fixed values.
DEPTH_STEP = 0.01  # m
# The samplers' forward model (sigpipe_core.rayleigh_phase) locates its roots from the period
# before: the count's below the half-space's Vs at this ratio (no skip seen whatever the Vs
# drop). A high Vp/Vs, as in saturated layers, with a deep Vs drop (max_vs_drop) folds mode
# branches back, a pair of roots it can skip, mode 0 too, which the forward models' count
# (mode_curves, phase_dispersion) finds: test_core_located.py checks this model.
VP_VS_RATIO = 1.77
SAMPLES_FILE = "SeismicInversion_Samples_0000.npz"
PARAMETERS_FILE = "SeismicInversion_Parameters_0000.json"
LOG_FILE = "SeismicInversion_Log_0000.log"
# Each model variant the inversion saves (MODEL_NAMES), its own file: model_path.
MODEL_STEM = "SeismicInversion_Model_0000"
# The kept models' curves at the picked frequencies, as the density figure's band: their 10th,
# 50th and 90th percentiles, a row per curve (its wave, velocity type and mode) and frequency.
DISPERSION_SPREAD_FILE = "SeismicInversion_DispersionSpread_0000.csv"
DISPERSION_SPREAD_HEADER = "wave_type,velocity_type,mode,frequency_Hz,p10_m/s,p50_m/s,p90_m/s"
# The kept models' shear velocities at each depth, as the same percentiles: the profile's band,
# the section's uncertainty and the depth informed read from it (measuring.useful_depth).
SHEAR_VELOCITY_SPREAD_FILE = "SeismicInversion_VsSpread_0000.csv"
_SPREAD_HEADER = "depth_m,p10_m/s,p50_m/s,p90_m/s"
# The samples file's arrays that are no named value: the layers, and what describes the file.
_DEPTHS = "profile_depths"
_VS = "profile_vs"
_NOT_NAMED = ("n_chains", "misfits", _DEPTHS, _VS)


def model_path(folder: Path, model: str) -> Path:
    """Where window folder `folder` keeps its model variant `model` (MODEL_NAMES')."""
    return folder / f"{MODEL_STEM}_{model}.json"


def predicted_path(folder: Path, model: str) -> Path:
    """Where window folder `folder` keeps the curves its model variant `model` predicts at the
    picked frequencies (a DispersionCurves)."""
    return folder / f"SeismicInversion_DispersionCurves_0000_{model}.json"


class WindowParameters(Model):
    """What a window's chains ran with: the layering and its priors (the free layering's bounds
    as found from the curves), the chains' effort, how often each chain accepted a move, and
    each sampled parameter's typical move (the fixed layering)."""

    model_config = ConfigDict(extra="ignore")

    parameters: SavedInversionParameters  # as run
    # The trial runs (step factor, acceptance %) of runs saved by older versions.
    tuning: tuple[tuple[float, float], ...] = ()
    acceptance: tuple[float, ...]  # each chain's over the run (%), the burn-in included
    # Each sampled parameter's typical move (vs1, ..., thick1, ...); when the data chose the
    # layers, each move's step (vs, interface, noise, shift, stretch: in the logarithm of the
    # values moved), with each move's acceptance and the exchanges between tempered copies (%,
    # the chains' medians; empty in older runs).
    steps: dict[str, float] = Field(default_factory=dict)
    moves: dict[str, float] = Field(default_factory=dict)
    exchanges: float | None = None


def save_parameters(parameters: InversionParameters, result: InversionResult, path: Path) -> None:
    """The parameters `result`'s chains ran with (the free layering's bounds found from the
    curves), each chain's acceptance and the sampled parameters' typical moves; when the data
    chose the layers, each move's step and acceptance, and the exchanges."""
    ran = InversionParameters.model_validate(result.parameters) if result.parameters else parameters
    window = WindowParameters(
        parameters=SavedInversionParameters.model_validate(ran.model_dump()),
        tuning=result.tuning,
        acceptance=result.acceptance,
        steps={name: _significant(step) for name, step in result.steps.items()},
        moves=result.moves,
        exchanges=result.exchanges,
    )
    path.write_text(window.model_dump_json(indent=2), encoding="utf-8")


def load_parameters(path: Path) -> WindowParameters:
    """The parameters `save_parameters` wrote."""
    return WindowParameters.model_validate_json(path.read_text(encoding="utf-8"))


def save_samples(result: InversionResult, path: Path) -> None:
    """The kept models, chain after chain: their named values, their layers (interfaces' depths
    and Vs, NaN beyond a model's layers) and each one's misfit."""
    arrays: dict[str, Any] = {name: np.asarray(values) for name, values in result.samples.items()}
    if result.profiles is not None:
        arrays[_DEPTHS] = result.profiles.depths
        arrays[_VS] = result.profiles.vs
        n_chains = result.profiles.n_chains
    else:
        n_chains = len(result.acceptance) or 1
    np.savez_compressed(
        path, n_chains=np.array(n_chains), misfits=np.asarray(result.misfits), **arrays
    )


def load_misfits(path: Path) -> np.ndarray:
    """Each kept model's misfit, as `save_samples` wrote them, the models' order."""
    with np.load(path) as saved:
        return saved["misfits"]


def load_samples(path: Path) -> tuple[dict[str, np.ndarray], int]:
    """The named values `save_samples` wrote (vs1, ..., thick1, ..., layers, noise), and the
    number of chains they come from."""
    with np.load(path) as saved:
        n_chains = int(saved["n_chains"])
        samples = {name: saved[name] for name in saved.files if name not in _NOT_NAMED}
    return samples, n_chains


class DispersionSpread(Model):
    """The kept models' curves at one picked curve's frequencies (mode `mode` of `wave_type`
    waves, its `velocity_type` velocities): their SPREAD_PERCENTILES."""

    wave_type: WaveType
    velocity_type: VelocityType
    mode: int = Field(ge=0)
    frequencies: Array  # Hz, in the picked order
    low_velocities: Array  # m/s, the 10th percentile
    median_velocities: Array  # the 50th
    high_velocities: Array  # the 90th


def save_dispersion_spread(result: InversionResult, curves: DispersionCurves, path: Path) -> None:
    """The kept models' curves at each mode's picked frequencies, as their SPREAD_PERCENTILES (the
    band the density figure draws): a row per curve (its wave, velocity type and mode) and
    frequency. A model with no such mode at a frequency counts for none there."""
    lines = [DISPERSION_SPREAD_HEADER]
    for curve in curves.curves:
        predicted = result.dpred.get(curve.mode)
        if predicted is None or not np.isfinite(predicted).any():
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a frequency no model reaches
            low, median, high = np.nanpercentile(predicted, SPREAD_PERCENTILES, axis=0)
        kind = [curve.wave_type, curve.velocity_type, str(curve.mode)]
        for row in zip(curve.frequencies, low, median, high, strict=True):
            lines.append(",".join([*kind, *(f"{value:.6g}" for value in row)]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_dispersion_spread(
    folder: Path,
) -> dict[tuple[WaveType, VelocityType, int], DispersionSpread]:
    """Per curve (its wave, velocity type and mode), the spread `save_dispersion_spread` wrote in
    window folder `folder`; empty without its file (inversions saved by older versions), or with
    one from before the curves' kinds (read as none until its run is converted)."""
    path = folder / DISPERSION_SPREAD_FILE
    if not path.exists():
        return {}
    header, *lines = path.read_text(encoding="utf-8").splitlines()
    if header != DISPERSION_SPREAD_HEADER:
        return {}
    rows: dict[tuple[str, str, str], list[tuple[float, float, float, float]]] = {}
    for line in lines:
        wave_type, velocity_type, mode, *values = line.split(",")
        frequency, low, median, high = (float(value) for value in values)
        rows.setdefault((wave_type, velocity_type, mode), []).append((frequency, low, median, high))
    spreads: dict[tuple[WaveType, VelocityType, int], DispersionSpread] = {}
    for (wave_type, velocity_type, mode), values in rows.items():
        frequencies, low, median, high = (np.array(column) for column in zip(*values, strict=True))
        spread = DispersionSpread.model_validate(
            {
                "wave_type": wave_type,
                "velocity_type": velocity_type,
                "mode": mode,
                "frequencies": frequencies,
                "low_velocities": low,
                "median_velocities": median,
                "high_velocities": high,
            }
        )
        spreads[spread.wave_type, spread.velocity_type, spread.mode] = spread
    return spreads


def save_shear_velocity_spread(spread: ShearVelocitySpread, path: Path) -> None:
    """`spread` as a row per depth. Written whole, then moved in place: a reader never finds half
    of it (a reader may write it for an inversion saved before it was, see
    load_shear_velocity_spread)."""
    lines = [_SPREAD_HEADER]
    for row in zip(
        spread.depths,
        spread.low_shear_velocities,
        spread.median_shear_velocities,
        spread.high_shear_velocities,
        strict=True,
    ):
        lines.append(",".join(f"{value:.6g}" for value in row))
    partial = path.with_name(f".{path.name}.partial")
    partial.write_text("\n".join(lines) + "\n", encoding="utf-8")
    partial.replace(path)


def load_shear_velocity_spread(folder: Path) -> ShearVelocitySpread | None:
    """The kept models' shear velocity spread `save_shear_velocity_spread` wrote in window folder
    `folder`; None without its file, or with one of an earlier version (its header another:
    shear_velocity_spread makes it from the inversion's samples)."""
    path = folder / SHEAR_VELOCITY_SPREAD_FILE
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as file:
        if file.readline().strip() != _SPREAD_HEADER:
            return None
    rows = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2, encoding="utf-8")
    depths, low, median, high = (rows[:, k].copy() for k in range(4))
    return ShearVelocitySpread(
        depths=depths,
        low_shear_velocities=low,
        median_shear_velocities=median,
        high_shear_velocities=high,
    )


def load_profiles(path: Path) -> LayeredSamples:
    """The kept models as layers; for a run saved before they were, rebuilt from its layers'
    named values (vs1, ..., thick1, ...)."""
    with np.load(path) as saved:
        n_chains = int(saved["n_chains"])
        if _VS in saved.files:
            return LayeredSamples(depths=saved[_DEPTHS], vs=saved[_VS], n_chains=n_chains)
        n_layers = sum(1 for name in saved.files if name.startswith("vs") and name[2:].isdigit())
        vs = np.column_stack([saved[f"vs{i + 1}"] for i in range(n_layers)])
        thickness = (
            np.column_stack([saved[f"thick{i + 1}"] for i in range(n_layers - 1)])
            if n_layers > 1
            else np.empty((vs.shape[0], 0))
        )
    return LayeredSamples(depths=np.cumsum(thickness, axis=1), vs=vs, n_chains=n_chains)


def _significant(step: float) -> float:
    """A step to 3 significant digits: never rounded to 0."""
    return float(f"{step:.3g}")
