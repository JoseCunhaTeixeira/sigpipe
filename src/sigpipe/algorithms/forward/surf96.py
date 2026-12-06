"""Rayleigh-wave dispersion curves of layered Vs models, Vp and density following Vs (or a
VelocityModel's own): the curves sigpipe draws for the inverted models, computed by sigpipe-core's
root count (surf96's period equation), or on request by its thin-layer method: an independent method
(the eigenvalues of a banded matrix, no root search) at its default accuracy (1e-4), which holds no
mode at or above 0.995 times the half-space's Vs, where the count continues its equation past the
half-space, and may leave out the pair of roots the count gives where a mode's branch folds back (a
root of negative group velocity), its mode 0 then the root above them."""

from collections.abc import Mapping
from typing import Literal

import numpy as np
import sigpipe_core
from sigpipe_core import DispersionError

from sigpipe.objects.acquisition import UNKNOWN_ACQUISITION
from sigpipe.objects.dispersion import DispersionCurve, DispersionCurves
from sigpipe.objects.velocity_model import VelocityModel

# The forward methods: the root count (the default) and the thin-layer method.
type Method = Literal["count", "thin_layers"]
METHODS: tuple[Method, ...] = ("count", "thin_layers")
# A model's columns as sigpipe_core takes them: thickness, Vp, Vs and density.
type Layers = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
# The thin-layer method asked for this many modes first, twice as many until one is missing.
_FIRST_MODES = 4


def vp_rho_from_vs(
    Vs: np.ndarray,
    compressional_to_shear_ratio: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Derive Vp and density from Vs using a fixed Vp/Vs ratio (Gardner's relation for rho)."""
    Vp = Vs * compressional_to_shear_ratio
    rho = 0.32 * Vp + 0.77 * 1_000
    return Vp, rho


def _layer_arrays(
    velocity_model: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The columns of a layers x (thickness, Vp, Vs, density) array, each contiguous in float64,
    as sigpipe_core takes them."""
    thickness, vp, vs, rho = (
        np.ascontiguousarray(column, dtype=np.float64) for column in velocity_model.T
    )
    return thickness, vp, vs, rho


def by_period(periods: np.ndarray, found: np.ndarray, velocities: np.ndarray) -> np.ndarray:
    """`velocities`, which sigpipe_core.phase_dispersion found at `found` (some of `periods`, both
    increasing), each at its own period: NaN where the mode was not found. The count misses a
    mode period by period, so the periods found need not be the first ones (past a layer faster
    than the half-space, surf96's continuation gives a higher mode again at long periods)."""
    placed = np.full(periods.shape, np.nan)
    placed[np.searchsorted(periods, found)] = velocities
    return placed


def _checked(method: str) -> None:
    if method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}, got {method!r}")


def _thin_layers(periods: np.ndarray, layers: Layers, top: int) -> np.ndarray:
    """The thin-layer method's modes 0 to `top` at `periods` (km/s, NaN where missing).
    DispersionError where the fundamental mode is missing at a period, as the count raises."""
    curves = np.asarray(sigpipe_core.thin_layer_curves(periods, *layers, top))
    if not np.isfinite(curves[0]).all():
        raise DispersionError("the fundamental mode was not found (the thin-layer method)")
    return curves


def fwd_seismic_phase(
    thickness_per_layer: list[float],
    Vs_per_layer: list[float],
    mode: int,
    fs: np.ndarray,
    compressional_to_shear_ratio: float,
    method: Method = "count",
) -> DispersionCurve:
    """The phase velocities of Rayleigh mode `mode` at frequencies `fs` (m/s, NaN where the mode
    does not exist), by `method` (the module's). Raises DispersionError where the fundamental
    mode is not found, ValueError for another method."""
    _checked(method)
    Vs_per_layer_arr = np.array(Vs_per_layer)
    Vp_per_layer_arr, rho_per_layer_arr = vp_rho_from_vs(
        Vs_per_layer_arr, compressional_to_shear_ratio
    )
    velocity_model = (
        np.column_stack(
            (
                thickness_per_layer,
                Vp_per_layer_arr,
                Vs_per_layer_arr,
                rho_per_layer_arr,
            )
        )
        / 1_000
    )  # m to km and kg/m^3 to g/cm^3
    return _phase(_layer_arrays(velocity_model), mode, fs, method)


def fwd_model_phase(
    model: VelocityModel, mode: int, fs: np.ndarray, method: Method = "count"
) -> DispersionCurve:
    """fwd_seismic_phase's curve of `model` with its own Vp and density."""
    _checked(method)
    return _phase(_own_layers(model), mode, fs, method)


def _own_layers(model: VelocityModel) -> Layers:
    """`model`'s own layers as sigpipe_core takes them: km, km/s and g/cm^3, in float64."""
    thicknesses, compressional_velocities, shear_velocities, densities = (
        np.array(column, dtype=np.float64) / 1_000.0
        for column in (
            model.thicknesses,
            model.compressional_velocities,
            model.shear_velocities,
            model.densities,
        )
    )
    return thicknesses, compressional_velocities, shear_velocities, densities


def _phase(layers: Layers, mode: int, fs: np.ndarray, method: Method) -> DispersionCurve:
    """Mode `mode`'s phase velocities of `layers` at `fs`, as fwd_seismic_phase gives them."""
    periods = np.ascontiguousarray(1 / fs[::-1], dtype=np.float64)  # Hz to s, increasing
    if method == "thin_layers":
        vr = _thin_layers(periods, layers, mode)[mode]
    else:
        vr = by_period(periods, *sigpipe_core.phase_dispersion(periods, *layers, mode))
    vr = vr[::-1] * 1_000  # Reverse back and km/s to m/s
    return DispersionCurve(
        frequencies=fs,
        velocities=vr,
        wave_type="rayleigh",
        velocity_type="phase",
        mode=mode,
        acquisition=UNKNOWN_ACQUISITION,
    )


def model_modes(
    model: VelocityModel, fs: np.ndarray, modes: int, *, threads: int = 1
) -> np.ndarray:
    """The phase velocities (m/s) of Rayleigh modes 0 to `modes` - 1 of `model`, with its own Vp
    and density, at the frequencies `fs` (Hz, positive): a row a mode, all from one count, its
    periods dealt to `threads` (the same velocities whatever their number). NaN where a mode does
    not exist, and at or above the half-space's Vs: where a layer is faster than the half-space,
    the count continues its equation past it, and no wave trapped near the surface travels
    there."""
    frequencies = np.asarray(fs, dtype=np.float64)
    curves = 1_000.0 * sigpipe_core.mode_curves(
        1.0 / frequencies, *_own_layers(model), modes - 1, threads=threads
    )
    curves[curves >= model.shear_velocities[-1]] = (
        np.nan
    )  # a NaN compares False: a missing mode stays so
    return curves


def group_velocities(c: np.ndarray, fs: np.ndarray) -> np.ndarray:
    """The group velocities (m/s) of the phase velocities `c` (m/s; a curve a row, along the
    last axis) at the frequencies `fs` (Hz, two or more): U = c / (1 - (f / c) dc/df), dc/df by
    central differences (one-sided at the two ends). NaN where c, or a neighbour of it, is."""
    frequencies = np.asarray(fs)
    if frequencies.size < 2:
        raise ValueError(f"Group velocities need two frequencies or more, got {frequencies.size}")
    return c / (1.0 - frequencies / c * np.gradient(c, frequencies, axis=-1))


def fwd_seismic_all_modes(
    thickness_per_layer: list[float],
    Vs_per_layer: list[float],
    fs: np.ndarray,
    compressional_to_shear_ratio: float,
    method: Method = "count",
) -> DispersionCurves | None:
    """Forward-model every Rayleigh mode (0, 1, 2, ...) the model supports, across
    the full given frequency axis, stopping at the first mode the forward model can't resolve,
    by `method` (the module's; ValueError for another).

    Used to overlay all superior modes a model predicts on a dispersion image
    (not just the picked ones). Returns None if not even the fundamental mode
    can be resolved.
    """
    _checked(method)
    Vs_per_layer_arr = np.array(Vs_per_layer)
    Vp_per_layer_arr, rho_per_layer_arr = vp_rho_from_vs(
        Vs_per_layer_arr, compressional_to_shear_ratio
    )
    velocity_model = (
        np.column_stack(
            (thickness_per_layer, Vp_per_layer_arr, Vs_per_layer_arr, rho_per_layer_arr)
        )
        / 1_000
    )  # m to km and kg/m^3 to g/cm^3
    layers = _layer_arrays(velocity_model)
    periods = np.ascontiguousarray((1 / fs[fs > 0])[::-1], dtype=np.float64)  # s, increasing
    if method == "thin_layers":
        return _all_thin_layers(periods, layers)

    curves: list[DispersionCurve] = []
    mode = 0
    while True:
        try:
            found, velocity = sigpipe_core.phase_dispersion(periods, *layers, mode)
        except DispersionError:
            break
        if found.shape[0] == 0:
            break
        curves.append(
            DispersionCurve(
                frequencies=1 / found[::-1],
                velocities=velocity[::-1] * 1_000,
                wave_type="rayleigh",
                velocity_type="phase",
                mode=mode,
                acquisition=UNKNOWN_ACQUISITION,
            )
        )
        mode += 1

    return DispersionCurves(curves=tuple(curves)) if curves else None


def _all_thin_layers(periods: np.ndarray, layers: Layers) -> DispersionCurves | None:
    """fwd_seismic_all_modes' curves by the thin-layer method: its modes asked for _FIRST_MODES
    at first and twice as many until the last is missing everywhere, then each up to the first
    mode missing at every period; None where the fundamental mode is missing at a period."""
    top = _FIRST_MODES
    try:
        rows = _thin_layers(periods, layers, top)
        while np.isfinite(rows[-1]).any():
            top *= 2
            rows = _thin_layers(periods, layers, top)
    except DispersionError:
        return None
    curves: list[DispersionCurve] = []
    for mode, row in enumerate(rows):
        found = np.isfinite(row)
        if not found.any():
            break
        curves.append(
            DispersionCurve(
                frequencies=1 / periods[found][::-1],
                velocities=row[found][::-1] * 1_000,
                wave_type="rayleigh",
                velocity_type="phase",
                mode=mode,
                acquisition=UNKNOWN_ACQUISITION,
            )
        )
    return DispersionCurves(curves=tuple(curves))


def fwd_function(
    state: dict[str, np.ndarray],
    n_layers: int,
    mode: int,
    fs: np.ndarray,
    compressional_to_shear_ratio: float,
    fixed: Mapping[str, float] | None = None,
) -> np.ndarray:
    """The curve of the model in `state`, the values `fixed` (by name: vs1, thick1, ...) taken
    as they are: they are not sampled."""
    fixed = fixed or {}

    def value(name: str) -> float:
        return fixed[name] if name in fixed else float(state["space"][name][0])

    Vs_per_layer = [value(f"vs{i + 1}") for i in range(n_layers)]
    thickness_per_layer = [value(f"thick{i + 1}") for i in range(n_layers - 1)]
    thickness_per_layer.append(1_000)
    dispersion_curve = fwd_seismic_phase(
        thickness_per_layer, Vs_per_layer, mode, fs, compressional_to_shear_ratio
    )
    return dispersion_curve.velocities
