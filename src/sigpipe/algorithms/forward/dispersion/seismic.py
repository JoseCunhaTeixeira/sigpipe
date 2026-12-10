"""The dispersion of a layered ground's surface waves, a VelocityModel's of its own columns, by
sigpipe-core (surf96's period equations, as disba solves them): every mode's phase or group
velocities of Rayleigh or Love waves (`mode_velocities`, `dispersion`), Rayleigh waves'
ellipticities, each mode's eigenfunctions, its energy integrals and its sensitivity kernels, and
how strongly a vertical force excites each mode of Rayleigh waves (`vertical_force_excitations`).

A mode's energy integrals are the core's: each layer the motion reaches split into sub-layers at
most a tenth of the mode's shortest wavelength there thick (its own, or its S wave's in depth
where it is faster than the layer's shear velocity), each integrated by Gauss-Legendre's five points
within 1e-11, its eigenfunctions computed at them as at any layer's top, and the half-space's in
closed form, its P and S waves decaying with depth. They give a mode's group velocity exactly,
U = (I1 + I2 / 2k) / (c·I0) at its root refined to the float (`mode_velocities`' group velocities,
the samplers' too, and EnergyIntegrals.group_velocities_m_per_s), where a difference of phase
velocities 5 % of a period apart, as disba's, is up to 15 % off where a curve bends; a mode at or
above the half-space's shear velocity, leaking into it, has none. They also give how strongly a
vertical force excites each Rayleigh mode (`vertical_force_excitations`).

The velocities are found by the core's root count (surf96's period equation, each root within its
TOLERANCE), or on request by the samplers' search (`located`: each root located from the roots at
the period before, the count's scan where that cannot vouch for every root wanted; the count's
roots within TOLERANCE below the half-space's shear velocity, but for a pair of roots where a
Rayleigh branch folds back, which a high Vp/Vs over a deep Vs drop may make it skip), or by its
thin-layer method: an independent method (the eigenvalues of a banded matrix, no root search) at
its default accuracy (1e-4), its group velocities its matrices' eigenvectors' (within five times
its accuracy), which holds no mode at or above 0.995 times the half-space's shear velocity, where
the count continues its equation past the half-space, and may leave out the pair of roots the
count gives where a mode's branch folds back (a root of negative group velocity). The
eigenfunctions and the kernels are computed at the count's roots refined to the float: a kernel,
the change of a velocity by as little as 2e-5 of it for a layer's change of 2.5 %, is no better
than its roots.

A column whose densities are not known (None) gives what depends on their ratios alone: its
velocities, curves and ellipticities, and its kernels to its velocities and thicknesses, every
layer then taking one density, sigpipe-core's EQUAL_DENSITY_KG_PER_M3, whose value cancels. What
depends on the densities themselves (a mode's eigenfunctions and energy integrals, a force's
excitations, the kernels to the densities) refuses it."""

from typing import Literal

import numpy as np
import sigpipe_core
from numpy.typing import ArrayLike

from sigpipe.objects.dispersion.dispersion import (
    DispersionCurve,
    DispersionCurves,
    Eigenfunctions,
    EnergyIntegrals,
    VelocityType,
    WaveType,
)
from sigpipe.objects.grounds.velocity_model import VelocityModel

# How the velocities are found: the core's root count, the samplers' located roots, or its
# thin-layer method.
type Method = Literal["count", "located", "thin_layers"]
METHODS: tuple[Method, ...] = ("count", "located", "thin_layers")
# What a sensitivity kernel is taken to: each layer's value of one of the model's columns.
type KernelParameter = Literal[
    "shear_velocities_m_per_s",
    "compressional_velocities_m_per_s",
    "densities_kg_per_m3",
    "thicknesses_m",
]
# A kernel's parameter is divided by 1 + PARAMETER_STEP, layer by layer (disba's srfker96's dp).
PARAMETER_STEP = 0.025

type Columns = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _columns(model: VelocityModel) -> Columns:
    """`model`'s columns as the core takes them: thicknesses, compressional and shear velocities,
    densities (every layer's EQUAL_DENSITY_KG_PER_M3 where they are not known)."""
    densities_kg_per_m3 = model.densities_kg_per_m3
    if densities_kg_per_m3 is None:
        densities_kg_per_m3 = np.full(model.layer_count, sigpipe_core.EQUAL_DENSITY_KG_PER_M3)
    return (
        model.thicknesses_m,
        model.compressional_velocities_m_per_s,
        model.shear_velocities_m_per_s,
        densities_kg_per_m3,
    )


def _densities_known(model: VelocityModel, what: str) -> None:
    """ValueError when `model` holds no densities, which `what` depends on."""
    if model.densities_kg_per_m3 is None:
        raise ValueError(
            f"the column holds no densities, and {what} depend on them, not on their ratios alone"
        )


def _periods(frequencies_hz: ArrayLike) -> np.ndarray:
    """The periods (s) of `frequencies_hz` (Hz); ValueError unless they are positive and finite."""
    values_hz = np.asarray(frequencies_hz, dtype=float)
    if not np.all(np.isfinite(values_hz) & (values_hz > 0)):
        raise ValueError(f"frequencies_hz must be positive and finite, got {values_hz.tolist()}")
    return 1.0 / values_hz


def mode_velocities(
    model: VelocityModel,
    frequencies_hz: ArrayLike,
    *,
    wave_type: WaveType,
    velocity_type: VelocityType,
    mode_count: int,
    method: Method = "count",
    thread_count: int = 1,
) -> np.ndarray:
    """The velocities (m/s) of `wave_type` waves' modes 0 to `mode_count` - 1, phase or group
    velocities as `velocity_type` says, at `frequencies_hz` (Hz, positive, in any order) of `model`:
    a row a mode, a column a frequency, NaN where a mode does not exist. By `method` (the
    module's), the count's periods dealt to `thread_count` threads, the same bits whatever their
    number. ValueError for another method, or a mode_count below 1."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}, got {method!r}")
    if mode_count < 1:
        raise ValueError(f"mode_count must be 1 or more, got {mode_count}")
    periods_s = _periods(frequencies_hz)
    if method == "located":  # each period's roots located from the period before: in order
        by_period = np.argsort(periods_s)
        rows = sigpipe_core.located_curves(
            periods_s[by_period],
            *_columns(model),
            mode_count - 1,
            wave_type=wave_type,
            velocity_type=velocity_type,
        )
        return rows[:, np.argsort(by_period)]
    if method == "thin_layers":
        return sigpipe_core.thin_layer_curves(
            periods_s,
            *_columns(model),
            mode_count - 1,
            wave_type=wave_type,
            velocity_type=velocity_type,
        )
    return sigpipe_core.mode_curves(
        periods_s,
        *_columns(model),
        mode_count - 1,
        wave_type=wave_type,
        velocity_type=velocity_type,
        thread_count=thread_count,
    )


def dispersion(
    model: VelocityModel,
    frequencies_hz: ArrayLike,
    *,
    wave_type: WaveType,
    velocity_type: VelocityType,
    mode_count: int,
    method: Method = "count",
    thread_count: int = 1,
) -> DispersionCurves | None:
    """`mode_velocities`' modes as curves: each mode's at the frequencies where it exists, in
    their order, at `model`'s position under no receivers, a mode found nowhere left out; None
    where none is found."""
    frequencies_hz = np.asarray(frequencies_hz, dtype=float)
    rows = mode_velocities(
        model,
        frequencies_hz,
        wave_type=wave_type,
        velocity_type=velocity_type,
        mode_count=mode_count,
        method=method,
        thread_count=thread_count,
    )
    curves = tuple(
        DispersionCurve(
            frequencies_hz=frequencies_hz[found],
            velocities_m_per_s=row[found],
            wave_type=wave_type,
            velocity_type=velocity_type,
            mode=mode,
            acquisition=None,
            position=model.position,
        )
        for mode, row in enumerate(rows)
        if (found := np.isfinite(row)).any()
    )
    return DispersionCurves(curves=curves) if curves else None


def mode_curve(
    model: VelocityModel,
    frequencies_hz: ArrayLike,
    *,
    wave_type: WaveType,
    velocity_type: VelocityType,
    mode: int,
    method: Method = "count",
) -> DispersionCurve | None:
    """Mode `mode`'s curve among `dispersion`'s, at the frequencies where it exists; None where
    it exists at none."""
    curves = dispersion(
        model,
        frequencies_hz,
        wave_type=wave_type,
        velocity_type=velocity_type,
        mode_count=mode + 1,
        method=method,
    )
    return next((curve for curve in curves.curves if curve.mode == mode), None) if curves else None


def eigenfunctions(
    model: VelocityModel, frequency_hz: float, *, wave_type: WaveType, mode: int
) -> Eigenfunctions | None:
    """Mode `mode` of `wave_type` waves at `frequency_hz` (Hz) of `model`: its displacements and
    stresses at each layer's top, at the count's root refined. None where the mode does not exist
    at `frequency_hz`, or not below the half-space's shear velocity. ValueError for a column
    without densities."""
    _densities_known(model, "a mode's eigenfunctions")
    found = sigpipe_core.eigenfunctions(
        float(_periods([frequency_hz])[0]), *_columns(model), mode, wave_type=wave_type
    )
    if found is None:
        return None
    phase_velocity_m_per_s, rows = found
    vertical = (
        {"vertical_displacements": rows[:, 1], "vertical_stresses_pa": rows[:, 2]}
        if wave_type == "rayleigh"
        else {}
    )
    return Eigenfunctions(
        frequency_hz=frequency_hz,
        wave_type=wave_type,
        mode=mode,
        phase_velocity_m_per_s=phase_velocity_m_per_s,
        top_depths_m=model.top_depths_m,
        horizontal_displacements=rows[:, 0],
        horizontal_stresses_pa=rows[:, -1],
        **vertical,
    )


def energy_integrals(
    model: VelocityModel,
    frequencies_hz: ArrayLike,
    *,
    wave_type: WaveType,
    mode: int,
    thread_count: int = 1,
) -> EnergyIntegrals:
    """Mode `mode`'s energy integrals of `wave_type` waves of `model` at `frequencies_hz` (Hz,
    positive, in any order) where it exists below the half-space's shear velocity, for its
    eigenfunctions as `eigenfunctions` gives them (the module says how the core integrates them),
    the count's periods dealt to `thread_count` threads, the same bits whatever their number."""
    checked_hz = np.asarray(frequencies_hz, dtype=float)
    rows = _integral_rows(model, checked_hz, wave_type, mode, thread_count)
    exists = np.isfinite(rows[0])
    return EnergyIntegrals(
        frequencies_hz=checked_hz[exists],
        wave_type=wave_type,
        mode=mode,
        phase_velocities_m_per_s=rows[0, exists],
        kinetic_energies_kg_per_m2=rows[1, exists],
        horizontal_strain_energies_n_per_m=rows[2, exists],
        mixed_strain_energies_n_per_m2=rows[3, exists],
        vertical_strain_energies_n_per_m3=rows[4, exists],
    )


def vertical_force_excitations(
    model: VelocityModel, frequencies_hz: ArrayLike, *, mode: int, thread_count: int = 1
) -> np.ndarray:
    """How strongly a vertical force at the surface excites mode `mode` of `model`'s Rayleigh
    waves at `frequencies_hz` (Hz, positive, in any order): the vertical displacement at the surface
    per unit force (m/N), times the mode's H0⁽²⁾(kr) at distance r, r2(0)² / (8·c·U·I0) (Aki and
    Richards, 2002, §7.4) with r2(0) = 1 and c·U·I0 = I1 + I2 / 2k (`energy_integrals`); on a
    half-space, the Rayleigh pole of Lamb's problem. 0 where the mode does not exist, or not below
    the half-space's shear velocity, and where its integrals do not hold (c·U·I0 not finite and
    positive, as near a cut-off they may not): never NaN. The count's periods are dealt to
    `thread_count` threads."""
    checked_hz = np.asarray(frequencies_hz, dtype=float)
    rows = _integral_rows(model, checked_hz, "rayleigh", mode, thread_count)
    wavenumbers_rad_per_m = 2 * np.pi * checked_hz / rows[0]
    flux = rows[2] + rows[3] / (2 * wavenumbers_rad_per_m)  # c·U·I0, NaN where the mode is missing
    excitations_m_per_n = np.zeros(checked_hz.shape)
    holds = np.isfinite(flux) & (flux > 0)
    excitations_m_per_n[holds] = 1 / (8 * flux[holds])
    return excitations_m_per_n


def _integral_rows(
    model: VelocityModel,
    frequencies_hz: np.ndarray,
    wave_type: WaveType,
    mode: int,
    thread_count: int,
) -> np.ndarray:
    """The core's energy integrals of mode `mode` at `frequencies_hz` (Hz): the phase velocities
    (m/s) and I0 to I3, a row each, NaN where the mode is missing. ValueError for a column without
    densities."""
    _densities_known(model, "a mode's energy integrals and a force's excitations")
    return sigpipe_core.energy_integrals(
        _periods(frequencies_hz),
        *_columns(model),
        mode,
        wave_type=wave_type,
        thread_count=thread_count,
    )


def ellipticities(model: VelocityModel, frequencies_hz: ArrayLike, *, mode: int) -> np.ndarray:
    """The ellipticities of Rayleigh waves' mode `mode` at `frequencies_hz` (Hz) of `model`: its
    horizontal displacement at the surface over its vertical one (H/V, signed), at the count's
    root refined; NaN where the mode does not exist, or not below the half-space's shear
    velocity. A ratio of the motion, given by a column without densities too."""
    periods_s = _periods(frequencies_hz)
    columns = _columns(model)
    found = np.full(periods_s.shape, np.nan)
    for index, period_s in enumerate(periods_s):
        mode_found = sigpipe_core.eigenfunctions(
            float(period_s), *columns, mode, wave_type="rayleigh"
        )
        if mode_found is not None:
            _, rows = mode_found
            found[index] = rows[0, 0] / rows[0, 1]  # horizontal over vertical, at the surface
    return found


def sensitivity_kernels(
    model: VelocityModel,
    frequencies_hz: ArrayLike,
    parameter: KernelParameter,
    *,
    wave_type: WaveType,
    velocity_type: VelocityType,
    mode: int,
) -> np.ndarray:
    """How mode `mode`'s velocity of `wave_type` waves (phase or group as `velocity_type` says)
    at `frequencies_hz` (Hz) changes with each layer's `parameter` of `model`, as disba's srfker96
    computes it: the parameter divided by 1 + PARAMETER_STEP in turn, the velocity's change over
    the parameter's (m/s per the parameter's unit), at the count's roots refined; a row a
    frequency, a column a layer. 0 for the half-space's thickness, and for every compressional
    velocity of a Love wave; NaN where the mode does not exist. ValueError for the kernels to the
    densities of a column without them."""
    if parameter == "densities_kg_per_m3":
        _densities_known(model, "the kernels to the densities")
    periods_s = _periods(frequencies_hz)

    def velocities(layers: VelocityModel) -> np.ndarray:
        return sigpipe_core.mode_curves(
            periods_s,
            *_columns(layers),
            mode,
            wave_type=wave_type,
            velocity_type=velocity_type,
            refined=True,
        )[mode]

    unchanged = velocities(model)
    kernels = np.zeros((periods_s.size, model.layer_count))
    kernels[np.isnan(unchanged)] = np.nan
    if wave_type == "love" and parameter == "compressional_velocities_m_per_s":
        return kernels
    values = getattr(model, parameter)
    for layer in range(
        model.layer_count - 1 if parameter == "thicknesses_m" else model.layer_count
    ):
        changed = values.copy()
        changed[layer] /= 1 + PARAMETER_STEP
        kernels[:, layer] = (velocities(model.replace(**{parameter: changed})) - unchanged) / (
            changed[layer] - values[layer]
        )
    return kernels
