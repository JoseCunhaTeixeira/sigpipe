"""disba's values the core is checked against (plan 2a's Decision 9), written to
disba_reference.json beside this file, in m, m/s, kg/m³ and Pa: five layered models' phase and
group velocities (modes 0 to 2 of Rayleigh and Love waves at twelve periods), Rayleigh waves'
ellipticities (modes 0 and 1) and eigenfunctions (modes 0 and 1 at 0.02, 0.05 and 0.1 s, at each
layer's top), and mode 0's sensitivity kernels (both waves, both velocity types, to each layer's
four parameters, at those periods). Each layer's compressional velocity is 1.77 its shear
velocity and its density 0.32 Vp + 770 kg/m³; a half-space drawn 1,000 m deep.

A group velocity is dω/dk, the difference of its mode's phase velocities at the frequencies
f (1 ± FINE_FREQUENCY_FRACTION), disba's roots bisected to the float (`refined`): to about 1e-8 of
it, where disba's own (GroupDispersion, surf96's difference of periods 5 % apart) is up to 15 %
off where a curve bends.

The ellipticities, eigenfunctions and sensitivity kernels are disba's at its roots bisected to
the float on its own period equation (`dltar`), as sigpipe computes them: the eigenfunctions
`svfunc`'s (CPS's sregn96), the kernels `srfker96`'s (each parameter divided by 1.025 in turn,
the velocity's change over the parameter's). At the roots disba stops at, within 1e-6, a mode
that barely moves the surface (held in a soft layer below a stiff one) has its rows, scaled to
the surface, off by up to a quarter, and a kernel, the change of a velocity by as little as 2e-5
of it, is off by up to 3 % of the largest (a group velocity's, 30 %). disba's Love waves'
eigenfunctions are left out: they start the half-space's vector with no displacement
(`_swegn96.shup`: (0, -mu nu), where the half-space's decaying wave is (1, -mu nu)), which leaves
the half-space's top without displacement beside a stress, and the rows above it off. The core's
are checked against the layered ground's own solution instead.

disba is no dependency of sigpipe: this was run 2026-12-07, in a scratch venv holding disba
0.7.0 (numba 0.68.1), `python tests/algorithms/disba_reference.py`, at disba's own root step
(dc, 5 m/s): its phase velocities are those of surf96_reference.json, which it replaced, to 1e-9,
but for one root that step misses, 0.92 m/s below four layers' half-space at 0.065 s (Love mode
1). Its group velocities and their kernels were made again 2026-12-09, as dω/dk (disba 0.7.0,
numba 0.66.0, every other value made again the same to its 12 digits). disba takes km, km/s and
g/cm³ and gives its stresses in g/cm³·(km/s)², 10⁶ Pa; a kernel's unit is the same in both (a
velocity's per its parameter's, each a thousand times larger in SI). The eigenfunctions' depths
are their layers' tops (CPS's); disba's own (each layer's bottom less the first layer's) are those
only for layers of one thickness."""

import json
from typing import Any

import numpy as np
from data_folder import DATA
from disba import PhaseDispersion  # pyright: ignore[reportMissingImports]  (no dependency)

# Their calls ignore reportCallIssue: where disba is installed, numba's jit hides their signatures.
from disba._cps._surf96 import dltar  # pyright: ignore[reportMissingImports]
from disba._cps._swegn96 import svfunc  # pyright: ignore[reportMissingImports]

PERIODS = np.geomspace(1 / 60, 1 / 5, 12)  # s, increasing
EIGENFUNCTION_PERIODS = (0.02, 0.05, 0.1)  # s
COMPRESSIONAL_TO_SHEAR_RATIO = 1.77
WAVE_TYPES = ("rayleigh", "love")
MODES = (0, 1, 2)
KERNEL_PARAMETERS = {  # a kernel's parameters, each its column among the layers'
    "shear_velocities": 2,
    "compressional_velocities": 1,
    "densities": 3,
    "thicknesses": 0,
}
MODELS = (  # name, thicknesses (m), shear velocities (m/s)
    ("two layers", (4.0, 1_000.0), (200.0, 450.0)),
    ("three layers", (2.5, 6.0, 1_000.0), (180.0, 320.0, 550.0)),
    ("four layers", (1.5, 3.0, 6.0, 1_000.0), (150.0, 240.0, 380.0, 700.0)),
    ("a drop of 15 %", (2.0, 3.0, 1_000.0), (260.0, 220.0, 520.0)),
    ("a soft layer", (3.0, 4.0, 1_000.0), (300.0, 150.0, 450.0)),
)
PASCALS = 1e6  # in one of disba's stress units
DIGITS = 12  # significant, each value written with
# dltar's period equations: Love waves' (Thomson-Haskell), Rayleigh waves' (Dunkin's matrix).
PERIOD_EQUATIONS = {"love": 1, "rayleigh": 2}
NO_WATER = -1  # dltar's llw: the top layer solid
PARAMETER_STEP = 0.025  # srfker96's dp, each parameter divided by 1 + it
FINE_FREQUENCY_FRACTION = 1e-5  # a group velocity's two frequencies f (1 ± it)
DUNKIN = np.empty((5, 5))  # dltar's work matrix

type Layers = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def rounded(values: np.ndarray) -> list[float]:
    return [float(f"{value:.{DIGITS}g}") for value in np.asarray(values, dtype=float).ravel()]


def refined(period: float, phase_velocity: float, in_km: Layers, wave_type: str) -> float:
    """A mode's phase velocity, disba's root (km/s, within 1e-6 of the true one) bisected on the
    sign of its period equation until no float lies between its bounds."""
    omega = 2 * np.pi / period
    equation = PERIOD_EQUATIONS[wave_type]

    def sign_at(velocity: float) -> float:
        return np.sign(dltar(omega / velocity, omega, *in_km, equation, NO_WATER, DUNKIN))  # pyright: ignore[reportCallIssue]

    low, high = phase_velocity * (1 - 2e-6), phase_velocity * (1 + 2e-6)
    below = sign_at(low)
    assert sign_at(high) != below
    while (middle := 0.5 * (low + high)) not in (low, high):
        if sign_at(middle) == below:
            low = middle
        else:
            high = middle
    return middle


def rayleigh_mode(period: float, phase_velocity: float, in_km: Layers) -> tuple[float, np.ndarray]:
    """A Rayleigh mode's phase velocity, disba's root refined (`refined`), and its rows there
    (svfunc's horizontal and vertical displacements, vertical and horizontal stresses, at each
    layer's top)."""
    omega = 2 * np.pi / period
    velocity = refined(period, phase_velocity, in_km, "rayleigh")
    return velocity, np.array(svfunc(omega, omega / velocity, *in_km))  # pyright: ignore[reportCallIssue]


def velocity(
    period: float, in_km: Layers, wave_type: str, velocity_type: str, mode: int
) -> float | None:
    """Mode `mode`'s phase or group velocity (km/s) at `period`, at disba's roots refined; None
    where it does not exist: a group velocity dω/dk, of its phase velocities at the frequencies
    f (1 ± FINE_FREQUENCY_FRACTION)."""

    def phase(at: float) -> float | None:
        found = PhaseDispersion(*in_km)(np.array([at]), mode=mode, wave=wave_type).velocity
        return refined(at, float(found[0]), in_km, wave_type) if found.size else None

    if velocity_type == "phase":
        return phase(period)
    shorter, longer = (period / (1 + side * FINE_FREQUENCY_FRACTION) for side in (1, -1))
    at_shorter, at_longer = phase(shorter), phase(longer)
    if at_shorter is None or at_longer is None:
        return None
    return (1 / shorter - 1 / longer) / (1 / (shorter * at_shorter) - 1 / (longer * at_longer))


def mode_velocities(
    in_km: Layers, wave_type: str, velocity_type: str, mode: int
) -> tuple[np.ndarray, np.ndarray]:
    """Mode `mode`'s phase velocities, disba's (km/s, within 1e-6), or its group velocities
    (`velocity`), at the PERIODS where it exists: those periods and their velocities."""
    if velocity_type == "phase":
        curve = PhaseDispersion(*in_km)(PERIODS, mode=mode, wave=wave_type)
        return curve.period, curve.velocity
    found = {
        float(period): velocity(float(period), in_km, wave_type, "group", mode)
        for period in PERIODS
    }
    periods = [period for period, value in found.items() if value is not None]
    return np.array(periods), np.array([found[period] for period in periods])


def fundamental_velocity(period: float, in_km: Layers, wave_type: str, velocity_type: str) -> float:
    """Mode 0's phase or group velocity (km/s) at `period` (`velocity`), where it exists."""
    found = velocity(period, in_km, wave_type, velocity_type, 0)
    assert found is not None
    return found


def kernels(
    period: float, in_km: Layers, wave_type: str, velocity_type: str, parameter: str
) -> np.ndarray:
    """srfker96's sensitivity kernel of mode 0's velocity at `period` to each layer's
    `parameter`, at disba's roots refined: the parameter divided by 1 + PARAMETER_STEP in turn,
    the velocity's change over the parameter's; 0 for the half-space's thickness, and for every
    compressional velocity of a Love wave."""
    column = KERNEL_PARAMETERS[parameter]
    found = np.zeros(len(in_km[0]))
    if wave_type == "love" and parameter == "compressional_velocities":
        return found
    unchanged = fundamental_velocity(period, in_km, wave_type, velocity_type)
    for layer in range(len(found) - 1 if parameter == "thicknesses" else len(found)):
        changed = [values.copy() for values in in_km]
        changed[column][layer] /= 1 + PARAMETER_STEP
        layers: Layers = (changed[0], changed[1], changed[2], changed[3])
        velocity = fundamental_velocity(period, layers, wave_type, velocity_type)
        found[layer] = (velocity - unchanged) / (changed[column][layer] - in_km[column][layer])
    return found


def model_values(
    name: str, thicknesses: tuple[float, ...], shears: tuple[float, ...]
) -> dict[str, Any]:
    shear_velocities = np.asarray(shears)
    compressional_velocities = COMPRESSIONAL_TO_SHEAR_RATIO * shear_velocities
    densities = 0.32 * compressional_velocities + 770.0
    tops = np.concatenate(([0.0], np.cumsum(thicknesses[:-1])))
    in_km: Layers = (  # km, km/s, g/cm³
        np.asarray(thicknesses) / 1_000.0,
        compressional_velocities / 1_000.0,
        shear_velocities / 1_000.0,
        densities / 1_000.0,
    )
    curves = []
    for wave_type in WAVE_TYPES:
        for velocity_type in ("phase", "group"):
            for mode in MODES:
                periods, velocities = mode_velocities(in_km, wave_type, velocity_type, mode)
                curves.append(
                    {
                        "wave_type": wave_type,
                        "velocity_type": velocity_type,
                        "mode": mode,
                        "periods": [float(period) for period in periods],
                        "velocities": rounded(velocities * 1_000.0),
                    }
                )
    ellipticities = []
    for mode in (0, 1):
        phase = PhaseDispersion(*in_km)(PERIODS, mode=mode, wave="rayleigh")
        surfaces = [
            rayleigh_mode(period, velocity, in_km)[1][:2, 0]
            for period, velocity in zip(phase.period, phase.velocity, strict=True)
        ]
        ellipticities.append(
            {
                "mode": mode,
                "periods": [float(period) for period in phase.period],
                "ellipticities": rounded(np.array([ur / uz for ur, uz in surfaces])),
            }
        )
    eigenfunctions = []
    for mode in (0, 1):
        for period in EIGENFUNCTION_PERIODS:
            phase = PhaseDispersion(*in_km)(np.array([period]), mode=mode, wave="rayleigh")
            if phase.velocity.size == 0:  # the mode does not exist at this period
                continue
            velocity, (ur, uz, tz, tr) = rayleigh_mode(period, phase.velocity[0], in_km)
            eigenfunctions.append(
                {
                    "wave_type": "rayleigh",
                    "mode": mode,
                    "period": period,
                    "phase_velocity": rounded(np.array(velocity * 1_000.0))[0],
                    "depths": rounded(tops),
                    "horizontal_displacements": rounded(ur),
                    "vertical_displacements": rounded(uz),
                    "vertical_stresses": rounded(tz * PASCALS),
                    "horizontal_stresses": rounded(tr * PASCALS),
                }
            )
    sensitivity_kernels = []
    for wave_type in WAVE_TYPES:
        for velocity_type in ("phase", "group"):
            for period in EIGENFUNCTION_PERIODS:
                for parameter in KERNEL_PARAMETERS:
                    sensitivity_kernels.append(
                        {
                            "wave_type": wave_type,
                            "velocity_type": velocity_type,
                            "mode": 0,
                            "period": period,
                            "parameter": parameter,
                            "kernels": rounded(
                                kernels(period, in_km, wave_type, velocity_type, parameter)
                            ),
                        }
                    )
    return {
        "name": name,
        "thicknesses": [float(value) for value in thicknesses],
        "shear_velocities": [float(value) for value in shear_velocities],
        "compressional_velocities": rounded(compressional_velocities),
        "densities": rounded(densities),
        "curves": curves,
        "ellipticities": ellipticities,
        "eigenfunctions": eigenfunctions,
        "sensitivity_kernels": sensitivity_kernels,
    }


def main() -> None:
    reference = {
        "periods": [float(period) for period in PERIODS],
        "eigenfunction_periods": list(EIGENFUNCTION_PERIODS),
        "compressional_to_shear_ratio": COMPRESSIONAL_TO_SHEAR_RATIO,
        "models": [model_values(*model) for model in MODELS],
    }
    path = DATA / "disba_reference.json"
    path.write_text(json.dumps(reference, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
