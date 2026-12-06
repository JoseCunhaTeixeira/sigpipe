"""disba's values the core is checked against (plan 2a's Decision 9), written to
disba_reference.json beside this file, in m, m/s, kg/m³ and Pa: five layered models' phase and
group velocities (modes 0 to 2 of Rayleigh and Love waves at twelve periods), Rayleigh waves'
ellipticities (modes 0 and 1) and eigenfunctions (modes 0 and 1 at 0.02, 0.05 and 0.1 s, at each
layer's top), and mode 0's sensitivity kernels (both waves, both velocity types, to each layer's
four parameters, at those periods). Each layer's compressional velocity is 1.77 its shear
velocity and its density 0.32 Vp + 770 kg/m³; a half-space drawn 1,000 m deep.

The ellipticities and eigenfunctions are disba's (`svfunc`, CPS's sregn96) at its root bisected
to the float on its own period equation (`dltar`), as the core computes them: at the root disba
stops at, within 1e-6, a mode that barely moves the surface (held in a soft layer below a stiff
one) has its rows, scaled to the surface, off by up to a quarter. disba's Love waves'
eigenfunctions are left out: they start the half-space's vector with no displacement
(`_swegn96.shup`: (0, -mu nu), where the half-space's decaying wave is (1, -mu nu)), which leaves
the half-space's top without displacement beside a stress, and the rows above it off. The core's
are checked against the layered ground's own solution instead.

disba is no dependency of sigpipe: this was run 2026-12-07, in a scratch venv holding disba
0.7.0 (numba 0.68.1), `python tests/algorithms/disba_reference.py`, at disba's own root step
(dc, 5 m/s): its phase velocities are those of surf96_reference.json, which it replaced, to 1e-9,
but for one root that step misses, 0.92 m/s below four layers' half-space at 0.065 s (Love mode
1). disba takes km, km/s and g/cm³ and gives its stresses in g/cm³·(km/s)², 10⁶ Pa; a kernel's
unit is the same in both (a velocity's per its parameter's, each a thousand times larger in SI).
The eigenfunctions' depths are their layers' tops (CPS's); disba's own (each layer's bottom less
the first layer's) are those only for layers of one thickness."""

import json
from pathlib import Path
from typing import Any

import numpy as np
from disba import (  # pyright: ignore[reportMissingImports]  (disba is no dependency)
    GroupDispersion,
    GroupSensitivity,
    PhaseDispersion,
    PhaseSensitivity,
)

# Their calls ignore reportCallIssue: where disba is installed, numba's jit hides their signatures.
from disba._cps._surf96 import dltar  # pyright: ignore[reportMissingImports]
from disba._cps._swegn96 import svfunc  # pyright: ignore[reportMissingImports]

PERIODS = np.geomspace(1 / 60, 1 / 5, 12)  # s, increasing
EIGENFUNCTION_PERIODS = (0.02, 0.05, 0.1)  # s
COMPRESSIONAL_TO_SHEAR_RATIO = 1.77
WAVE_TYPES = ("rayleigh", "love")
MODES = (0, 1, 2)
KERNEL_PARAMETERS = {  # sigpipe's names, disba's
    "shear_velocities": "velocity_s",
    "compressional_velocities": "velocity_p",
    "densities": "density",
    "thicknesses": "thickness",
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
RAYLEIGH = 2  # dltar's Rayleigh-wave period equation (Dunkin's matrix)
NO_WATER = -1  # dltar's llw: the top layer solid
DUNKIN = np.empty((5, 5))  # dltar's work matrix

type Layers = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def rounded(values: np.ndarray) -> list[float]:
    return [float(f"{value:.{DIGITS}g}") for value in np.asarray(values, dtype=float).ravel()]


def rayleigh_mode(period: float, phase_velocity: float, in_km: Layers) -> tuple[float, np.ndarray]:
    """A Rayleigh mode's phase velocity, disba's root (km/s, within 1e-6 of the true one) bisected
    on the sign of its period equation until no float lies between its bounds, and its rows
    there (svfunc's horizontal and vertical displacements, vertical and horizontal stresses, at
    each layer's top)."""
    omega = 2 * np.pi / period

    def sign_at(velocity: float) -> float:
        return np.sign(dltar(omega / velocity, omega, *in_km, RAYLEIGH, NO_WATER, DUNKIN))  # pyright: ignore[reportCallIssue]

    low, high = phase_velocity * (1 - 2e-6), phase_velocity * (1 + 2e-6)
    below = sign_at(low)
    assert sign_at(high) != below
    while (middle := 0.5 * (low + high)) not in (low, high):
        if sign_at(middle) == below:
            low = middle
        else:
            high = middle
    return middle, np.array(svfunc(omega, omega / middle, *in_km))  # pyright: ignore[reportCallIssue]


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
        for velocity_type, dispersion in (("phase", PhaseDispersion), ("group", GroupDispersion)):
            for mode in MODES:
                curve = dispersion(*in_km)(PERIODS, mode=mode, wave=wave_type)
                curves.append(
                    {
                        "wave_type": wave_type,
                        "velocity_type": velocity_type,
                        "mode": mode,
                        "periods": [float(period) for period in curve.period],
                        "velocities": rounded(curve.velocity * 1_000.0),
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
        for velocity_type, sensitivity in (
            ("phase", PhaseSensitivity),
            ("group", GroupSensitivity),
        ):
            for period in EIGENFUNCTION_PERIODS:
                for parameter, disbas in KERNEL_PARAMETERS.items():
                    kernel = sensitivity(*in_km)(period, mode=0, wave=wave_type, parameter=disbas)
                    sensitivity_kernels.append(
                        {
                            "wave_type": wave_type,
                            "velocity_type": velocity_type,
                            "mode": 0,
                            "period": period,
                            "parameter": parameter,
                            "kernels": rounded(kernel.kernel),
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
    path = Path(__file__).with_name("disba_reference.json")
    path.write_text(json.dumps(reference, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
