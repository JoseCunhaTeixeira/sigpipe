"""The measures of a soil column: what its petrophysical inversion gives (measure_petro: the fit
of the curve the column gives back to the pick, by band of wavelength as a seismic model's, its
water table, and its rock physics' Vs at given depths), and those measures against their limits
(measure_soil). Each measure says what it describes and what it covers."""

from collections.abc import Sequence

import numpy as np

from sigpipe.algorithms.measures.model import band_measures, fit_by_band
from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.grounds.petro_model import PetroModel
from sigpipe.objects.grounds.rock_physics import RockPhysicsProfile
from sigpipe.objects.measures.limits import SoilLimits
from sigpipe.objects.measures.report import Measure, PetroMeasures, SoilReport


def measure_petro(
    column: PetroModel,
    picked: DispersionCurve,
    modeled: DispersionCurve | None,
    rock_physics: RockPhysicsProfile | None,
    silex_model: str,
    limits: SoilLimits,
    depths_m: Sequence[float] = (),
) -> PetroMeasures:
    """Soil column `column`, made by Silex model `silex_model` of the picked mode 0 `picked`,
    measured: the fit of the curve it gives back (`modeled`; None when it gives none) in
    `limits.band_count` bands of the pick's points, its water table, and the Vs of its rock
    physics (`rock_physics`; None when it has none) at `depths_m`, those within the column."""
    fit = fit_by_band("petro", picked, modeled, limits.band_count)
    reported_depths_m: tuple[float, ...] = ()
    shear_velocities_m_per_s: tuple[float, ...] = ()
    if rock_physics is not None:
        found_m = rock_physics.depths_m  # increasing
        reported_depths_m = tuple(
            float(depth_m) for depth_m in depths_m if found_m[0] <= depth_m <= found_m[-1]
        )
        shear_velocities_m_per_s = tuple(
            round(float(np.interp(depth_m, found_m, rock_physics.shear_velocities_m_per_s)), 1)
            for depth_m in reported_depths_m
        )
    return PetroMeasures(
        silex_model=silex_model,
        fit=fit,
        water_table_depth_m=column.water_table_depth_m,
        depths_m=reported_depths_m,
        shear_velocities_m_per_s=shear_velocities_m_per_s,
    )


def measure_soil(petro: PetroMeasures, limits: SoilLimits) -> SoilReport:
    """The soil column `petro` measured against `limits`, each measure saying what it covers:
    its curve's fit by band (a band with no point to weigh is not measured: the others judge),
    their residuals, its water table (reported). One definition for whoever reads them."""
    measures = band_measures(petro.fit, limits.max_normalized_rms, "the soil column's curve")
    measures.append(
        Measure(
            name="water_table_depth_m",
            kind="number",
            value=petro.water_table_depth_m,
            passed=True,
            unit="m",
            of="soil",
            over="the soil column's depth to water",
        )
    )
    return SoilReport(measures=tuple(measures), petro=petro)
