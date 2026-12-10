"""The measures of a soil column: what its petrophysical inversion gives (measure_petro: the fit
of the curve the column gives back to the pick, by band of wavelength as a seismic model's, its
water table, its rock physics' Vs at given depths, and how far the pick was extended to the
Silex model's band), and those measures against their limits (measure_soil). Each measure says
what it describes and what it covers."""

from collections.abc import Sequence

import numpy as np

from sigpipe.algorithms.measures.model import band_measures, fit_by_band
from sigpipe.objects.coordinate import POSITION_MARGIN_M
from sigpipe.objects.dispersion.dispersion import AXIS_MARGIN_IN_STEPS, DispersionCurve
from sigpipe.objects.grounds.petro_model import PetroModel
from sigpipe.objects.grounds.rock_physics import RockPhysicsProfile
from sigpipe.objects.inversion.silex import RANGE_MARGIN_FRACTION, SilexCard
from sigpipe.objects.measures.limits import SoilLimits
from sigpipe.objects.measures.report import Measure, PetroMeasures, SoilReport


def measure_petro(
    column: PetroModel,
    picked: DispersionCurve,
    modeled: DispersionCurve | None,
    rock_physics: RockPhysicsProfile | None,
    card: SilexCard,
    limits: SoilLimits,
    depths_m: Sequence[float] = (),
) -> PetroMeasures:
    """Soil column `column`, made by the Silex model of `card` of the picked mode 0 `picked`,
    measured: the fit of the curve it gives back (`modeled`; None when it gives none) in
    `limits.band_count` bands of the pick's points, its water table, the Vs of its rock physics
    (`rock_physics`; None when it has none) at `depths_m`, those within the column (to
    POSITION_MARGIN_M), and how far the pick was extended to the model's band at each end (none
    within AXIS_MARGIN_IN_STEPS of its frequency step)."""
    fit = fit_by_band("petro", picked, modeled, limits.band_count)
    reported_depths_m: tuple[float, ...] = ()
    shear_velocities_m_per_s: tuple[float, ...] = ()
    if rock_physics is not None:
        found_m = rock_physics.depths_m  # increasing
        reported_depths_m = tuple(
            float(depth_m)
            for depth_m in depths_m
            if found_m[0] - POSITION_MARGIN_M <= depth_m <= found_m[-1] + POSITION_MARGIN_M
        )
        shear_velocities_m_per_s = tuple(
            round(float(np.interp(depth_m, found_m, rock_physics.shear_velocities_m_per_s)), 1)
            for depth_m in reported_depths_m
        )
    first_hz, last_hz = picked.frequency_band_hz
    low_hz, high_hz = first_hz - card.min_frequency_hz, card.max_frequency_hz - last_hz
    margin_hz = AXIS_MARGIN_IN_STEPS * card.frequency_step_hz
    return PetroMeasures(
        silex_model=card.name,
        fit=fit,
        water_table_depth_m=column.water_table_depth_m,
        depths_m=reported_depths_m,
        shear_velocities_m_per_s=shear_velocities_m_per_s,
        low_frequency_extension_hz=low_hz if low_hz > margin_hz else 0.0,
        high_frequency_extension_hz=high_hz if high_hz > margin_hz else 0.0,
    )


def measure_soil(petro: PetroMeasures, limits: SoilLimits) -> SoilReport:
    """The soil column `petro` measured against `limits`, each measure saying what it covers:
    its curve's fit by band (a band with no point to weigh is not measured: the others judge),
    their residuals, its water table and how far its pick was extended at each end (reported).
    One definition for whoever reads them."""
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
    measures += [
        Measure(
            name=name,
            kind="number",
            value=value,
            passed=True,
            unit="Hz",
            of="soil",
            over=f"the pick, extended by a straight line {where} frequency "
            f"({RANGE_MARGIN_FRACTION:.0%} of its band at most)",
        )
        for name, value, where in (
            (
                "low_frequency_extension_hz",
                petro.low_frequency_extension_hz,
                "down to the model's lowest",
            ),
            (
                "high_frequency_extension_hz",
                petro.high_frequency_extension_hz,
                "up to the model's highest",
            ),
        )
    ]
    return SoilReport(measures=tuple(measures), petro=petro)
