"""The measures of a soil column: what its petrophysical inversion gives (measure_petro: the fit
of the curve the column gives back to the pick, by band of wavelength as a seismic model's, its
water table, and its rock physics' Vs at given depths), and those measures against their limits
(measure_soil). Each measure says what it describes and what it covers."""

from collections.abc import Sequence

import numpy as np

from sigpipe.algorithms.measures.model import BAND_NAMES, fit_by_band
from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.grounds.petro_model import PetroModel
from sigpipe.objects.grounds.rock_physics import RockPhysicsProfile
from sigpipe.objects.measures.limits import SoilLimits
from sigpipe.objects.measures.report import Measure, PetroMeasures, SoilReport, number_text


def measure_petro(
    column: PetroModel,
    picked: DispersionCurve,
    modelled: DispersionCurve | None,
    rock_physics: RockPhysicsProfile | None,
    silex_model: str,
    limits: SoilLimits,
    depths: Sequence[float] = (),
) -> PetroMeasures:
    """Soil column `column`, made by Silex model `silex_model` of the picked mode 0 `picked`,
    measured: the fit of the curve it gives back (`modelled`; None when it gives none) in
    `limits.band_count` bands of the pick's points, its water table, and the Vs of its rock
    physics (`rock_physics`; None when it has none) at `depths`, those within the column."""
    fit = fit_by_band("petro", picked, modelled, limits.band_count)
    reported_depths: tuple[float, ...] = ()
    shear_velocities: tuple[float, ...] = ()
    if rock_physics is not None:
        found = rock_physics.depths  # increasing
        reported_depths = tuple(float(depth) for depth in depths if found[0] <= depth <= found[-1])
        shear_velocities = tuple(
            round(float(np.interp(depth, found, rock_physics.shear_velocities)), 1)
            for depth in reported_depths
        )
    return PetroMeasures(
        silex_model=silex_model,
        fit=fit,
        water_table_depth=column.water_table_depth,
        depths=reported_depths,
        shear_velocities=shear_velocities,
    )


def measure_soil(petro: PetroMeasures, limits: SoilLimits) -> SoilReport:
    """The soil column `petro` measured against `limits`, each measure saying what it covers:
    its curve's fit by band (a band with no point to weigh is not measured: the others judge),
    their residuals, its water table (reported). One definition for whoever reads them."""
    fit, water_table_depth = petro.fit, petro.water_table_depth
    names = BAND_NAMES.get(len(fit.bands), tuple(f"band{i + 1}" for i in range(len(fit.bands))))

    def over(point_count: int, wavelengths: tuple[float, float]) -> str:
        return (
            f"the {point_count} picked points at {number_text(wavelengths[0])}-"
            f"{number_text(wavelengths[1])} m of wavelength, against the soil column's curve"
        )

    measures = [
        Measure(
            name=f"misfit_{name}",
            value=band.misfit,
            threshold=limits.max_misfit,
            bound="max",
            passed=band.misfit is None or band.misfit <= limits.max_misfit,
            unit="",
            of="fit",
            over=over(band.point_count, band.wavelength_band),
        )
        for name, band in zip(names, fit.bands, strict=True)
    ]
    measures += [
        Measure(
            name=f"residual_{name}",
            value=None if band.residual is None else round(100 * band.residual, 1),
            passed=True,
            unit="%",
            of="fit",
            over=over(band.point_count, band.wavelength_band)
            + ": (modelled - picked) / modelled, median",
        )
        for name, band in zip(names, fit.bands, strict=True)
    ]
    measures.append(
        Measure(
            name="water_table",
            value=water_table_depth,
            passed=True,
            unit="m",
            of="soil",
            over="the soil column's depth to water",
        )
    )
    return SoilReport(measures=tuple(measures), petro=petro)
