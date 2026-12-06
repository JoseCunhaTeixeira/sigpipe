"""The measures of a soil column: the curve the column gives back against the pick, by band of wavelength as a
seismic model's (the fit), and its water table (the soil column). Each measure says what it
describes and what it covers."""

from pydantic import ConfigDict, Field

from sigpipe.algorithms.inversion.measuring import ModelFit
from sigpipe.algorithms.quality.measures import Measure, Report, figure
from sigpipe.algorithms.quality.model import BAND_NAMES
from sigpipe.objects.model import Model


class SoilLimits(Model):
    """How a soil column is measured, and its limits."""

    model_config = ConfigDict(extra="ignore")

    max_misfit: float = Field(
        default=2.0,
        gt=0,
        description="RMS of the residuals over the curve's uncertainties, in any band, at most: "
        "about 1 is a fit within the errors.",
    )
    n_bands: int = Field(default=3, ge=1, description="Bands of wavelength the fit is judged in.")


class PetroMeasures(Model):
    """One window's petrophysical inversion, measured."""

    model_config = ConfigDict(extra="ignore")

    silex_model: str
    fit: ModelFit  # the curve the soil column gives back, against the pick
    soils: tuple[str, ...]  # top down
    thicknesses_m: tuple[float, ...]
    ns: tuple[float, ...]  # the grains' coordination numbers
    water_table_m: float
    vs_at_depths: tuple[tuple[float, float], ...]  # (depth m, Vs m/s of the rock physics)


class SoilReport(Report):
    """A soil column's measures, and the column they judged (`petro`)."""

    petro: PetroMeasures


def measure_soil(petro: PetroMeasures, limits: SoilLimits) -> SoilReport:
    """The soil column `petro` measured against `limits`, each measure saying what it covers:
    its curve's fit by band (a band with no point to weigh is not measured: the others judge),
    their residuals, its water table (reported). One definition for whoever reads them."""
    fit, water_table_m = petro.fit, petro.water_table_m
    names = BAND_NAMES.get(len(fit.bands), tuple(f"band{i + 1}" for i in range(len(fit.bands))))

    def over(n_points: int, wavelengths: tuple[float, float]) -> str:
        return (
            f"the {n_points} picked points at {figure(wavelengths[0])}-"
            f"{figure(wavelengths[1])} m of wavelength, against the soil column's curve"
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
            over=over(band.n_points, band.wavelength_m),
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
            over=over(band.n_points, band.wavelength_m)
            + ": (modelled - picked) / modelled, median",
        )
        for name, band in zip(names, fit.bands, strict=True)
    ]
    measures.append(
        Measure(
            name="water_table",
            value=water_table_m,
            passed=True,
            unit="m",
            of="soil",
            over="the soil column's depth to water",
        )
    )
    return SoilReport(measures=tuple(measures), petro=petro)
