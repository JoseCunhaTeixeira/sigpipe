"""The line's products: what a run's whole line is made into, each saved at the run's root, as its
HDF5, by the function that changes what it is made of (sigpipe.pipelines.line.products) and read by
whoever shows it. A product records the window files it was made of and their times (`made_of`):
one made of other files than the run's windows hold now is no product, as a report older than its
unit is no report. The picked curves' pseudo-sections (PseudoSections), the inversions' section
(InversionSection) and their curves against the picked (InversionComparisons), the soil columns'
sections (PetroSections) and the Silex model's comparison with the picks (PetroComparison), with
the objects their fields hold."""

from typing import ClassVar, Literal

from pydantic import Field, field_validator

from sigpipe.objects.dispersion import PseudoSection, WaveType, under_mode_names
from sigpipe.objects.inversion import ShearVelocitySpread
from sigpipe.objects.model import Array, Float32Array, Model
from sigpipe.objects.petro_model import PetroGrid
from sigpipe.objects.silex import RangeGap, SilexCard
from sigpipe.objects.velocity_model import VelocityGrid

# What a window's folder holds is the work of a stage (the files of each:
# sigpipe.pipelines.line.folder.STAGE_FILES).
type Stage = Literal["preprocessing", "phase_shift", "picking", "inversion", "petro_inversion"]

# A rock-physics quantity of a soil section.
type RockPhysicsQuantity = Literal["shear_modulus", "shear_velocity"]


class LineProduct(Model):
    """A product of the line, and the window files it was made of ("<unit>/<file name>") with
    their times (st_mtime_ns). Each kind names its file at the run's root (FILE), the stage whose
    window files give it something to hold (STAGE) and the stages whose window files it is made
    of (INPUTS); each of its fields has a default, `Kind()` holding nothing. Its file is its
    HDF5 (`Model.save`), as an object of large arrays is."""

    HDF5: ClassVar[bool] = True
    FILE: ClassVar[str]
    STAGE: ClassVar[Stage]
    INPUTS: ClassVar[tuple[Stage, ...]]

    made_of: dict[str, int] = Field(default_factory=dict)


class PseudoSections(LineProduct):
    """Each mode's picked curves along the line (pseudo_section, over every window), under its
    name (mode_name), all of one wave: the modes picked in two windows or more."""

    FILE: ClassVar[str] = "DispersionPicking_PseudoSections_0000.hdf5"
    STAGE: ClassVar[Stage] = "picking"
    INPUTS: ClassVar[tuple[Stage, ...]] = ("picking",)

    sections: dict[str, PseudoSection] = Field(default_factory=dict)

    @field_validator("sections")
    @classmethod
    def _of_one_wave(cls, sections: dict[str, PseudoSection]) -> dict[str, PseudoSection]:
        under_mode_names("A line's pseudo-sections", sections)
        return sections


class AlongLine(Model):
    """A section's columns smoothed along the line (sigpipe.algorithms.sections.velocity's
    `along_line`): their positions, ground and floor elevations, the cells outside them, and the
    smoothing's window length."""

    positions: Array
    ground_elevations: Array
    floor_elevations: Array
    empty: Array  # (positions, elevations)
    window_length: float


class SectionWindow(Model):
    """A window's column in the sections: its middle, its ground's elevation, how deep its model
    reaches and how deep its data inform it (m; None when its measures do not say)."""

    position: float
    ground_elevation: float
    max_depth: float
    informed_depth: float | None
    # Per INTERFACE_DEPTH_STEP from its ground, the share of its kept models with an interface
    # there (none when its measures do not say).
    interface_shares: tuple[float, ...] = ()
    # Its kept models' shear velocities at each depth, as their 10th, 50th and 90th percentiles
    # (None: none).
    shear_velocity_spread: ShearVelocitySpread | None = None


class LineSection(Model):
    grid: VelocityGrid
    windows: list[SectionWindow]  # by position
    # Per column of the grid, the elevation down to which the data inform it (NaN: not known),
    # smoothed across positions as the grid is.
    informed_elevations: Array
    # On the grid, the share of the kept models with an interface (NaN: not known).
    interface_shares: Float32Array
    # On the grid, the kept models' relative uncertainty of their shear velocities,
    # U(z) = (P90 - P10) / (2 P50) (NaN: not known): what the depth informed is read from.
    shear_velocity_uncertainties: Float32Array


class InversionSection(LineProduct):
    """The line's section of the default model (`line_section` of
    sigpipe.algorithms.sections.velocity) as the windows' columns (`plain`) and smoothed along the
    line over a share of a window's length (`smoothed`); None with fewer than two windows
    inverted."""

    FILE: ClassVar[str] = "SeismicInversion_Section_0000.hdf5"
    STAGE: ClassVar[Stage] = "inversion"
    INPUTS: ClassVar[tuple[Stage, ...]] = ("inversion",)

    plain: LineSection | None = None
    smoothed: LineSection | None = None


class ComparisonGrids(Model):
    """The pseudo-section comparison of mode `mode` of `wave_type` waves on grids: picked,
    predicted and their residual (%, of the predicted), by position and frequency, and by
    position and wavelength (as a pseudo-section's)."""

    wave_type: WaveType
    mode: int = Field(ge=0)
    positions: Array
    frequencies: Array
    wavelengths: Array
    observed_phase_velocities_by_frequency: Float32Array
    predicted_phase_velocities_by_frequency: Float32Array
    phase_velocity_residuals_by_frequency: Float32Array
    observed_phase_velocities_by_wavelength: Float32Array
    predicted_phase_velocities_by_wavelength: Float32Array
    phase_velocity_residuals_by_wavelength: Float32Array


class InversionComparisons(LineProduct):
    """Each mode's picked curves against those the default model gives back (`comparison_grids`
    of sigpipe.pipelines.line.inversion_products), under its name (mode_name), all of one wave:
    the modes picked and modelled in two windows or more."""

    FILE: ClassVar[str] = "SeismicInversion_Comparisons_0000.hdf5"
    STAGE: ClassVar[Stage] = "inversion"
    INPUTS: ClassVar[tuple[Stage, ...]] = ("picking", "inversion")

    comparisons: dict[str, ComparisonGrids] = Field(default_factory=dict)

    @field_validator("comparisons")
    @classmethod
    def _of_one_wave(cls, comparisons: dict[str, ComparisonGrids]) -> dict[str, ComparisonGrids]:
        under_mode_names("A line's comparisons", comparisons)
        return comparisons


class RockPhysicsGrid(Model):
    """A rock-physics quantity along the line, in the section's units: one column per inverted
    window, at most VIEW_ELEVATION_COUNT elevations."""

    positions: Array
    elevations: Array
    values: Float32Array


class PetroSections(LineProduct):
    """The line's soils and coordination numbers (`petro_grid` of
    sigpipe.algorithms.sections.petro) and each rock-physics quantity two windows hold (its
    `rock_physics_grid`), as the windows' columns and smoothed along the line over a share of a
    window's length; none with fewer than two soil columns."""

    FILE: ClassVar[str] = "PetroInversion_Sections_0000.hdf5"
    STAGE: ClassVar[Stage] = "petro_inversion"
    INPUTS: ClassVar[tuple[Stage, ...]] = ("petro_inversion",)

    soils: PetroGrid | None = None
    soils_smoothed: PetroGrid | None = None
    rock_physics: dict[RockPhysicsQuantity, RockPhysicsGrid] = Field(default_factory=dict)
    rock_physics_smoothed: dict[RockPhysicsQuantity, RockPhysicsGrid] = Field(default_factory=dict)


class PetroComparison(LineProduct):
    """The Silex model the windows' soil columns were inverted with, what it was trained on
    (`card`; None when sigpipe bundles it no longer), how each window's picked fundamental mode
    falls outside its range (`range_gaps` of sigpipe.algorithms.inversion.petro.catalog, by
    window; none when it covers it), and those modes against the curves the soil columns give
    back (`comparison_grids` of sigpipe.pipelines.line.petro_products; None with fewer than two)."""

    FILE: ClassVar[str] = "PetroInversion_Comparison_0000.hdf5"
    STAGE: ClassVar[Stage] = "petro_inversion"
    INPUTS: ClassVar[tuple[Stage, ...]] = ("picking", "petro_inversion")

    silex_model: str | None = None
    card: SilexCard | None = None
    coverage: dict[str, tuple[RangeGap, ...]] = Field(default_factory=dict)
    comparison: ComparisonGrids | None = None
