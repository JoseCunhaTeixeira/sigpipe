"""sigpipe's compiled core (Rust): Rayleigh- and Love-wave dispersion curves of layered models,
their phase and group velocities, each mode's eigenfunctions and energy integrals, the seismic
inversion's samplers and their forward model, and the phase-shift transform's sum. Its dispersion
takes and gives m, m/s and kg/m³, periods in s, and any float array. sigpipe's modules call it
(forward/dispersion/seismic.py; inversion/dispersion/seismic/'s mcmc.py, transdimensional.py and
dream.py; dispersion/imaging/phase_shift.py), which say what each computes."""

from typing import Literal, TypedDict

import numpy as np
from numpy.typing import ArrayLike, NDArray

type Floats = NDArray[np.float64]
type WaveType = Literal["rayleigh", "love"]
type VelocityType = Literal["phase", "group"]
# A curve: its wave and velocity type, its mode (0: the fundamental), its periods (s, positive and
# finite, increasing), picked velocities and their uncertainties (m/s).
type Curve = tuple[WaveType, VelocityType, int, Floats, Floats, Floats]
# A mode's phase velocity (m/s) and its rows at each layer's top, layers x (displacements (m),
# then stresses (Pa)).
type Eigenfunctions = tuple[float, Floats]

# A root is refined until its bracket is this share of it wide.
TOLERANCE: float
# The density (kg/m³) every layer of a column whose densities are not known is given: the curves
# depend on the layers' densities' ratios alone, so on no value of this one.
EQUAL_DENSITY_KG_PER_M3: float
# The step (m/s) the count samples again by where roots may hide in its own steps.
FINE_VELOCITY_STEP_M_PER_S: float
# The share of the half-space's shear velocity below which thin_layer_curves resolves the modes.
THIN_LAYER_SHEAR_VELOCITY_FRACTION: float

class TransdimensionalChain(TypedDict):
    layer_counts: NDArray[np.int64]
    depths_m: Floats  # kept x (max_layer_count - 1), NaN beyond each model's interfaces
    shear_velocities_m_per_s: Floats  # kept x max_layer_count
    noise_factors: Floats
    predicted_velocities_m_per_s: list[Floats]  # per curve: kept x points, by increasing period
    rms_m_per_s: Floats
    proposed: dict[str, int]  # each move's (by its label), of the first copy
    accepted: dict[str, int]
    exchanges: tuple[int, int]  # the exchanges accepted, and tried
    steps: dict[str, float]  # each adapted move's, by its label
    best_depths_m: Floats
    best_shear_velocities_m_per_s: Floats
    best_chi_square: float  # the best model's squared residuals over the uncertainties, summed

class DreamChain(TypedDict):
    unit_values: Floats  # kept x (parameters + 1), on the unit cube, the noise factor last
    predicted_velocities_m_per_s: list[Floats]  # per curve: kept x points, by increasing period
    rms_m_per_s: Floats
    accepted: int
    squared_moves: Floats

class DreamChains(TypedDict):
    chains: list[DreamChain]
    best_unit_values: Floats
    best_predicted_velocities_m_per_s: list[Floats]
    crossover_probabilities: list[float]

def mode_curves(
    periods_s: ArrayLike,
    thicknesses_m: ArrayLike,
    compressional_velocities_m_per_s: ArrayLike,
    shear_velocities_m_per_s: ArrayLike,
    densities_kg_per_m3: ArrayLike,
    max_mode: int,
    *,
    wave_type: WaveType,
    velocity_type: VelocityType,
    velocity_step_m_per_s: float = 5.0,
    thread_count: int = 1,
    refined: bool = False,
) -> Floats: ...  # (max_mode + 1) x periods, m/s, NaN where a mode does not exist
def located_curves(
    periods_s: ArrayLike,
    thicknesses_m: ArrayLike,
    compressional_velocities_m_per_s: ArrayLike,
    shear_velocities_m_per_s: ArrayLike,
    densities_kg_per_m3: ArrayLike,
    max_mode: int,
    *,
    wave_type: WaveType,
    velocity_type: VelocityType,
    velocity_step_m_per_s: float = 5.0,
) -> Floats: ...  # as mode_curves, the periods increasing
def period_equation(
    period_s: float,
    phase_velocity_m_per_s: float,
    thicknesses_m: ArrayLike,
    compressional_velocities_m_per_s: ArrayLike,
    shear_velocities_m_per_s: ArrayLike,
    densities_kg_per_m3: ArrayLike,
    *,
    wave_type: WaveType,
) -> float: ...
def thin_layer_curves(
    periods_s: ArrayLike,
    thicknesses_m: ArrayLike,
    compressional_velocities_m_per_s: ArrayLike,
    shear_velocities_m_per_s: ArrayLike,
    densities_kg_per_m3: ArrayLike,
    max_mode: int,
    *,
    wave_type: WaveType,
    velocity_type: VelocityType,
    accuracy: float = 1e-4,
) -> Floats: ...  # (max_mode + 1) x periods, m/s, NaN where the method does not resolve a mode
def predicted_velocities(
    curves: list[Curve],
    thicknesses_m: ArrayLike,
    shear_velocities_m_per_s: ArrayLike,
    compressional_to_shear_ratio: float,
) -> list[Floats] | None: ...  # by increasing period, None where a curve's mode or mode 0 lacks
def transdimensional_chain(
    curves: list[Curve],
    *,
    min_shear_velocity_m_per_s: float,
    max_shear_velocity_m_per_s: float,
    min_depth_m: float,
    max_depth_m: float,
    max_layer_count: int,
    min_shear_velocity_ratio: float,
    compressional_to_shear_ratio: float,
    min_noise_factor: float,
    max_noise_factor: float,
    min_thickness_ratio: float,
    iteration_count: int,
    burn_in_count: int,
    save_every: int,
    temperature_count: int,
    max_temperature: float,
    seed: int,
) -> TransdimensionalChain: ...
def dream_chains(
    curves: list[Curve],
    *,
    min_values: list[float],
    max_values: list[float],
    shear_velocities_m_per_s: list[float],
    thicknesses_m: list[float],
    shear_velocity_indices: list[int],
    shear_velocity_layer_indices: list[int],
    thickness_indices: list[int],
    thickness_layer_indices: list[int],
    min_shear_velocity_ratio: float,
    compressional_to_shear_ratio: float,
    min_noise_factor: float,
    max_noise_factor: float,
    iteration_count: int,
    burn_in_count: int,
    save_every: int,
    chain_count: int,
    seed: int,
) -> DreamChains: ...
def eigenfunctions(
    period_s: float,
    thicknesses_m: ArrayLike,
    compressional_velocities_m_per_s: ArrayLike,
    shear_velocities_m_per_s: ArrayLike,
    densities_kg_per_m3: ArrayLike,
    mode: int,
    *,
    wave_type: WaveType,
    velocity_step_m_per_s: float = 5.0,
) -> Eigenfunctions | None: ...
def energy_integrals(
    periods_s: ArrayLike,
    thicknesses_m: ArrayLike,
    compressional_velocities_m_per_s: ArrayLike,
    shear_velocities_m_per_s: ArrayLike,
    densities_kg_per_m3: ArrayLike,
    mode: int,
    *,
    wave_type: WaveType,
    velocity_step_m_per_s: float = 5.0,
    thread_count: int = 1,
) -> Floats: ...
def phase_shift_on_grid(
    spectra: NDArray[np.complex128],
    frequencies_hz: ArrayLike,
    velocities_m_per_s: ArrayLike,
    first_offset_m: float,
    receiver_spacing_m: float,
) -> Floats: ...
def phase_shift_at_offsets(
    spectra: NDArray[np.complex64],
    frequencies_hz: ArrayLike,
    velocities_m_per_s: ArrayLike,
    offsets_m: ArrayLike,
) -> Floats: ...
