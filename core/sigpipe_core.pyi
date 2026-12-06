"""sigpipe's compiled core (Rust): Rayleigh- and Love-wave dispersion curves of layered models,
their phase and group velocities and each mode's eigenfunctions, the seismic inversion's
samplers, and the phase-shift transform's sum. Its dispersion takes and gives m, m/s and kg/m³,
periods in s, and any float array. sigpipe's modules call it (data.py, forward.py,
transdimensional.py, dream.py, phase_shift.py), which say what each computes."""

from typing import Literal, TypedDict

import numpy as np
from numpy.typing import ArrayLike, NDArray

type Floats = NDArray[np.float64]
type WaveType = Literal["rayleigh", "love"]
type VelocityType = Literal["phase", "group"]
# A curve: its mode (0: the fundamental), its periods (s, increasing), picked velocities and
# their uncertainties (m/s).
type Curve = tuple[int, Floats, Floats, Floats]
# A mode's phase velocity (m/s) and its rows at each layer's top, layers x (displacements (m),
# then stresses (Pa)).
type Eigenfunctions = tuple[float, Floats]

# A root is refined until its bracket is this share of it wide.
TOLERANCE: float
# The step (m/s) the count samples again by where roots may hide in its own steps.
FINE_VELOCITY_STEP: float
# A group velocity's two periods, t / (1 + GROUP_PERIOD_STEP) and t / (1 - GROUP_PERIOD_STEP).
GROUP_PERIOD_STEP: float
# The share of the half-space's shear velocity below which thin_layer_curves resolves the modes.
THIN_LAYER_SHEAR_VELOCITY_FRACTION: float

class DispersionError(Exception):
    """The fundamental mode of a layered model was not found over the periods asked."""

class TransdimensionalChain(TypedDict):
    layers: NDArray[np.int64]
    depths: Floats  # kept x (max_layers - 1), NaN beyond each model's interfaces
    vs: Floats  # kept x max_layers
    noise: Floats
    predicted: list[Floats]  # per curve: kept x points, by increasing period
    rms: Floats
    proposed: dict[str, int]  # each move's, of the first copy
    accepted: dict[str, int]
    swaps: tuple[int, int]  # the exchanges accepted, and tried
    steps: dict[str, float]
    best_depths: Floats
    best_vs: Floats
    best_misfit: float

class DreamChain(TypedDict):
    units: Floats  # kept x (parameters + 1), on the unit cube, the noise factor last
    predicted: list[Floats]  # per curve: kept x points, by increasing period
    rms: Floats
    accepted: int
    squared_moves: Floats

class DreamChains(TypedDict):
    chains: list[DreamChain]
    best_unit: Floats
    best_predicted: list[Floats]
    crossover: list[float]

def mode_curves(
    periods: ArrayLike,
    thicknesses: ArrayLike,
    compressional_velocities: ArrayLike,
    shear_velocities: ArrayLike,
    densities: ArrayLike,
    max_mode: int,
    *,
    wave_type: WaveType,
    velocity_type: VelocityType,
    velocity_step: float = 5.0,
    thread_count: int = 1,
) -> Floats: ...  # (max_mode + 1) x periods, m/s, NaN where a mode does not exist
def located_curves(
    periods: ArrayLike,
    thicknesses: ArrayLike,
    compressional_velocities: ArrayLike,
    shear_velocities: ArrayLike,
    densities: ArrayLike,
    max_mode: int,
    *,
    wave_type: WaveType,
    velocity_type: VelocityType,
    velocity_step: float = 5.0,
) -> Floats: ...  # as mode_curves, the periods increasing
def phase_dispersion(
    periods: ArrayLike,
    thicknesses: ArrayLike,
    compressional_velocities: ArrayLike,
    shear_velocities: ArrayLike,
    densities: ArrayLike,
    mode: int,
    *,
    wave_type: WaveType,
    velocity_step: float = 5.0,
) -> tuple[Floats, Floats]: ...  # the periods where the mode exists, its phase velocities (m/s)
def period_equation(
    period: float,
    phase_velocity: float,
    thicknesses: ArrayLike,
    compressional_velocities: ArrayLike,
    shear_velocities: ArrayLike,
    densities: ArrayLike,
    *,
    wave_type: WaveType,
) -> float: ...
def thin_layer_curves(
    periods: ArrayLike,
    thicknesses: ArrayLike,
    compressional_velocities: ArrayLike,
    shear_velocities: ArrayLike,
    densities: ArrayLike,
    max_mode: int,
    *,
    wave_type: WaveType,
    velocity_type: VelocityType,
    accuracy: float = 1e-4,
) -> Floats: ...  # (max_mode + 1) x periods, m/s, NaN where the method does not resolve a mode
def transdimensional_chain(
    curves: list[Curve],
    vs_bounds: tuple[float, float],
    depth_bounds: tuple[float, float],
    max_layers: int,
    least_ratio: float,
    vp_vs: float,
    noise_bounds: tuple[float, float],
    thinnest: float,
    n_iterations: int,
    n_burnin: int,
    save_every: int,
    temperatures: int,
    hottest: float,
    seed: int,
) -> TransdimensionalChain: ...
def dream_chains(
    curves: list[Curve],
    low: list[float],
    high: list[float],
    vs_template: list[float],
    thickness_template: list[float],
    vs_from: list[int],
    vs_to: list[int],
    thickness_from: list[int],
    thickness_to: list[int],
    vs_index: list[int],
    least_ratio: float,
    vp_vs: float,
    noise_bounds: tuple[float, float],
    n_iterations: int,
    n_burnin: int,
    save_every: int,
    n_chains: int,
    seed: int,
) -> DreamChains: ...
def eigenfunctions(
    period: float,
    thicknesses: ArrayLike,
    compressional_velocities: ArrayLike,
    shear_velocities: ArrayLike,
    densities: ArrayLike,
    mode: int,
    *,
    wave_type: WaveType,
    velocity_step: float = 5.0,
) -> Eigenfunctions | None: ...
def phase_shift_on_grid(
    spectra: NDArray[np.complex128],
    frequencies: ArrayLike,
    velocities: ArrayLike,
    first_offset: float,
    receiver_spacing: float,
) -> Floats: ...
def phase_shift_at_offsets(
    spectra: NDArray[np.complex64],
    frequencies: ArrayLike,
    velocities: ArrayLike,
    offsets: ArrayLike,
) -> Floats: ...
