"""The modes' waves, which the modal shots (shots) and the passive records (passive) sum: a
mode's wavenumbers under one constant Q (wavenumbers, at the shifted frequencies:
shifted_frequencies) and its excitations under it (attenuated_excitations), a vertical point
force's Green's function (green), its force from its wavelet (half_integral_factors) and a mode's
fades where it appears and goes (mode_weights); the velocities it travels at
(attenuated_velocities_m_per_s, and attenuated_phase_velocities_m_per_s, the truth of a record's
mode).

The physics' choices:
- A source is a vertical force at the surface, pushing down, its time function (N) the
  wavelet's causal half-integral (half_integral_factors), as SPECFEM2D's (fullwave.runs); a
  record is the vertical displacement there, downward positive (m), or its velocity or
  acceleration. A mode at distance r is the force's spectrum times its excitation and its Green's
  function -i·H0⁽²⁾(kr) (Aki and Richards, 2002, §7.4). The excitation is the vertical
  displacement per unit force (m/N: dispersion.vertical_force_excitations), the geometric mean of
  the source's column's and the receiver's where the ground changes along the line (reciprocal: a
  source and a receiver swapped give the same trace). The Hankel function is the cylindrical
  spreading, causal, its far field √(2/(πkr))·e^(-i(kr + π/4)). A uniform half-space's
  excitation grows as k, which the half-integral takes back: far from the source, its waves are
  the wavelet's band turned by a quarter period (-i, its Hilbert transform), falling as 1/√r. An
  excitation is real, a zero-phase filter: where it changes fast with frequency, a mode starts
  before its arrival (the pole's lead; Lamb's whole solution holds nothing before its P wave).
- A mode's wavenumber is that of one constant Q in every layer, which gives every velocity of the
  ground Kjartansson's factor (f / Q_REFERENCE_FREQUENCY_HZ)^gamma, gamma = arctan(1/Q) / π: the
  mode at f is the elastic one at the shifted frequency f_s = f·(f /
  Q_REFERENCE_FREQUENCY_HZ)^-gamma (shifted_frequencies), k = 2π·f_s·S - i·2π·f_s·tan(π·gamma /
  2)·S_U, S and S_U the path's elastic phase and group slowness at f_s (to first order in 1/Q, the
  records' and the truth's alike). It damps by the group velocity, about exp(-ω·r/(2Q·U)), and its
  dispersion goes with its damping, so it is causal, where a damping without its phase would smear
  each arrival before its time (22 % of the peak on a half-space's 49 m trace at Q 30). Where U is
  not defined (a mode's first frequency), 1/c stands for 1/U. The price is the dispersion: a mode
  travels at its elastic phase velocity at Q_REFERENCE_FREQUENCY_HZ, faster above it and slower
  below, by about gamma·(c/U)·ln(f / Q_REFERENCE_FREQUENCY_HZ) (2.5 % faster at 100 Hz for Q 30 on a
  half-space, c/U times that where the mode is dispersive), so the truth of its velocity is
  attenuated_phase_velocities_m_per_s. Its excitation at f is so the elastic one at f_s, over the
  square of that factor: the moduli are its square times the elastic ones at the same wavenumber
  (attenuated_excitations).
- A mode fades in from the frequency below which it is missing, and out to the one above which
  it is, as the wavelet's edges fade (over a fifth of that frequency): a higher mode leaks into
  the half-space at its cut-off, and one stopping short would ring through the record."""

import math

import numpy as np
from scipy.special import hankel2

from sigpipe.algorithms.forward.waveform.modal.paths import phase_velocities
from sigpipe.objects.forward.wavelet import EDGE_WIDTH
from sigpipe.objects.grounds.velocity_model import VelocityModel

# The frequency (Hz) at which a mode travels at its elastic phase velocity under constant Q:
# faster above it, slower below (see attenuated_phase_velocities_m_per_s).
Q_REFERENCE_FREQUENCY_HZ = 10.0


def shifted_frequencies(frequencies_hz: np.ndarray, quality_factor: float) -> np.ndarray:
    """The frequencies (Hz) at which a mode of `quality_factor` takes its elastic curves, for
    `frequencies_hz` (Hz, positive): f·(f / Q_REFERENCE_FREQUENCY_HZ)^-gamma, gamma = arctan(1/Q) /
    π. One Q in every layer gives every velocity of the ground the factor
    (f / Q_REFERENCE_FREQUENCY_HZ)^gamma, and a ground whose velocities are all s times another's
    has at f the modes the other has at f / s, s times as fast: the mode at f is the elastic one at
    the shifted frequency. Increasing where `frequencies_hz` is."""
    checked = _positive(frequencies_hz, quality_factor)
    return checked * (checked / Q_REFERENCE_FREQUENCY_HZ) ** -_gamma(quality_factor)


def attenuated_velocities(
    elastic_m_per_s: np.ndarray, frequencies_hz: np.ndarray, quality_factor: float
) -> np.ndarray:
    """The phase velocities (m/s) at which a mode travels in a record of `quality_factor` at
    `frequencies_hz` (Hz, positive), from its elastic ones `elastic_m_per_s` at the shifted
    frequencies (shifted_frequencies): elastic times (f / Q_REFERENCE_FREQUENCY_HZ)^gamma with gamma
    = arctan(1/Q) / π, the factor one constant Q gives every velocity (Kjartansson's). A ground's
    are attenuated_phase_velocities_m_per_s; a path's (a line's truth of mode 0) come from its
    elastic slowness at the shifted frequencies. NaN stays NaN."""
    checked = _positive(frequencies_hz, quality_factor)
    return np.asarray(elastic_m_per_s) * (checked / Q_REFERENCE_FREQUENCY_HZ) ** _gamma(
        quality_factor
    )


def attenuated_phase_velocities(
    column: VelocityModel, mode: int, frequencies_hz: np.ndarray, quality_factor: float
) -> np.ndarray:
    """The phase velocities (m/s) at which mode `mode` of `column` travels in a record of
    `quality_factor`, at `frequencies_hz` (Hz, positive and increasing):
    attenuated_velocities_m_per_s of its elastic ones at the shifted frequencies, the truth of the
    record's mode. NaN where the mode is missing."""
    elastic = phase_velocities(column, mode, shifted_frequencies(frequencies_hz, quality_factor))
    return attenuated_velocities(elastic, frequencies_hz, quality_factor)


def attenuated_excitations(
    elastic_m_per_n: np.ndarray, frequencies_hz: np.ndarray, quality_factor: float
) -> np.ndarray:
    """A mode's excitations (m/N) in a record of `quality_factor` at `frequencies_hz` (Hz,
    positive), from its elastic ones `elastic_m_per_n` at the shifted frequencies
    (shifted_frequencies): elastic over the square of Kjartansson's factor (f /
    Q_REFERENCE_FREQUENCY_HZ)^gamma. One Q gives every velocity that factor, so every modulus its
    square at the same wavenumber, and the energy flux a mode's excitation divides by with them."""
    checked = _positive(frequencies_hz, quality_factor)
    return np.asarray(elastic_m_per_n) * (checked / Q_REFERENCE_FREQUENCY_HZ) ** (
        -2 * _gamma(quality_factor)
    )


def wavenumbers(
    slowness_s_per_m: np.ndarray,
    group_slowness_s_per_m: np.ndarray,
    frequencies_hz: np.ndarray,
    quality_factor: float,
) -> np.ndarray:
    """A mode's wavenumbers (rad/m, complex) of `quality_factor` at `frequencies_hz` (Hz, positive)
    along paths of elastic slowness `slowness_s_per_m` and group slowness `group_slowness_s_per_m`
    (s/m), both the paths' at the shifted frequencies, broadcast together: k = 2π·f_s·S -
    i·2π·f_s·tan(π·gamma / 2)·S_U, gamma = arctan(1/Q) / π: one constant Q's wavenumber to first
    order in 1/Q. Its real part is ω over the attenuated phase velocity; its imaginary part damps
    the wave by the group velocity, about exp(-ω·r/(2Q·U)), and goes with the real part's dispersion
    (it is causal). Where S_U = S (a half-space), it is Kjartansson's ω·S·(f /
    Q_REFERENCE_FREQUENCY_HZ)^-gamma·(1 - i·tan(π·gamma / 2)). NaN where either slowness is."""
    angular_frequencies_rad_per_s = 2 * np.pi * shifted_frequencies(frequencies_hz, quality_factor)
    loss = math.tan(math.pi * _gamma(quality_factor) / 2)  # damping per radian, of 1/U
    return angular_frequencies_rad_per_s * (
        np.asarray(slowness_s_per_m) - 1j * loss * np.asarray(group_slowness_s_per_m)
    )


def green(
    wavenumbers_rad_per_m: np.ndarray, distances_m: np.ndarray | float, *, far_field: bool = False
) -> np.ndarray:
    """A mode's Green's function at `distances_m` (m, > 0) for its `wavenumbers_rad_per_m` (rad/m,
    complex: `wavenumbers_rad_per_m`), broadcast together: -i·H0⁽²⁾(kr), the vertical displacement
    at the surface that a vertical point force there gives a mode of excitation 1 (causal,
    cylindrical, damped). With `far_field`, its far field √(2/(πkr))·e^(-i(kr + π/4)), which it
    tends to a wavelength or more away."""
    if far_field:
        return np.sqrt(2 / (np.pi * wavenumbers_rad_per_m * distances_m)) * np.exp(
            -1j * (wavenumbers_rad_per_m * distances_m + np.pi / 4)
        )
    return -1j * hankel2(0, wavenumbers_rad_per_m * distances_m)


def half_integral_factors(frequencies_hz: np.ndarray) -> np.ndarray:
    """The causal half-integral's factors at `frequencies_hz` (Hz, above 0), (i2πf)^-1/2: a source's
    force spectrum is its wavelet's (or its noise's) times them."""
    return (2j * np.pi * np.asarray(frequencies_hz, dtype=float)) ** -0.5


def mode_weights(slowness_s_per_m: np.ndarray, frequencies_hz: np.ndarray) -> np.ndarray:
    """A mode's weights along paths of slowness `slowness_s_per_m` (s/m, NaN where the mode is
    missing), its last axis `frequencies_hz` (Hz, increasing): 1 where it exists, fading in from
    each frequency below which it is missing and out to each above which it is over a fifth of that
    frequency (a higher mode leaks into the half-space at its cut-off), 0 where it is missing."""
    exists = np.isfinite(slowness_s_per_m)
    frequencies_hz = np.asarray(frequencies_hz)
    rows = exists.reshape(-1, frequencies_hz.size)
    if rows.shape[0] == 0 or (rows == rows[0]).all():  # every path alike: one fade
        fades = _fades(rows[0], frequencies_hz) if rows.shape[0] else np.zeros(frequencies_hz.size)
        return np.broadcast_to(fades, exists.shape).copy()
    # Each pattern of where the mode exists faded once, the patterns told apart by their bits.
    packed = np.ascontiguousarray(np.packbits(rows, axis=1))
    keys = packed.view(np.dtype((np.void, packed.shape[1]))).ravel()
    _, first, which = np.unique(keys, return_index=True, return_inverse=True)
    weights = np.array([_fades(rows[i], frequencies_hz) for i in first.tolist()])
    return weights[which.ravel()].reshape(exists.shape)


def _gamma(quality_factor: float) -> float:
    """Kjartansson's gamma of `quality_factor`: the phase velocity goes as the frequency to the
    power gamma."""
    return math.atan(1 / quality_factor) / math.pi


def _positive(frequencies_hz: np.ndarray, quality_factor: float) -> np.ndarray:
    """`frequencies_hz` (Hz) as an array; ValueError unless they are positive and the quality factor
    above 0."""
    if not quality_factor > 0:
        raise ValueError(f"quality_factor must be > 0, got {quality_factor}")
    checked_hz = np.asarray(frequencies_hz)
    if not (checked_hz > 0).all():
        raise ValueError(f"The frequencies must be positive, got {frequencies_hz}")
    return checked_hz


def _fades(exists: np.ndarray, frequencies_hz: np.ndarray) -> np.ndarray:
    """1 where a mode exists at `frequencies_hz` (Hz, increasing) and 0 where not, fading in from
    each frequency below which it is missing and out to each above which it is, over a fifth of
    that frequency (the half-Gaussian of the wavelet's edges)."""
    weight = np.zeros(frequencies_hz.size)
    bounds = np.flatnonzero(np.diff(np.concatenate(([0], exists.astype(np.int64), [0]))))
    for start, stop in zip(bounds[::2].tolist(), bounds[1::2].tolist(), strict=True):
        run = np.ones(stop - start)
        if start > 0:
            below_hz = frequencies_hz[start - 1]
            run *= 1 - np.exp(
                -0.5 * ((frequencies_hz[start:stop] - below_hz) / (EDGE_WIDTH * below_hz)) ** 2
            )
        if stop < frequencies_hz.size:
            above_hz = frequencies_hz[stop]
            run *= 1 - np.exp(
                -0.5 * ((above_hz - frequencies_hz[start:stop]) / (EDGE_WIDTH * above_hz)) ** 2
            )
        weight[start:stop] = run
    return weight
