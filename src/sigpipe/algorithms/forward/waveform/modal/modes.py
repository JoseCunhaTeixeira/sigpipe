"""The modes' waves, which the modal shots (shots) and the passive records (passive) sum: a
mode's wavenumbers under one constant Q (wavenumbers, at the shifted frequencies:
shifted_frequencies), its causal 2-D Green's function (green) and its fades where it appears
and goes (mode_weights); the velocities it travels at (attenuated_velocities, and
attenuated_phase_velocities, the truth of a record's mode).

The physics' choices:
- A mode at distance r is its 2-D Green's function, -i·H0⁽²⁾(kr), times √(iπk/2), the causal
  half-derivative that makes its far field e^(-ikr)/√r: the wavelet times the mode's excitation,
  spread as 1/√r and damped. The Hankel function alone, or a real √k, would put a time-reversed
  tail before each arrival.
- A mode's wavenumber is that of one constant Q in every layer, which gives every velocity of the
  ground Kjartansson's factor (f / Q_REFERENCE_FREQUENCY)^gamma, gamma = arctan(1/Q) / π: the
  mode at f is the elastic one at the shifted frequency f_s = f·(f / Q_REFERENCE_FREQUENCY)^-gamma
  (shifted_frequencies), k = 2π·f_s·S - i·2π·f_s·tan(π·gamma / 2)·S_U, S and S_U the path's
  elastic phase and group slowness at f_s (to first order in 1/Q, the records' and the truth's
  alike). It damps by the group velocity, about exp(-ω·r/(2Q·U)), and its dispersion goes with
  its damping, so it is causal, where a damping without its phase would smear each arrival
  before its time (22 % of the peak on a half-space's 49 m trace at Q 30). Where U is not defined
  (a mode's first frequency), 1/c stands for 1/U. The price is the dispersion: a mode travels at
  its elastic phase velocity at Q_REFERENCE_FREQUENCY, faster above it and slower below, by about
  gamma·(c/U)·ln(f / Q_REFERENCE_FREQUENCY) (2.5 % faster at 100 Hz for Q 30 on a half-space, c/U
  times that where the mode is dispersive), so the truth of its velocity is
  attenuated_phase_velocities.
- A mode fades in from the frequency below which it is missing, and out to the one above which
  it is, as the wavelet's edges fade (over a fifth of that frequency): a higher mode leaks into
  the half-space at its cut-off, and one stopping short would ring through the record."""

import math

import numpy as np
from scipy.special import hankel2

from sigpipe.algorithms.forward.waveform.modal.paths import phase_velocities
from sigpipe.objects.velocity_model import VelocityModel
from sigpipe.objects.wavelet import EDGE_WIDTH

# The frequency (Hz) at which a mode travels at its elastic phase velocity under constant Q:
# faster above it, slower below (see attenuated_phase_velocities).
Q_REFERENCE_FREQUENCY = 10.0


def shifted_frequencies(frequencies: np.ndarray, quality_factor: float) -> np.ndarray:
    """The frequencies (Hz) at which a mode of `quality_factor` takes its elastic curves, for
    `frequencies` (Hz, positive): f·(f / Q_REFERENCE_FREQUENCY)^-gamma, gamma = arctan(1/Q) / π.
    One Q in every layer gives every velocity of the ground the factor
    (f / Q_REFERENCE_FREQUENCY)^gamma, and a ground whose velocities are all s times another's has
    at f the modes the other has at f / s, s times as fast: the mode at f is the elastic one at
    the shifted frequency. Increasing where `frequencies` is."""
    checked = _positive(frequencies, quality_factor)
    return checked * (checked / Q_REFERENCE_FREQUENCY) ** -_gamma(quality_factor)


def attenuated_velocities(
    elastic: np.ndarray, frequencies: np.ndarray, quality_factor: float
) -> np.ndarray:
    """The phase velocities (m/s) at which a mode travels in a record of `quality_factor` at
    `frequencies` (Hz, positive), from its elastic ones `elastic` at the shifted frequencies
    (shifted_frequencies): elastic times (f / Q_REFERENCE_FREQUENCY)^gamma with gamma = arctan(1/Q)
    / π, the factor one constant Q gives every velocity (Kjartansson's). A ground's are
    attenuated_phase_velocities; a path's (a line's truth of mode 0) come from its elastic
    slowness at the shifted frequencies. NaN stays NaN."""
    checked = _positive(frequencies, quality_factor)
    return np.asarray(elastic) * (checked / Q_REFERENCE_FREQUENCY) ** _gamma(quality_factor)


def attenuated_phase_velocities(
    column: VelocityModel, mode: int, frequencies: np.ndarray, quality_factor: float
) -> np.ndarray:
    """The phase velocities (m/s) at which mode `mode` of `column` travels in a record of
    `quality_factor`, at `frequencies` (Hz, positive and increasing): attenuated_velocities of its
    elastic ones at the shifted frequencies, the truth of the record's mode. NaN where the mode is
    missing."""
    elastic = phase_velocities(column, mode, shifted_frequencies(frequencies, quality_factor))
    return attenuated_velocities(elastic, frequencies, quality_factor)


def wavenumbers(
    slowness: np.ndarray,
    group_slowness: np.ndarray,
    frequencies: np.ndarray,
    quality_factor: float,
) -> np.ndarray:
    """A mode's wavenumbers (rad/m, complex) of `quality_factor` at `frequencies` (Hz, positive)
    along paths of elastic slowness `slowness` and group slowness `group_slowness` (s/m), both the
    paths' at the shifted frequencies, broadcast together: k = 2π·f_s·S - i·2π·f_s·tan(π·gamma /
    2)·S_U, gamma = arctan(1/Q) / π: one constant Q's wavenumber to first order in 1/Q. Its real
    part is ω over the attenuated phase velocity; its imaginary part damps the wave by the group
    velocity, about exp(-ω·r/(2Q·U)), and goes with the real part's dispersion (it is causal).
    Where S_U = S (a half-space), it is Kjartansson's ω·S·(f / Q_REFERENCE_FREQUENCY)^-gamma·(1 -
    i·tan(π·gamma / 2)). NaN where either slowness is."""
    angular_frequencies = 2 * np.pi * shifted_frequencies(frequencies, quality_factor)
    loss = math.tan(math.pi * _gamma(quality_factor) / 2)  # damping per radian, of 1/U
    return angular_frequencies * (np.asarray(slowness) - 1j * loss * np.asarray(group_slowness))


def green(
    wavenumbers: np.ndarray, distances: np.ndarray | float, *, far_field: bool = False
) -> np.ndarray:
    """A mode's causal 2-D Green's function at `distances` (m, > 0) for its `wavenumbers` (rad/m,
    complex: `wavenumbers`), broadcast together: -i·H0⁽²⁾(kr) times √(iπk/2), the causal
    half-derivative that makes its far field exp(-ikr)/√r (spread as 1/√r, damped, nothing before
    its time). With `far_field`, that far field, which it tends to a wavelength or more away."""
    if far_field:
        return np.exp(-1j * wavenumbers * distances) / np.sqrt(distances)
    return (
        np.exp(-0.25j * np.pi)
        * np.sqrt(np.pi * wavenumbers / 2)
        * hankel2(0, wavenumbers * distances)
    )


def mode_weights(slowness: np.ndarray, frequencies: np.ndarray) -> np.ndarray:
    """A mode's weights along paths of slowness `slowness` (s/m, NaN where the mode is missing),
    its last axis `frequencies` (Hz, increasing): 1 where it exists, fading in from each frequency
    below which it is missing and out to each above which it is over a fifth of that frequency (a
    higher mode leaks into the half-space at its cut-off), 0 where it is missing."""
    exists = np.isfinite(slowness)
    frequencies = np.asarray(frequencies)
    rows = exists.reshape(-1, frequencies.size)
    if rows.shape[0] == 0 or (rows == rows[0]).all():  # every path alike: one fade
        fades = _fades(rows[0], frequencies) if rows.shape[0] else np.zeros(frequencies.size)
        return np.broadcast_to(fades, exists.shape).copy()
    # Each pattern of where the mode exists faded once, the patterns told apart by their bits.
    packed = np.ascontiguousarray(np.packbits(rows, axis=1))
    keys = packed.view(np.dtype((np.void, packed.shape[1]))).ravel()
    _, first, which = np.unique(keys, return_index=True, return_inverse=True)
    weights = np.array([_fades(rows[i], frequencies) for i in first.tolist()])
    return weights[which.ravel()].reshape(exists.shape)


def _gamma(quality_factor: float) -> float:
    """Kjartansson's gamma of `quality_factor`: the phase velocity goes as the frequency to the
    power gamma."""
    return math.atan(1 / quality_factor) / math.pi


def _positive(frequencies: np.ndarray, quality_factor: float) -> np.ndarray:
    """`frequencies` (Hz) as an array; ValueError unless they are positive and the quality factor
    above 0."""
    if not quality_factor > 0:
        raise ValueError(f"quality_factor must be > 0, got {quality_factor}")
    checked = np.asarray(frequencies)
    if not (checked > 0).all():
        raise ValueError(f"The frequencies must be positive, got {frequencies}")
    return checked


def _fades(exists: np.ndarray, frequencies: np.ndarray) -> np.ndarray:
    """1 where a mode exists at `frequencies` (Hz, increasing) and 0 where not, fading in from
    each frequency below which it is missing and out to each above which it is, over a fifth of
    that frequency (the half-Gaussian of the wavelet's edges)."""
    weight = np.zeros(frequencies.size)
    bounds = np.flatnonzero(np.diff(np.concatenate(([0], exists.astype(np.int64), [0]))))
    for start, stop in zip(bounds[::2].tolist(), bounds[1::2].tolist(), strict=True):
        run = np.ones(stop - start)
        if start > 0:
            below = frequencies[start - 1]
            run *= 1 - np.exp(
                -0.5 * ((frequencies[start:stop] - below) / (EDGE_WIDTH * below)) ** 2
            )
        if stop < frequencies.size:
            above = frequencies[stop]
            run *= 1 - np.exp(
                -0.5 * ((above - frequencies[start:stop]) / (EDGE_WIDTH * above)) ** 2
            )
        weight[start:stop] = run
    return weight
