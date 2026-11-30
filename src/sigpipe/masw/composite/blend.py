"""One dispersion image per window position from the images of windows of several lengths centred
on it (the ladder): each frequency takes the lengths that resolve its wavelengths, weighed by the
frequency alone so that no seam runs through the image, up to the longest length the ground under
the window keeps laterally consistent (its two halves see the same image).

A window of aperture L resolves phase velocity to about Δv/v ≈ λ/L: long wavelengths need long
windows, while the high frequencies, which attenuate first and sample the shallow ground, are best
seen by shorter ones. The images are compared on one scale, from their noise floor 1/√N (random
phases sum to about it) to 1, the most a plane wave gives."""

import math
from collections.abc import Mapping, Sequence

import numpy as np

# The ladder's first rung, in receivers: the shortest window a dispersion image is made with.
FIRST_RUNG = 5


def ladder(n_receivers: int, max_share: float) -> tuple[int, ...]:
    """The window lengths tried, in receivers: 5, 9, 17, 33, 65 ... (each twice the aperture of
    the one before, odd, so that every one is centred on a receiver), up to `max_share` of the
    line's `n_receivers` (5 at least), and never past the line."""
    longest = min(n_receivers, max(FIRST_RUNG, int(n_receivers * max_share)))
    rungs: list[int] = []
    rung = FIRST_RUNG
    while rung <= longest:
        rungs.append(rung)
        rung = 2 * rung - 1
    return tuple(rungs)


def scaled(values: np.ndarray, n_receivers: int) -> np.ndarray:
    """A phase-shift image of `n_receivers` traces from its noise floor (0) to a plane wave's (1)."""
    floor = 1 / math.sqrt(n_receivers)
    return np.clip((np.asarray(values, dtype=np.float64) - floor) / (1 - floor), 0.0, 1.0)


def rung_weights(
    fs: np.ndarray, lengths_m: np.ndarray, v_ref: float, beta: float, sigma: float
) -> np.ndarray:
    """[n_rungs, n_f]: each rung's weight at each frequency, a window of length L weighing most
    where L is `beta` times the wavelength a wave at `v_ref` has there (the line's typical phase
    velocity), log-normally with width `sigma`; the longest rung holds alone below its band, the
    shortest above it."""
    fs = np.asarray(fs, dtype=np.float64)
    lengths = np.asarray(lengths_m, dtype=np.float64)
    target = beta * v_ref / np.maximum(fs, 1e-9)  # [n_f], m
    ratio = lengths[:, None] / target[None, :]
    weights = np.exp(-0.5 * (np.log(ratio) / sigma) ** 2)
    longest, shortest = int(np.argmax(lengths)), int(np.argmin(lengths))
    weights[longest] = np.where(ratio[longest] < 1, 1.0, weights[longest])
    weights[shortest] = np.where(ratio[shortest] > 1, 1.0, weights[shortest])
    return weights


def blend(images: Sequence[np.ndarray], weights: np.ndarray) -> np.ndarray:
    """The images [n_f, n_v] of the rungs, each frequency's row their weighted mean by `weights`
    [n_rungs, n_f]."""
    stack = np.stack([np.asarray(image, dtype=np.float64) for image in images])
    w = np.asarray(weights, dtype=np.float64)[:, :, None]
    return (stack * w).sum(axis=0) / np.maximum(w.sum(axis=0), 1e-12)


def columns_agree(a: np.ndarray, b: np.ndarray, vs: np.ndarray, vmin: float) -> np.ndarray:
    """Each frequency's agreement between two images [n_f, n_v]: the correlation of their columns
    from `vmin` up (below, a correlation's zero lag or a mute's edge holds no surface wave)."""
    keep = np.asarray(vs) >= vmin
    x = np.asarray(a, dtype=np.float64)[:, keep]
    y = np.asarray(b, dtype=np.float64)[:, keep]
    x = x - x.mean(axis=1, keepdims=True)
    y = y - y.mean(axis=1, keepdims=True)
    spread = np.sqrt((x * x).sum(axis=1) * (y * y).sum(axis=1))
    return (x * y).sum(axis=1) / np.maximum(spread, 1e-12)


def top_rung(rungs: Sequence[int], agreements: Mapping[int, float], rho: float) -> int:
    """The longest rung of `rungs` (shortest first) reached before one whose two halves agree
    less than `rho` (`agreements`, by rung) or have none to compare."""
    top = rungs[0]
    for rung in rungs[1:]:
        agreement = agreements.get(rung)
        if agreement is None or agreement < rho:
            break
        top = rung
    return top


def lateral_median(values: Sequence[int], size: int) -> list[int]:
    """`values` along the line, each the lower median of itself and its neighbours within
    `size` // 2 (fewer at the line's ends): a lone longer rung between shorter ones is no
    lateral change."""
    half = size // 2
    smoothed: list[int] = []
    for i in range(len(values)):
        window = sorted(values[max(0, i - half) : i + half + 1])
        smoothed.append(window[(len(window) - 1) // 2])
    return smoothed
