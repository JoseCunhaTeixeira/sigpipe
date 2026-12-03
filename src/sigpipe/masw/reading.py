"""The workflow's reading of a window's image, without the truth: the slowest ridge followed from
its low-frequency lobe up (M0, the slowest ridge everywhere: a wide lobe at the low frequencies,
thinning at the high ones), and whether it reads clean: covering most of the band, rising into
its lobe at the low frequencies, with no break, that is, neither a big jump (a leap its
neighbouring frequencies do not share: onto another mode or a blob of noise, and back) nor a gap
inside the band. A small smooth bump (a velocity inversion) is kept, a smooth or wide ridge reads
as clean as a sharp one, and nothing rewards sharpness, depth or a setting. The line's window
length is the one whose images read clean at the most xmids, the most consistent between
neighbouring xmids on a tie, then the shorter. The yardstick's reading against the truth
(sigpipe.synthetic.scoring.ridge_error) shares nothing with this one. The shares below are set
once, for every line: none is fitted to a line or to the truth."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from sigpipe.masw.images import WindowImage
from sigpipe.masw.quality.signal import snr_reach

# A reading is clean where it covers at least this share of the band...
CLEAN_COVER = 0.7
# ...breaks nowhere: no step of more than BIG_JUMP in the logarithm of velocity, one frequency to
# the next, that is also BIG_TIMES its neighbouring steps, and no gap inside the band longer than
# GAP_STEPS frequencies...
BIG_JUMP = 0.08
BIG_TIMES = 4.0
GAP_STEPS = 2
# ...and its lowest third of frequencies lies at least RISE above its highest third.
RISE = 0.02


@dataclass(frozen=True, slots=True)
class RidgeReading:
    """An image's slowest ridge: `vs` (m/s) at `fs` (Hz), NaN where it holds none; the share of
    the band it `covered`, its `jumps` (its breaks: big jumps and gaps inside the band), whether
    it `rises` into a low-frequency lobe, and whether it reads `clean`."""

    fs: np.ndarray
    vs: np.ndarray
    covered: float
    jumps: int
    rises: bool
    clean: bool


def _peaks(image: WindowImage) -> list[np.ndarray]:
    """Each frequency's interior peaks along velocity above the image's noise floor (m/s,
    slowest first)."""
    v = image.values
    peak = (v[:, 1:-1] > v[:, :-2]) & (v[:, 1:-1] >= v[:, 2:]) & (v[:, 1:-1] > image.noise_floor)
    return [image.vs[np.flatnonzero(row) + 1] for row in peak]


def _breaks(vs: np.ndarray) -> int:
    """The big jumps and the gaps inside the band of a ridge `vs` (NaN where none)."""
    found = np.flatnonzero(np.isfinite(vs))
    if found.size < 2:
        return 0
    gaps = int(np.sum(np.diff(found) > GAP_STEPS + 1))
    steps = np.abs(np.diff(np.log(vs[found])))
    jumps = 0
    for k, step in enumerate(steps):
        shared = max(steps[k - 1] if k > 0 else 0.0, steps[k + 1] if k + 1 < steps.size else 0.0)
        if step > BIG_JUMP and step > BIG_TIMES * shared:
            jumps += 1
    return gaps + jumps


def read_ridge(image: WindowImage | None) -> RidgeReading:
    """The slowest ridge of `image`: from the slowest peak at the lowest frequency with energy,
    then at each higher frequency the peak nearest to the last one read (none: the ridge missing
    there); with its share of the band, its breaks, its rise and whether it reads clean. An image
    with nothing above its floor, or none, reads no ridge and is not clean."""
    if image is None:
        empty = np.empty(0)
        return RidgeReading(empty, empty, 0.0, 0, False, False)
    peaks = _peaks(image)
    vs = np.full(image.fs.size, np.nan)
    start = next((k for k, row in enumerate(peaks) if row.size), None)
    if start is not None:
        last = float(peaks[start][0])
        vs[start] = last
        for k in range(start + 1, image.fs.size):
            row = peaks[k]
            if row.size:
                last = float(row[np.argmin(np.abs(np.log(row / last)))])
                vs[k] = last
    found = np.isfinite(vs)
    covered = float(found.mean()) if vs.size else 0.0
    jumps = _breaks(vs)
    held = vs[found]
    third = max(1, held.size // 3)
    rises = held.size >= 3 and float(np.median(held[:third])) > (1 + RISE) * float(
        np.median(held[-third:])
    )
    clean = covered >= CLEAN_COVER and jumps == 0 and rises
    return RidgeReading(image.fs, vs, covered, jumps, bool(rises), bool(clean))


def _inconsistency(readings: Sequence[RidgeReading]) -> float:
    """The median, over neighbouring xmids, of the median |log| ratio of their ridges where both
    hold one: how much the ridges change from one xmid to the next (inf: no pair to compare)."""
    changes = []
    for a, b in pairwise(readings):
        if a.vs.shape != b.vs.shape:
            continue
        both = np.isfinite(a.vs) & np.isfinite(b.vs)
        if both.any():
            changes.append(float(np.median(np.abs(np.log(a.vs[both] / b.vs[both])))))
    return float(np.median(changes)) if changes else math.inf


def choose_line_length(readings: Mapping[int, Sequence[RidgeReading]]) -> int:
    """The line's window length among `readings` (each length's readings, by xmid along the
    line): the one whose images read clean at the most xmids; on a tie, the one whose ridges change
    least between neighbouring xmids; then the shorter."""
    if not readings:
        raise ValueError("a window length is chosen among at least one length")
    return min(
        readings,
        key=lambda length: (
            -sum(r.clean for r in readings[length]),
            _inconsistency(readings[length]),
            length,
        ),
    )


def nearest_shot(reading: RidgeReading) -> float | None:
    """A window's nearest shot (m from its middle): half the longest wavelength its ridge
    resolves, so that the near field does not bend the longest wavelengths its image holds (the
    rule PAC's workflow kept on its trial curves); None where the reading holds no ridge."""
    found = np.isfinite(reading.vs)
    if not found.any():
        return None
    return float(np.max(reading.vs[found] / reading.fs[found])) / 2


def farthest_shot(
    measured: Sequence[tuple[np.ndarray, np.ndarray]], threshold_db: float, bin_m: float
) -> float | None:
    """A window's farthest shot (m from its middle): how far from the shots its own traces still
    carry the wave, G1's rule for the line's reach (snr_reach: `measured`, each of its records'
    offsets and SNRs, binned every `bin_m` m, where their median falls under `threshold_db`) on the
    window's traces alone; None where it never falls under."""
    return snr_reach(measured, threshold_db, bin_m)
