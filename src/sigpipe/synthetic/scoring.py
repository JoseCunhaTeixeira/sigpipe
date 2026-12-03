"""The scores every step of the project is judged by on the synthetic library, each against the
truth `lines.make_line` records (`lines.Truth`): the mute (`mute_score`), M0 (`m0_score`,
`windows_within_5`), the window length (`length_ratio`), the image's band and grid (`band_kept`,
`grid_kept`) and the inversion's Vs (`vs_score`).

What they share:
- A share or a median of nothing is NaN, not a 0 or a 1: a shot with no body wave outside the
  surface waves' window has none for its mute to remove, a true M0 with no frequency has none for
  a band to hold. A caller averaging scores over lines leaves the NaN out (np.nanmean).
- The points where a curve is not finite (M0 where the image holds no energy; the truth where
  the ground's M0 is not found, which is drawn to exist on modes.GRID and searched for elsewhere)
  are left out of the M0 error, which then says nothing of the points a curve skips:
  `M0Score.covered`, the share of the truth's finite points the curve holds, counts them against
  it.
- The truth's M0 is computed at the frequencies asked (`Truth.m0_under`). A passive line's records
  compute the modes on modes.GRID's half hertz and interpolate between them: where M0 changes
  faster than that (two modes nearly meeting, on a stiff crust), their ridge leaves the truth
  between GRID's frequencies, over a little of the band, on a few lines.
- A shot's parts and windows come from the truth (`Truth.parts`, `Truth.surface_window`); a mute is
  scored on the record it was applied to, noise and bad traces included.
- "Within 5 %" is |error| <= 0.05 + 1e-9: an error of exactly 5 % is within 5 %, and floats round
  it up (1.05 * v / v - 1 is 0.05000000000000004).
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from sigpipe.masw.images import WindowImage
from sigpipe.synthetic.grounds import Ground
from sigpipe.synthetic.lines import Truth

# The error "within 5 %" allows: 5 %, and the rounding of floats.
_WITHIN_5 = 0.05 + 1e-9
# A mute's mask scales each sample by 0 to 1: this much past either end is the rounding of
# muted / raw, a mute applied to the record as written in float32 included (two roundings of
# float32's, and a margin).
_MASK_ROUNDING = 4 * float(np.finfo(np.float32).eps)


@dataclass(frozen=True, slots=True)
class MuteScore:
    """A mute's scores, shares of energy (NaN: no energy to share): `surface_kept`, the share of
    the true surface waves it keeps, and `other_removed`, the share of the true body waves and air
    wave outside the surface waves' window that it removes."""

    surface_kept: float
    other_removed: float


@dataclass(frozen=True, slots=True)
class M0Score:
    """An M0 curve's scores (NaN: nothing to score): `median_error`, the median of
    |vs / true - 1| over the points both curves hold, `within_5`, the share of those within 5 %,
    and `covered`, the share of the truth's finite points at which the curve is finite. The error
    and its share are blind to the points the curve skips: `covered` counts them against it."""

    median_error: float
    within_5: float
    covered: float


def mute_score(
    raw: np.ndarray,
    muted: np.ndarray,
    surface: np.ndarray,
    body: np.ndarray,
    window: np.ndarray,
    sampling_hz: float,
) -> MuteScore:
    """The scores of the mute that made `muted` of the record `raw` (receivers, samples), against
    its shot's true parts, `surface` and `body` (`Truth.parts`: the surface waves, and the body
    waves and air wave), and its surface windows `window` (`Truth.surface_window`: receivers, 2;
    s), the records sampled at `sampling_hz`. The mute is the mask muted / raw where raw is not 0,
    which must be one, 0 to 1 at every sample and 0 where raw is (ValueError otherwise: a muted
    record on another time axis, or another record, would score plausibly and wrongly), and both
    scores are shares of energy (the sum of squares):
    - surface_kept: of `surface`, the energy the mask keeps, ‖mask·surface‖² / ‖surface‖²;
    - other_removed: of `body` outside each trace's window, the energy the mask removes,
      1 - ‖mask·body‖² / ‖body‖². The window runs from its first sample to its last: under it a
      mute cannot tell a body wave from the surface waves, so it earns nothing for removing one
      and loses nothing for keeping one. A trace with no window (NaN: no surface waves) has all
      its body waves outside it.

    The samples where `raw` is 0 are left out of both: a mute cannot change them, and a dead trace
    is all zeros. A share with no energy to share is NaN. ValueError on arrays that are not one
    shape (receivers, samples), a window that is not (receivers, 2), a sampling rate that is not
    finite and > 0."""
    raw, muted, surface, body, window = (
        np.asarray(x, dtype=np.float64) for x in (raw, muted, surface, body, window)
    )
    if not (raw.ndim == 2 and raw.shape == muted.shape == surface.shape == body.shape):
        raise ValueError(
            "raw, muted, surface and body must be arrays of one shape (receivers, samples), got "
            f"shapes {raw.shape}, {muted.shape}, {surface.shape} and {body.shape}"
        )
    if window.shape != (raw.shape[0], 2):
        raise ValueError(
            f"window must be of shape (receivers, 2) = {(raw.shape[0], 2)}, got {window.shape}"
        )
    if not (math.isfinite(sampling_hz) and sampling_hz > 0):
        raise ValueError(f"sampling_hz must be finite and > 0, got {sampling_hz}")
    alive = raw != 0
    mask = np.divide(muted, raw, out=np.zeros_like(raw), where=alive)
    inside = (mask >= -_MASK_ROUNDING) & (mask <= 1 + _MASK_ROUNDING)
    if not (inside.all() and not muted[~alive].any()):
        raise ValueError(
            "muted / raw must be a mask from 0 to 1 at every sample, and muted 0 where raw is (a "
            "mute scales each sample of the record it is applied to): muted is not raw's, or not "
            "on its time axis"
        )
    first = np.rint(window[:, :1] * sampling_hz)
    last = np.rint(window[:, 1:] * sampling_hz)
    n = np.arange(raw.shape[1])
    outside = alive & ~((n >= first) & (n <= last))  # a NaN window holds no sample
    return MuteScore(
        _energy_share(mask * surface, surface, alive),
        1 - _energy_share(mask * body, body, outside),
    )


def m0_score(fs: np.ndarray, vs: np.ndarray, true_vs_at_fs: np.ndarray) -> M0Score:
    """The scores of the M0 curve `vs` (m/s) against the true M0 `true_vs_at_fs` (m/s), both at
    the frequencies `fs` (Hz): the median of |vs / true - 1| and the share of the points within
    5 %, over the points where both curves are finite (a NaN or infinite pick is no pick: M0 is
    not picked where the image holds no energy; the truth has none where the ground's M0 is not
    found), and `covered`, the share of the truth's finite points at which the curve is finite.

    The error says nothing of the points the curve skips: one picked at 3 of 46 frequencies, all
    right, has a median error of 0, all its points within 5 %, and is covered at 3/46. A step that
    must not reward skipping reads `covered` beside the error. A NaN in the truth is no point to
    cover. With no point of both curves, the error and its share are NaN; with no finite truth
    point, `covered` is NaN too. ValueError on curves that are not one shape."""
    f, v, true = (np.asarray(x, dtype=np.float64) for x in (fs, vs, true_vs_at_fs))
    if not f.shape == v.shape == true.shape:
        raise ValueError(
            f"fs, vs and true_vs_at_fs must be one shape, got shapes {f.shape}, {v.shape} and "
            f"{true.shape}"
        )
    known = np.isfinite(true)
    covered = float(np.mean(np.isfinite(v[known]))) if known.any() else math.nan
    scored = np.isfinite(v) & known
    if not scored.any():
        return M0Score(math.nan, math.nan, covered)
    error = np.abs(v[scored] / true[scored] - 1)
    return M0Score(float(np.median(error)), float(np.mean(error <= _WITHIN_5)), covered)


def windows_within_5(scores: Sequence[M0Score]) -> float:
    """The share of a line's windows (their `m0_score`s) whose median M0 error is within 5 %. A
    window is within 5 % by the points its curve holds, however few: one picked at 3 of 46
    frequencies, all right, is within 5 %, and its `covered` says how little of the truth it
    covers, to be read beside this share. A window with no median error (NaN: nothing of its
    curve to score) is not within 5 %: a window nothing was picked in is a miss, not a window
    left out. NaN for no window."""
    if not scores:
        return math.nan
    return sum(score.median_error <= _WITHIN_5 for score in scores) / len(scores)


def m0_change(
    truth: Truth, receiver_x: np.ndarray, window: int, frequency_hz: float = 15.0
) -> float:
    """How much the true M0 at `frequency_hz` changes along a line: the largest over the smallest
    of its values under the windows of `window` receivers (`receiver_x`, m, in their order) one
    receiver apart. NaN where it is missing under every window, or where no window fits."""
    x = np.asarray(receiver_x, dtype=np.float64)
    fs = np.array([frequency_hz])
    under = np.array(
        [
            truth.m0_under(float(x[i]), float(x[i + window - 1]), fs)[0]
            for i in range(x.size - window + 1)
        ]
    )
    found = under[np.isfinite(under)]
    return float(found.max() / found.min()) if found.size else math.nan


# A peak of an image lies within this share of the true M0 to be the truth's.
RIDGE_WITHIN = 0.05


def ridge_error(image: WindowImage | None, true_vs: np.ndarray, fs: np.ndarray) -> float:
    """The yardstick's error of `image` against the true M0 `true_vs` (m/s) at the frequencies
    `fs` (Hz). At each frequency the truth holds, the image is read there alone (its row at the
    nearest of its frequencies, nothing tracked from one frequency to the next): its slowest
    interior peak along velocity above its noise floor, a person's M0 there. The error is 1 minus
    the share of those frequencies where that peak lies within RIDGE_WITHIN of the truth: a
    frequency outside the image's band, or with no peak above the floor, counts against it. It
    shares nothing with the workflow's reading (sigpipe.masw.reading). 1 for no image; NaN where
    the truth holds no finite frequency."""
    truth = np.asarray(true_vs, dtype=np.float64)
    at = np.asarray(fs, dtype=np.float64)
    held = np.isfinite(truth)
    if not held.any():
        return math.nan
    if image is None:
        return 1.0
    v = image.values
    peak = (v[:, 1:-1] > v[:, :-2]) & (v[:, 1:-1] >= v[:, 2:]) & (v[:, 1:-1] > image.noise_floor)
    slowest = np.where(peak.any(axis=1), image.vs[peak.argmax(axis=1) + 1], np.nan)
    asked, true_there = at[held], truth[held]
    half_step = 0.5 * float(np.median(np.diff(image.fs))) if image.fs.size > 1 else 0.0
    inside = (asked >= image.fs[0] - half_step) & (asked <= image.fs[-1] + half_step)
    read = slowest[np.abs(image.fs[None, :] - asked[:, None]).argmin(axis=1)]
    hit = inside & np.isfinite(read) & (np.abs(read / true_there - 1) <= RIDGE_WITHIN)
    return float(1.0 - hit.mean())


def length_ratio(errors_by_length: Mapping[int, float], chosen: int) -> float:
    """The error of the `chosen` window length over the best length's: the M0 error of each
    length that was tried (`errors_by_length`), the least of them the best. 1 for the best length.
    A best error of 0 makes the ratio 1 for a chosen error of 0 too, and infinite for any other.
    The lengths with no error (NaN) are left out of the best; NaN if the chosen length has none.
    ValueError if `chosen` is not a length that was tried."""
    if chosen not in errors_by_length:
        tried = ", ".join(str(length) for length in sorted(errors_by_length))
        raise ValueError(f"The chosen length {chosen} is not among the lengths scored ({tried})")
    error = errors_by_length[chosen]
    if math.isnan(error):
        return math.nan
    best = min(e for e in errors_by_length.values() if not math.isnan(e))
    if error == best:
        return 1.0
    return math.inf if best == 0 else error / best


def vs_score(depths: np.ndarray, vs: np.ndarray, true_ground: Ground, informed_m: float) -> float:
    """The median of |Vs / true - 1| of a model down to the depth informed, `informed_m` (m,
    itself included). `vs` (m/s) is the model's Vs at each of `depths` (m, finite and >= 0), which
    the caller samples as it likes, every 0.1 m say: each depth counts once, so evenly spaced ones
    weigh each metre alike. The truth at a depth is the Vs of its layer in `true_ground`, the
    half-space's under the last interface; at an interface's own depth, the layer below it. The
    depths where the model has no Vs (NaN) are left out; with none left, NaN.

    The truth is the elastic Vs of the ground. The attenuation's dispersion makes the records' M0
    faster than the elastic one above shots.Q_REFERENCE_HZ (10 Hz) and slower below it, by about
    gamma·(c/U)·ln(f / 10 Hz) (shots.attenuated_phase_velocities; at 120 Hz, 2.7 % faster at Q 30
    and 8.2 % at Q 10 where M0 is not dispersive, more where it is steep): an elastic inversion of
    these lines reads the layers the high frequencies inform high, by several % on the lines of
    low Q, and the deep ones informed below 10 Hz a little low. Allowing for it is the inversion
    step's: each line's Q is its truth's (lines.Truth.q, 10 to 60 on shot lines, 30 to 60 on
    passive ones). ValueError on depths and a model that are not one 1D shape, or depths that are
    not finite and >= 0."""
    z, v = np.asarray(depths, dtype=np.float64), np.asarray(vs, dtype=np.float64)
    if z.ndim != 1 or z.shape != v.shape:
        raise ValueError(f"depths and vs must be one 1D shape, got shapes {z.shape} and {v.shape}")
    if not (np.isfinite(z) & (z >= 0)).all():
        raise ValueError(f"The depths must be finite and >= 0, got {depths}")
    interfaces = np.cumsum(true_ground.thickness[:-1])  # the half-space's thickness is ignored
    true = np.asarray(true_ground.vs)[np.searchsorted(interfaces, z, side="right")]
    scored = (z <= informed_m) & ~np.isnan(v)
    if not scored.any():
        return math.nan
    return float(np.median(np.abs(v[scored] / true[scored] - 1)))


def band_kept(image_band: tuple[float, float], true_fs: np.ndarray) -> float:
    """The share of `true_fs` (Hz: the frequencies where the true M0 holds energy) that lie inside
    `image_band` ((low, high) Hz, ends included): how much of the true M0 the image's band holds.
    NaN frequencies are left out; with none left, NaN. ValueError on a band that is not
    low <= high."""
    return _share_inside(image_band, true_fs, "image_band")


def grid_kept(velocity_range: tuple[float, float], true_vs: np.ndarray) -> float:
    """The share of `true_vs` (m/s: the true M0's velocities at the frequencies where it holds
    energy) that lie inside `velocity_range` ((low, high) m/s, ends included): how much of the
    true M0 the image's velocities hold, so 1 for a ridge that is not truncated. NaN velocities
    are left out; with none left, NaN. ValueError on a range that is not low <= high."""
    return _share_inside(velocity_range, true_vs, "velocity_range")


def _energy_share(part: np.ndarray, whole: np.ndarray, where: np.ndarray) -> float:
    """‖part‖² / ‖whole‖² over the samples `where`; NaN where `whole` holds no energy."""
    total = float(np.sum(whole**2, where=where))
    if total == 0:
        return math.nan
    return float(np.sum(part**2, where=where)) / total


def _share_inside(span: tuple[float, float], values: np.ndarray, name: str) -> float:
    """The share of the non-NaN `values` within `span` (low, high), ends included; NaN for none."""
    low, high = span
    if not low <= high:
        raise ValueError(f"{name} must be (low, high) with low <= high, got {span}")
    kept = np.asarray(values, dtype=np.float64)
    kept = kept[~np.isnan(kept)]
    if kept.size == 0:
        return math.nan
    return float(np.mean((kept >= low) & (kept <= high)))
