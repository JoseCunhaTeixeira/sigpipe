"""A window's dispersion image at given settings, made in memory from a line's records: the
phase shift (sigpipe.algorithms.dispersion.phase_shift) of each shot over the window's traces off
the source, the shots' images stacked as PAC stacks an active window's (linearly) or by their
square root (the yardstick's other stacking); a passive window's from its virtual shot, the
correlations of its receivers with its first, stacked over the record's segments as PAC stacks
correlations (phase-weighted) or linearly."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np

from sigpipe.algorithms.dispersion.phase_shift import phase_shift
from sigpipe.algorithms.stacking.stream.phase_weighted import pws
from sigpipe.base.dispersion_image import DispersionImage
from sigpipe.masw.windows.models import MASWWindow

type Stacking = Literal["linear", "root", "phase_weighted"]
# The stackings each kind of window takes, PAC's first.
ACTIVE_STACKINGS: tuple[Stacking, ...] = ("linear", "root")
PASSIVE_STACKINGS: tuple[Stacking, ...] = ("phase_weighted", "linear")
# A passive record's segments, s, as the sheets cut them.
SEGMENT_S = 2.0


@dataclass(frozen=True, slots=True)
class WindowImage:
    """A window's image: its frequencies `fs` (Hz), velocities `vs` (m/s) and `values`
    (frequencies by velocities), made of `traces` traces a shot (the fewest of its shots)."""

    fs: np.ndarray
    vs: np.ndarray
    values: np.ndarray
    traces: int

    @property
    def noise_floor(self) -> float:
        """The level noise alone reaches in an image of `traces` traces: 2/√traces."""
        return 2.0 / math.sqrt(self.traces)


def from_dispersion_image(image: DispersionImage, traces: int) -> WindowImage:
    """A window's image as PAC's pipeline saved it (`image`, its fv_map frequencies by velocities,
    the phase shift's scale: each shot's image over its traces, stacked as their mean), made of
    `traces` traces a shot."""
    return WindowImage(
        np.asarray(image.fs, dtype=np.float64),
        np.asarray(image.vs, dtype=np.float64),
        np.asarray(image.fv_map, dtype=np.float64),
        traces,
    )


def virtual_shot(
    xt: np.ndarray,
    sampling_hz: float,
    band: tuple[float, float],
    segment_s: float = SEGMENT_S,
    stacking: Stacking = "phase_weighted",
) -> np.ndarray:
    """The correlations of each receiver of `xt` (receivers, samples) with the first (receivers,
    lags), as a passive pipeline makes them: the record cut into segments of `segment_s`, each
    whitened inside `band` and correlated without wrapping, the segments stacked phase-weighted
    (PAC's) or linearly; their causal and acausal sides added, as noise from either direction has
    them."""
    n = round(segment_s * sampling_hz)
    segments = xt[:, : xt.shape[1] // n * n].reshape(xt.shape[0], -1, n)
    spectra = np.fft.rfft(segments, axis=2)
    f = np.fft.rfftfreq(n, 1 / sampling_hz)
    inside = (f >= band[0]) & (f <= band[1])
    whitened = np.fft.irfft(np.where(inside, spectra / (np.abs(spectra) + 1e-300), 0.0), n, axis=2)
    padded = np.fft.rfft(whitened, n=2 * n, axis=2)
    each = np.fft.irfft(padded * np.conj(padded[:1]), 2 * n, axis=2)  # receivers, segments, lags
    if stacking == "linear":
        full = each.sum(axis=1)
    elif stacking == "phase_weighted":
        full = np.stack([pws(each[r], nu=2) for r in range(each.shape[0])])
    else:
        raise ValueError(f"a virtual shot is stacked phase-weighted or linearly, not {stacking!r}")
    return full[:, :n] + np.concatenate((full[:, :1], full[:, :-n:-1]), axis=1)


def window_image(
    records: Mapping[str, np.ndarray],
    receiver_x: np.ndarray,
    window: MASWWindow,
    sampling_hz: float,
    band: tuple[float, float],
    velocities: tuple[float, float, int],
    stacking: Stacking | None = None,
    *,
    passive: bool = False,
) -> WindowImage | None:
    """The image of `window` over `band` (Hz) and `velocities` (least, most m/s, and how many),
    from `records` (receivers, samples, by file name) at `receiver_x` (m): each shot's phase shift
    over the window's traces off its source, the images stacked by `stacking` (None: PAC's,
    linear; or root); a `passive` window's from each record's virtual shot (None: phase-weighted;
    or linear), the images of its records averaged. None where the window keeps no shot."""
    if not window.selected_files:
        return None
    receivers = np.array(window.receiver_indices)
    x = receiver_x[receivers]
    allowed = PASSIVE_STACKINGS if passive else ACTIVE_STACKINGS
    method = stacking or allowed[0]
    if method not in allowed:
        kind = "passive" if passive else "active"
        raise ValueError(f"an {kind} window is stacked by one of {allowed}, not {method!r}")
    low, high, count = velocities
    images: list[np.ndarray] = []
    traces = receivers.size
    fs = vs = np.empty(0)
    for path, acquisition in zip(window.selected_files, window.acquisitions, strict=True):
        xt = records[path.name][receivers]
        if passive:
            xt, offsets = virtual_shot(xt, sampling_hz, band, SEGMENT_S, method), x - x[0]
        else:
            offsets = np.abs(x - acquisition.source.x)
        keep = offsets > 0  # a trace at the source holds no wave to shift
        traces = min(traces, int(keep.sum()))
        fs, vs, image = phase_shift(
            xt[keep], sampling_hz, offsets[keep], fmin=band[0], fmax=band[1], vmin=low, vmax=high,
            nv=count,
        )  # fmt: skip
        images.append(image)
    cube = np.stack(images)
    values = np.mean(np.sqrt(cube), axis=0) ** 2 if method == "root" else cube.mean(axis=0)
    return WindowImage(np.asarray(fs), np.asarray(vs), values, traces)
