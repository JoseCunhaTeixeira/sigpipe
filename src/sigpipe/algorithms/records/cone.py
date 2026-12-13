"""The cone of a record's arrivals from its shot holding a fraction of its energy over noise, as a
dispersion image weighs it; call energy_cone."""

import numpy as np
from scipy.fft import fft, fftfreq, ifft
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import hilbert, medfilt

from sigpipe.algorithms.records.processing.whitening.savgol import whitened_spectra
from sigpipe.objects.acquisition.acquisition import known_acquisition
from sigpipe.objects.records.cone import Cone
from sigpipe.objects.records.stream import Stream

# The fronts and backs searched: lines through the shot at these velocities (m/s), a back
# `PULSE_DURATIONS_S` after its line.
FRONT_VELOCITIES_M_PER_S = np.geomspace(100.0, 20_000.0, 60)
BACK_VELOCITIES_M_PER_S = np.geomspace(20.0, 2_000.0, 60)
PULSE_DURATIONS_S = np.concatenate(([0.0], np.geomspace(0.01, 2.0, 40)))
# A back this close to the front, a fraction of the front's velocity, is none (Mute's bounds apart).
VELOCITY_GAP_FRACTION = 0.05
# A trace's noise is its median after the slowest arrival, or in the record's last third where
# that leaves fewer samples than this.
MIN_NOISE_SAMPLE_COUNT = 10


def energy_cone(
    stream: Stream,
    band_hz: tuple[float, float],
    kept_fraction: float,
    *,
    slowest_velocity_m_per_s: float = 80.0,
    padding_s: float = 0.05,
    smoothing_hz: float = 1.0,
    neighbour_count: int = 5,
) -> Cone:
    """The narrowest cone from `stream`'s shot (its time zero) holding `kept_fraction` of its energy
    over noise as a dispersion image weighs it (energy_over_noise): its front the latest line
    through the shot (FRONT_VELOCITIES_M_PER_S) with at most 1 - `kept_fraction` of that energy
    before it, none where the earliest has more; its back the line and pulse
    (BACK_VELOCITIES_M_PER_S, PULSE_DURATIONS_S) with at least `kept_fraction` before it and the
    least time kept, slower than the front, none where it keeps the whole record. A record without
    energy over noise keeps everything."""
    if not 0 < kept_fraction < 1:
        raise ValueError(f"kept_fraction must be between 0 and 1. Got {kept_fraction}.")
    energy = energy_over_noise(
        stream,
        band_hz,
        slowest_velocity_m_per_s=slowest_velocity_m_per_s,
        padding_s=padding_s,
        smoothing_hz=smoothing_hz,
        neighbour_count=neighbour_count,
    )
    cumulative = np.cumsum(energy, axis=1)
    total = float(cumulative[:, -1].sum())
    if total <= 0:
        return Cone(max_velocity_m_per_s=None, min_velocity_m_per_s=None, pulse_duration_s=0.0)
    times_s = np.asarray(stream.times_s, dtype=float)
    offsets_m = np.asarray(known_acquisition(stream.acquisition).offsets_m, dtype=float)
    traces = np.arange(offsets_m.size)

    def before(cut_times_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The energy before each line of cut times (one a row, a time a trace), and where each
        cuts (the samples it keeps before it, a trace each)."""
        samples = np.minimum(np.searchsorted(times_s, cut_times_s), times_s.size)
        found = np.where(samples > 0, cumulative[traces, np.maximum(samples - 1, 0)], 0.0)
        return found.sum(axis=-1), samples

    fronts, _ = before(offsets_m / FRONT_VELOCITIES_M_PER_S[:, None])
    # From the slowest (the latest line) on: the first leaving little enough before it.
    quiet = np.flatnonzero(fronts <= (1 - kept_fraction) * total)
    front = float(FRONT_VELOCITIES_M_PER_S[quiet[0]]) if quiet.size else None
    best: tuple[float, float, float] | None = None
    velocities = BACK_VELOCITIES_M_PER_S[::-1]  # the earliest line first
    if front is not None:
        velocities = velocities[velocities < front / (1 + VELOCITY_GAP_FRACTION)]
    for pulse_s in PULSE_DURATIONS_S:
        kept, samples = before(offsets_m / velocities[:, None] + pulse_s)
        enough = np.flatnonzero(kept >= kept_fraction * total)
        if not enough.size:
            continue
        first = enough[0]  # the earliest line keeping enough at this pulse
        area_s = float(times_s[np.minimum(samples[first], times_s.size - 1)].sum())
        if best is None or area_s < best[0]:
            best = (area_s, float(velocities[first]), float(pulse_s))
    if best is None or best[0] >= (1 - 1e-3) * offsets_m.size * times_s[-1]:
        return Cone(max_velocity_m_per_s=front, min_velocity_m_per_s=None, pulse_duration_s=0.0)
    return Cone(max_velocity_m_per_s=front, min_velocity_m_per_s=best[1], pulse_duration_s=best[2])


def energy_over_noise(
    stream: Stream,
    band_hz: tuple[float, float],
    *,
    slowest_velocity_m_per_s: float = 80.0,
    padding_s: float = 0.05,
    smoothing_hz: float = 1.0,
    neighbour_count: int = 5,
) -> np.ndarray:
    """Each sample's energy over its trace's noise, as a dispersion image weighs the record (the
    phase shift divides each trace's spectrum by its own amplitude): each trace, its one-sample
    spikes taken out, whitened over `band_hz` (its spectrum, zeros as long as the record after
    it, over its magnitude smoothed over `smoothing_hz`, whitened_spectra, nothing outside the
    band; its low edge raised to a period of the record at least); its envelope squared, smoothed over a period of the band's low edge,
    less its noise (its median after the slowest arrival, `offset / slowest_velocity_m_per_s +
    padding_s`, else in the record's last third); the median of `neighbour_count` neighbouring
    traces along the line."""
    amplitudes = np.asarray(stream.amplitudes, dtype=float)
    sample_count = amplitudes.shape[1]
    times_s = np.asarray(stream.times_s, dtype=float)
    sampling_frequency_hz = stream.sampling_frequency_hz
    low_hz = max(band_hz[0], sampling_frequency_hz / sample_count)
    # Each trace followed by as many zeros: the whitening and the envelope spread each arrival
    # both ways, which would wrap the spectrum's circle from the record's start to its end.
    padded_count = 2 * sample_count
    frequencies_hz = np.abs(fftfreq(padded_count, 1 / sampling_frequency_hz))
    bin_count = max(3, round(smoothing_hz * padded_count / sampling_frequency_hz))
    spectra = whitened_spectra(
        np.asarray(fft(medfilt(amplitudes, (1, 3)), n=padded_count, axis=1)),
        smoothing_bin_count=bin_count + 1 - bin_count % 2,  # odd
        smoothing_order=0,
        water_level=1e-10,
    )
    inside = (frequencies_hz >= low_hz) & (frequencies_hz <= band_hz[1])
    whitened = np.real(np.asarray(ifft(np.where(inside, spectra, 0.0), axis=1)))
    envelope = np.abs(np.asarray(hilbert(whitened, axis=1)))[:, :sample_count]
    period = max(1, round(sampling_frequency_hz / low_hz))
    power = uniform_filter1d(envelope**2, period, axis=1)
    offsets_m = np.asarray(known_acquisition(stream.acquisition).offsets_m, dtype=float)
    energy = np.zeros_like(power)
    for trace, offset_m in enumerate(offsets_m):
        if not power[trace].any():
            continue
        quiet = times_s > offset_m / slowest_velocity_m_per_s + padding_s
        if quiet.sum() < MIN_NOISE_SAMPLE_COUNT:
            quiet = times_s > 2 * times_s[-1] / 3
        energy[trace] = power[trace] - np.median(power[trace, quiet])
    order = np.argsort(
        [receiver.x_m for receiver in known_acquisition(stream.acquisition).receivers]
    )
    along = median_filter(energy[order], size=(neighbour_count, 1), mode="nearest")
    energy[order] = along
    return energy
