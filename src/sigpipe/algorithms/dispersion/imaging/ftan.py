"""A group velocity image a trace, by frequency-time analysis; call dispersion_ftan."""

import numpy as np
from scipy.fft import fft, fftfreq, ifft
from scipy.signal import hilbert

from sigpipe.objects.acquisition.acquisition import known_acquisition
from sigpipe.objects.dispersion.dispersion import DispersionImage, WaveType
from sigpipe.objects.records.stream import Stream


def dispersion_ftan(
    stream: Stream,
    *,
    wave_type: WaveType,
    min_frequency_hz: float,
    max_frequency_hz: float,
    min_velocity_m_per_s: float,
    max_velocity_m_per_s: float,
    frequency_count: int = 1_000,
    velocity_count: int = 1_000,
    filter_sharpness: float = 10.0,
    normalize: bool = False,
) -> list[DispersionImage]:
    """Frequency-Time Analysis (FTAN) for dispersion imaging: a group velocity image of the
    `wave_type` waves `stream`'s records hold, a trace each (ftan) at its offset, under the
    trace's own source and receiver, at their acquisition's middle. ValueError where its
    receivers are not known."""
    acquisition = known_acquisition(stream.acquisition)
    images = []
    for trace, offset_m, receiver in zip(
        stream.amplitudes, acquisition.offsets_m, acquisition.receivers, strict=True
    ):
        frequencies_hz, velocities_m_per_s, energies = ftan(
            trace=trace,
            offset_m=offset_m,
            sampling_frequency_hz=stream.sampling_frequency_hz,
            min_frequency_hz=min_frequency_hz,
            max_frequency_hz=max_frequency_hz,
            min_velocity_m_per_s=min_velocity_m_per_s,
            max_velocity_m_per_s=max_velocity_m_per_s,
            frequency_count=frequency_count,
            velocity_count=velocity_count,
            filter_sharpness=filter_sharpness,
            normalize=normalize,
        )
        traced = acquisition.replace(receivers=(receiver,))
        images.append(
            DispersionImage(
                energies=energies,
                frequencies_hz=frequencies_hz,
                velocities_m_per_s=velocities_m_per_s,
                wave_type=wave_type,
                velocity_type="group",
                acquisition=traced,
                position=traced.mid_position_m,
            )
        )
    return images


def ftan(
    trace: np.ndarray,
    offset_m: float,
    sampling_frequency_hz: float,
    *,
    min_frequency_hz: float,
    max_frequency_hz: float,
    min_velocity_m_per_s: float,
    max_velocity_m_per_s: float,
    frequency_count: int = 1_000,
    velocity_count: int = 1_000,
    filter_sharpness: float = 10.0,
    normalize: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frequency-Time Analysis (FTAN) for dispersion imaging: the group velocity by frequency
    energies of a single trace, by narrow-band Gaussian filters (the larger `filter_sharpness`,
    the narrower) and their envelopes, according to Dziewonski et al. (1969), Levshin et al.
    (1972), and Bensen et al. (2007); its frequencies (`frequency_count`, log-spaced), velocities
    (`velocity_count`) and energies.
    """
    if not isinstance(trace, np.ndarray) or trace.ndim != 1:
        raise TypeError("trace must be a 1D numpy array [sample]")
    if sampling_frequency_hz <= 0:
        raise ValueError(f"requires sampling_frequency_hz > 0 Hz, got {sampling_frequency_hz} Hz")
    if offset_m < 0:
        raise ValueError(f"requires offset >= 0 m, got {offset_m} m")
    if not (0 < min_frequency_hz < max_frequency_hz):
        raise ValueError(
            "requires 0 Hz < min_frequency_hz < max_frequency_hz, "
            f"got {min_frequency_hz} Hz and {max_frequency_hz} Hz"
        )
    if not (0 < min_velocity_m_per_s < max_velocity_m_per_s):
        raise ValueError(
            "requires 0 m/s < min_velocity_m_per_s < max_velocity_m_per_s, "
            f"got {min_velocity_m_per_s} m/s and {max_velocity_m_per_s} m/s"
        )
    if frequency_count <= 0 or velocity_count <= 0:
        raise ValueError(
            "requires frequency_count > 0 and velocity_count > 0, "
            f"got {frequency_count} and {velocity_count}"
        )
    if filter_sharpness <= 0:
        raise ValueError(f"requires filter_sharpness > 0, got {filter_sharpness}")
    sample_period_s = 1 / sampling_frequency_hz
    times_s = np.arange(len(trace)) * sample_period_s
    spectrum = fft(trace)
    spectrum_frequencies_hz = fftfreq(len(trace), sample_period_s)
    frequencies_hz = np.logspace(
        np.log10(min_frequency_hz), np.log10(max_frequency_hz), frequency_count
    )
    velocities_m_per_s = np.linspace(min_velocity_m_per_s, max_velocity_m_per_s, velocity_count)
    # Each velocity's arrival at the trace's offset: where each frequency's envelope is read.
    arrivals_s = offset_m / velocities_m_per_s
    energies = np.zeros((frequency_count, velocity_count))
    for row, frequency_hz in enumerate(frequencies_hz):
        gaussian = np.exp(
            -filter_sharpness
            * ((np.abs(spectrum_frequencies_hz) - frequency_hz) / frequency_hz) ** 2
        )
        filtered = np.array(ifft(spectrum * gaussian), dtype=np.complex64).real
        envelope = np.abs(np.array(hilbert(filtered), dtype=np.complex64))
        energies[row] = np.interp(arrivals_s, times_s, envelope, left=0, right=0)
    if normalize:
        peaks = np.max(energies, axis=1, keepdims=True)
        energies = np.divide(energies, peaks, out=np.zeros_like(energies), where=peaks > 0)
    return frequencies_hz, velocities_m_per_s, energies
