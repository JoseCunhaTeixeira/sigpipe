"""A group velocity image a trace, by frequency-time analysis; call dispersion_ftan."""

import numpy as np
from scipy.fft import fft, fftfreq, ifft
from scipy.signal import hilbert

from sigpipe.objects.dispersion.dispersion import DispersionImage, WaveType
from sigpipe.objects.records.stream import Stream


def dispersion_ftan(
    stream: Stream,
    *,
    wave_type: WaveType,
    min_frequency: float,
    max_frequency: float,
    min_velocity: float,
    max_velocity: float,
    frequency_count: int = 1_000,
    velocity_count: int = 1_000,
    filter_sharpness: float = 10.0,
    normalize: bool = False,
) -> list[DispersionImage]:
    """Frequency-Time Analysis (FTAN) for dispersion imaging: a group velocity image of the
    `wave_type` waves `stream`'s records hold, a trace each (ftan)."""
    if stream.acquisition.is_unknown:
        raise ValueError("dispersion has unknown acquisition")
    images = []
    for trace, offset in zip(stream.amplitudes, stream.acquisition.offsets, strict=False):
        frequencies, velocities, energies = ftan(
            trace=trace,
            offset=offset,
            sampling_frequency=stream.sampling_frequency,
            min_frequency=min_frequency,
            max_frequency=max_frequency,
            min_velocity=min_velocity,
            max_velocity=max_velocity,
            frequency_count=frequency_count,
            velocity_count=velocity_count,
            filter_sharpness=filter_sharpness,
            normalize=normalize,
        )
        images.append(
            DispersionImage(
                energies=energies,
                frequencies=frequencies,
                velocities=velocities,
                wave_type=wave_type,
                velocity_type="group",
                acquisition=stream.acquisition,
            )
        )
    return images


def ftan(
    trace: np.ndarray,
    offset: float,
    sampling_frequency: float,
    *,
    min_frequency: float,
    max_frequency: float,
    min_velocity: float,
    max_velocity: float,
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
    if sampling_frequency <= 0:
        raise ValueError(f"requires sampling_frequency > 0 Hz, got {sampling_frequency} Hz")
    if offset < 0:
        raise ValueError(f"requires offset >= 0 m, got {offset} m")
    if not (0 < min_frequency < max_frequency):
        raise ValueError(
            "requires 0 Hz < min_frequency < max_frequency, "
            f"got {min_frequency} Hz and {max_frequency} Hz"
        )
    if not (0 < min_velocity < max_velocity):
        raise ValueError(
            "requires 0 m/s < min_velocity < max_velocity, "
            f"got {min_velocity} m/s and {max_velocity} m/s"
        )
    if frequency_count <= 0 or velocity_count <= 0:
        raise ValueError(
            "requires frequency_count > 0 and velocity_count > 0, "
            f"got {frequency_count} and {velocity_count}"
        )
    if filter_sharpness <= 0:
        raise ValueError(f"requires filter_sharpness > 0, got {filter_sharpness}")
    sample_period = 1 / sampling_frequency
    times = np.arange(len(trace)) * sample_period
    spectrum = fft(trace)
    spectrum_frequencies = fftfreq(len(trace), sample_period)
    frequencies = np.logspace(np.log10(min_frequency), np.log10(max_frequency), frequency_count)
    velocities = np.linspace(min_velocity, max_velocity, velocity_count)
    energies = np.zeros((frequency_count, velocity_count))
    for row, frequency in enumerate(frequencies):
        gaussian = np.exp(
            -filter_sharpness * ((np.abs(spectrum_frequencies) - frequency) / frequency) ** 2
        )
        filtered = np.array(ifft(spectrum * gaussian), dtype=np.complex64).real
        envelope = np.abs(np.array(hilbert(filtered), dtype=np.complex64))
        for column, velocity in enumerate(velocities):
            energies[row, column] = np.interp(offset / velocity, times, envelope, left=0, right=0)
    if normalize:
        peaks = np.max(energies, axis=1, keepdims=True)
        energies = np.divide(energies, peaks, out=np.zeros_like(energies), where=peaks > 0)
    return frequencies, velocities, energies
