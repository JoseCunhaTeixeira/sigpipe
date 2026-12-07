"""Each trace's spectrum whitened, a file per method.

- onebit.py: each bin to its phase; call whiten_onebit.
- onebit_apodized.py: each bin to its phase within a band, its edges tapered; call
  whiten_onebit_apodized.
- savgol.py: each bin over its Savitzky-Golay smoothed magnitude; call whiten_savgol.
- stft_onebit.py: each short-time frame's bins to their phases; call whiten_stft_onebit.
- stft_savgol.py: each short-time frame's bins over their smoothed magnitudes; call
  whiten_stft_savgol."""
