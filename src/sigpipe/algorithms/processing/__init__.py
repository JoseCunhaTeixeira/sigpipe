"""Processing: what is done to a line's records. A file per family: each function is imported
from its file.

- noises.py: the noise and the bad traces a line's records get: white or band-limited noise at a
  signal-to-noise ratio (add_white_noise), bursts (add_bursts), dead, clipped, reversed and
  ringing traces (dead, clipped, reversed_polarity, ringing), and a record's level the noise is
  relative to (signal_level)."""
