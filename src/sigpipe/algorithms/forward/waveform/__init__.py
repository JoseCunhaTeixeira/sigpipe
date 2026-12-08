"""A ground's records, shot gathers and passive records, by method, and what a line adds to them.

- modal/: the modal model, fast: the surface waves summed mode by mode, the body waves and the
  air wave at their arrival times; its shots and passive records.
- fullwave/: the full wave field, from a full-wave modeler's runs (SPECFEM2D's spectral elements
  today); its shots.
- noises.py: the noise and the bad traces a line's records get: white or band-limited noise at a
  signal-to-noise ratio (add_white_noise), bursts (add_bursts), dead, clipped, reversed and
  ringing traces (dead, clipped, reversed_polarity, ringing), and a record's level the noise is
  relative to (signal_level).
"""
