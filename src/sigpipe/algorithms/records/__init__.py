"""Records: what is done to them, and what is read off them.

- processing/: what is done to a line's records before imaging them, a file per method.
- spectra.py: each trace's amplitude spectrum at its receiver along the line; call
  stream_spectra (trace_spectra, an array's); the band records share (common_band).
- arrivals.py: each trace's arrival, its envelope's maximum within a time window; call
  pick_arrivals.
"""
