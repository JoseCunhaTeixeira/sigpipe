"""Imaging: a line's records as images. A family of one method is a file, one of several a folder
of a file each: each function is imported from its file.

- beamforming.py: the cross-correlation beam over a grid of points (needs torch,
  `sigpipe[beamforming]`); call beamform_cross.
- ftan.py: a group velocity image a trace, by frequency-time analysis; call dispersion_ftan.
- phase_shift.py: a window's phase velocity image, by the phase shift (Park et al., 1998); call
  dispersion_phase_shift.
- spectra.py: each trace's amplitude spectrum at its receiver along the line; call stream_spectra
  (trace_spectra, an array's).
- stacking/: dispersion images stacked into one, by method."""
