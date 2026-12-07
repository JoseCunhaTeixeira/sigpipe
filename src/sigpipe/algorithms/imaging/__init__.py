"""Imaging: a line's records as images. A family of one method is a file, one of several a folder
of a file each: each function is imported from its file.

- beamforming.py: the cross-correlation beam over a grid of points (needs torch,
  `sigpipe[beamforming]`); call beamform_cross.
- ftan.py: a group velocity image a trace, by frequency-time analysis; call dispersion_ftan.
- phase_shift.py: a window's phase velocity image, by the phase shift (Park et al., 1998); call
  dispersion_phase_shift.
- stacking/: dispersion images stacked into one, by method."""
