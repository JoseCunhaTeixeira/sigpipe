"""Dispersion: records imaged, images stacked and curves picked on them.

- imaging/: a window's records as a dispersion image, by method.
- stacking/: dispersion images stacked into one, by method.
- picking/: curves picked on an image, or along a whole line at once.
- resolution.py: what an acquisition resolves: the wavelengths, its phase-shift images' noise
  floor, a perfect plane wave's columns.
- sections.py: the curves along a line as a pseudo-section (pseudo_section), and the picked
  curves against those a model gives back on grids (grids_of).
"""
