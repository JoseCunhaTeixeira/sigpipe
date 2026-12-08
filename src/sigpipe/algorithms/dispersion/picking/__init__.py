"""Picking: the curves picked on images, on one or along a whole line at once. A family of one
method is a file, one of several a folder of a file each: each function is imported from its
file.

- box.py: curves picked within bounds (frequencies, velocities, wavelengths, a band
  around a modeled curve), a box; call pick_box.
- lasso.py: a curve picked inside a lasso drawn on the image; call pick_lasso.
- line.py: a whole line's modes at once: each window's ridges (segments_of), labelled together
  along the line (label_line), each label's points (mode_points) and curves (mode_curves).
- peaks.py: what the pickers share: a column's peaks and their refinement, a lasso's cells and
  the curve kept inside it, picks cleaned and smoothed, a curve made of picks, resampled over
  wavelength.
- tracking/: the automatic picker, the ridge tracker, by stage.
"""
