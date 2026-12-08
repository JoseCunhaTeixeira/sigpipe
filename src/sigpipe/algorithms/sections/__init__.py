"""Sections: the models of a line's windows as a section and its grid, a file by what it builds.
Each function is imported from its file.

- smoothing.py: a section smoothed along the line, its values and its categories, and a figure's
  name once smoothed; call smoothed, smoothed_categories, smoothed_name.
- velocity.py: the inversions' models along the line on a grid, with the depth the data inform,
  the interfaces and the uncertainty on it; call line_section (velocity_grid, models alone).
- petro.py: the soil columns along the line on a grid, and each rock-physics quantity; call
  petro_grid, rock_physics_grid.
- comparison.py: the picked curves against those a model gives back, on grids by frequency and
  by wavelength; call grids_of."""
