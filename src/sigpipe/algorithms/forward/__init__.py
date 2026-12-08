"""The forward models: what a ground gives, by kind. A file per method: each function is imported
from its file.

- dispersion.py: a column's (VelocityModel's) surface waves: its modes' velocities
  (mode_velocities), as curves (dispersion, mode_curve), and each mode's eigenfunctions,
  ellipticities and sensitivity kernels.
- families.py: grounds drawn at random for synthetic lines: a layered ground of a family
  (Family, draw_ground), a smooth variation along a line (draw_variation) and a line's ground
  along it, unchanged, varying, with a fault or a channel, under a water table or dry
  (draw_line_ground).
- rock_physics.py: a soil column's (PetroModel's) rock physics (rock_physics, from van_genuchten,
  hill_average, effective_fluid, hertz_mindlin and biot_gassmann), its elastic column (elastic_column)
  and its fundamental mode as Silex trains on it (soil_dispersion).
- waveform/: a ground's records, by method."""
