"""The forward models: what a ground gives, by kind. A file per method: each function is imported
from its file.

- dispersion.py: a column's (VelocityModel's) surface waves: its modes' velocities
  (mode_velocities), as curves (dispersion, mode_curve), and each mode's eigenfunctions,
  ellipticities and sensitivity kernels.
- rock_physics.py: a soil column's (PetroModel's) rock physics (rock_physics, from van_genuchten,
  hill_average, effective_fluid, hertz_mindlin and biot_gassmann), its elastic column (elastic)
  and its fundamental mode as Silex trains on it (soil_dispersion).
- waveform/: a ground's records, by method."""
