"""The modal model: a ground's records, its surface waves summed mode by mode.

- shots.py: a shot gather and its truth (modal_shot); a wavelet's band checked (check_band), the
  body waves' arrival times (body_arrivals), a record's velocity or acceleration (derivative) and
  its surface waves' level (surface_level).
- passive.py: a passive record, of a noise field (passive_record) or of a passing vehicle
  (vehicle_record).
- modes.py: the modes' waves the shots and the passive records sum: their wavenumbers under one
  constant Q (wavenumbers, at shifted_frequencies), Green's function (green) and fades
  (mode_weights), and the velocities they travel at (attenuated_velocities,
  attenuated_phase_velocities).
- paths.py: the Rayleigh modes' curves of a ground's columns (phase_velocities,
  group_velocities, on GRID), cached (cache_info, cache_clear), and their slowness along a line's
  paths (slowness_along and group_slowness_along, each a SlownessAlong; path_slowness)."""
