"""The steps, a module per domain, each step a function's settings and its name the function's in
CamelCase.

- records.py: a record's streams processed, arrivals picked on them (sigpipe.algorithms.records).
- dispersion.py: streams imaged, images stacked, curves picked on them
  (sigpipe.algorithms.dispersion).
- beams.py: streams beamformed (sigpipe.algorithms.beams).
- grounds.py: a soil column's elastic one (sigpipe.algorithms.grounds).
- forward.py: a column's curve, a line's records modelled, modal or full-wave, and what a line
  adds to them (sigpipe.algorithms.forward).
- inversion.py: curves inverted (sigpipe.algorithms.inversion).
- files.py: Save, each object written as its file; Plot, its figure (`figure`, by its kind).
"""
