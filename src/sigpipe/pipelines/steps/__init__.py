"""The steps, a module per kind of algorithm, each step a function's settings and its name the
function's in CamelCase.

- processing.py: a record's streams processed (sigpipe.algorithms.processing).
- imaging.py: streams imaged, images stacked (sigpipe.algorithms.imaging).
- picking.py: curves picked on images, arrivals on streams (sigpipe.algorithms.picking).
- forward.py: a soil column's elastic one, a column's curve (sigpipe.algorithms.forward).
- inversion.py: curves inverted (sigpipe.algorithms.inversion).
- modeling.py: a line's records modelled, modal or full-wave (sigpipe.algorithms.forward.waveform).
- noises.py: what a line adds to its records (sigpipe.algorithms.processing.noises).
- seeds.py: the random draws of a line's parts, a stream each.
- files.py: Save, each object written as its file; Plot, its figure.
"""
