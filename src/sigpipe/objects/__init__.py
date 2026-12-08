"""sigpipe's objects: the data, an object per concept, by domain, each saving and loading itself.

- model.py: Model, the one base of the objects, and Array, the field type of numpy arrays; an
  object's file, its own.
- explaining.py: validation errors rewritten for whoever wrote the values.
- coordinate.py: a point (Coordinate).
- acquisition/: where the data were recorded: acquisitions, a line's profile, its windows.
- records/: seismic records: a stream and its arrivals, its spectra, a window's selection.
- dispersion/: dispersion images and curves, a mode's eigenfunctions, the curves along a line,
  the pickers' settings.
- beams/: a beam.
- grounds/: elastic and soil columns, a soil column's rock physics, a ground along a line, a
  line's sections.
- forward/: what the generators of records are given and give back; a source's wavelet.
- inversion/: a seismic inversion's prior, sampling, result and chains; a Silex model's card.
- measures/: a unit's report, and the limits its measures are judged against.
"""
