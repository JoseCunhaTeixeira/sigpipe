"""sigpipe's algorithms: an object made of others, by domain (in import order: an algorithm
imports those of its own domain or above it), then by what is computed, a file per method (a
folder for a method of several files). Each function is imported from its file.

- acquisition/: a line's windows, built along it.
- records/: what is done to records (processing), their spectra and arrivals.
- dispersion/: records imaged, images stacked, curves picked, what an acquisition resolves, the
  curves along a line.
- beams/: records beamformed.
- grounds/: a soil column's rock physics, a line's models as sections.
- forward/: grounds drawn at random, and what a ground gives: its dispersion and its records.
- inversion/: grounds from data, forward's mirror.
- measures/: each unit's measures, judged against its limits (sigpipe.objects.measures.limits)
  and gathered in its report (sigpipe.objects.measures.report).
"""
