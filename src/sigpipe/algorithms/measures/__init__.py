"""Measures: what a line's units are worth at each stage, each measure saying what it describes
and what it covers, judged against its limit (sigpipe.objects.measures.limits) and gathered in the unit's
report (sigpipe.objects.measures.report). A file per unit measured: each function is imported from its
file.

- signal.py: a record's signal, or a window's stacked correlations', against its limits
  (measure_signal); a window's fk selection (selection_measures); the reach of a line's records
  (line_reach).
- traces.py: what the signal's measures are made of, trace by trace: dead, clipped and NaN
  traces, amplitudes off the decay with offset, SNRs and the usable band, the reach, lateral
  coherence, first breaks, the trigger and the pulse, the spectra.
- image.py: a dispersion image before picking (measure_image).
- pick.py: mode 0's curve on its image (measure_pick).
- curve.py: a picked curve (measure_curve).
- model.py: what an inversion says about its models (measure_inversion), and those measures
  against their limits (measure_model).
- soil.py: what a petrophysical inversion gives (measure_petro), and those measures against
  their limits (measure_soil)."""
