"""Processing: what is done to a line's records, before imaging them. A family of one method is a
file, one of several a folder of a file each: each function is imported from its file.

- apodization.py: each trace's edges tapered by a Hanning window; call apodize_hanning.
- correlation.py: every trace cross-correlated with a virtual source's; call correlate_cross,
  or correlate_active_shot for a shot off the line's end, seen from its first receiver.
- detrending/: each trace's trend removed, by method.
- filtering.py: a zero-phase Butterworth low- or band-pass; call filter_iir.
- flipping.py: records flipped in space or time; call flip.
- muting.py: what lies outside a time window or between two velocities muted, tapered; call
  mute.
- noises.py: the noise and the bad traces a line's records get: white or band-limited noise at a
  signal-to-noise ratio (add_white_noise), bursts (add_bursts), dead, clipped, reversed and
  ringing traces (dead, clipped, reversed_polarity, ringing), and a record's level the noise is
  relative to (signal_level).
- normalization.py: each sample to its sign; call normalize_onebit.
- padding.py: zeros after each trace, its end tapered to them; call pad.
- residual_phase.py: each arrival's residual phase at a frequency; call arrival_residual_phase.
- segmentation.py: a record cut into segments of one length; call slice_segments.
- selection.py: segments kept by their f-k energy running one way (selection_fk, fk_ratio), the
  selection as kept (selection_scores).
- shifting.py: the time origin moved to the trigger; call shift.
- stacking/: records stacked into one, by method.
- whitening/: each trace's spectrum whitened, by method."""
