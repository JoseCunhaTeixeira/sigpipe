"""sigpipe's algorithms, by what they compute, then by method: a family of one method is a file,
one of several a folder of a file each. Each function is imported from its file.

- forward/: what a ground gives: its surface waves and its records, by method.
- imaging/: a line's records as images: dispersion images by phase shift or FTAN, a beam, and
  the images' stacks.
- inversion/: grounds from curves: the seismic inversions (shear velocities) and the petro ones
  (soils).
- measures/: the measures of a line's products at each stage, each judged against its limits
  (sigpipe.objects.limits) and gathered in the unit's report (sigpipe.objects.report).
- picking/: what is picked on images and records: curves and arrivals.
- presets/: the processing presets: their stages, made by name and fitted to a profile.
- processing/: what is done to a line's records, before imaging them.
- registries.py: the methods of each kind of computation, by the name a stage gives them.
- resolution.py: what an acquisition resolves: the wavelengths, its phase-shift images' noise
  floor, a perfect plane wave's columns.
- tasks.py: how an algorithm runs its tasks: a stop requested between them (Stopped, check),
  a few at once in threads (threaded).
- windowing/: a line's windows: sliding sub-arrays of receivers and the records that illuminate
  each."""
