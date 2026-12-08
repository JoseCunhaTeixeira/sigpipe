"""A line's work: a profile run through a LineProcessing into a run's folder, and what is made of
it.

- processing.py: LineProcessing, a line's mode, windows, each record's steps and each window's;
  sigpipe's presets (preset); the rules it must meet on a profile (check_line); each record's own
  steps (record_pipeline).
- runner.py: run_line, each record processed once then each window, in worker processes
  (preprocess_records, process_windows).
- manifest.py: what a run records, run.json (RunManifest, RecordOutcome, WindowOutcome,
  InputFile, RunError), and a window's petrophysical inversion (PetroOutcome).
- folder.py: a run's folder, the names of its files and folders.
- measuring.py: each unit measured as it is made; a run's units measured again (measure_run).
- caching.py: the windows' units kept, to be taken again (Cache).
- stopping.py: work stopped on request, a unit's files staged, then committed or undone.
- scheduling.py: work in parts on a pool's workers (Scheduler).
- products.py: the line's products saved again by whoever changes what they are made of.
- petro.py: a line's petrophysical inversion, window by window.
"""
