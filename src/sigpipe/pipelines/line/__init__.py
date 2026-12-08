"""A line's work: a profile run through a LineProcessing into a run's folder, and what is made of
it.

- processing.py: LineProcessing, a line's mode, windows, each record's steps and each window's;
  the rules it must meet on a profile (check_line); each record's own steps (record_pipeline).
- runner.py: run_line, each record processed once then each window, in worker processes
  (preprocess_records, process_windows).
- manifest.py: what a run records, run.json (RunManifest, RecordOutcome, WindowOutcome,
  InputFile), what a window's seismic and petrophysical inversions gave (InversionOutcome,
  PetroOutcome), and the manifest read (load_manifest, window_length).
- folder.py: a run's folder, the names of its files and folders; a run found by its ID (find_run,
  list_runs, RunError); the files its windows hold, by the stage that wrote them (STAGE_FILES).
- measuring.py: each unit measured as it is made; a run's units measured again (measure_run).
- caching.py: the windows' units kept, to be taken again (Cache).
- stopping.py: work stopped on request, a unit's files staged, then committed or undone; what a
  commit replaces set aside (set_aside).
- scheduling.py: work in parts on a pool's workers (Scheduler); a worker's start (start_worker).
- picking.py: a window's picked curves, and the line's modes picked together (label_run).
- picking_products.py: the picked curves along the line, each mode's pseudo-section.
- inversion.py: a window's seismic inversion (invert_window), then a line's (invert_line).
- inversion_products.py: the line's velocity section and its picked curves against those modelled,
  from its windows' inversions; the line's inversions at a glance.
- petro.py: a window's petrophysical inversion (invert_window_petro), then a line's
  (invert_line_petro).
- petro_products.py: the line's soil sections, rock physics and Silex model's comparison, from its
  windows' soil columns.
- products.py: the line's products saved again by whoever changes what they are made of.
"""
