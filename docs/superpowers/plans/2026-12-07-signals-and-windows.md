# Plan 1c: signals and windows, their objects and their files

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans (the user's standing choice: inline, no subagents). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The signals' and windows' objects become sigpipe's objects in `sigpipe.objects`, named in full, each with one way to save and load it; every repo uses them, and the runs' files are converted by the script for people.

**Architecture:**
- Four modules of `sigpipe.objects` replace five of `base`'s:
  - `stream.py`: `Arrival`, `Stream`;
  - `beam.py`: `Beam`;
  - `profile.py`: `ProfileKind`, `ProcessingMode`, `MODES`, `Record`, `Profile`;
  - `window.py`: `Windowing`, `Exclusions`, `Window`.
- Files: a stream and a beam are written as HDF5 by `Model`, a window as its JSON. A run's `run.json` holds its profile itself; the summary goes.
- No saved object holds a file path:
  - a record is named, a window names its records, and a profile holds no folder;
  - whoever reads a record's file joins the input folder, the profile's name and the record's.
- The script for people (`code/upgrade-runs/`) converts a run's streams, windows and `run.json`. The last is read again from the run's profile folder.

**Tech Stack:** Python 3.14, pydantic 2, numpy, h5py, obspy, pytest; PAC's frontend in React and TypeScript.

**Spec:** `sigpipe/docs/superpowers/specs/2026-12-05-sigpipe-sdk-design.md`. This plan covers its Order item 1, third domain ("Objects and files, by domain: grounds; dispersion; signals and windows; …"): the objects table's signals and windows rows, the Names table's rows for signals, and Files.

## Global Constraints

- From the spec:
  - "Each object is clear: plainly named fields in SI units (s, Hz, m, m/s, kg/m³, Pa), numbers in read-only numpy arrays, and one way to save and load it."
  - "Objects of large arrays (`Stream`, `DispersionImage`, grids, `InversionResult`) are written as HDF5: the arrays as datasets, the rest as the object's JSON." "Raw seismic files (SEG-2, SEG-Y, MiniSEED…) are read into `Stream`s." "No CSV, GPDC or other text form of an object."
  - The objects table:
    - `Stream`: "traces (receiver × time), time, sampling rate, acquisition, each trace's arrivals", replacing "`xt`, `ts`, `sampling_freq`, `TraceArrivals`".
    - `Arrival`: "label, time, amplitude, residual phase".
    - `Record`, `Profile`: "a line's records (name, source, trigger, duration, rate) and receivers", replacing "`ProfileSummary` (its numbers become the profile's properties)".
    - `Beam`: "a beamforming map".
    - `Windowing`: "length, step, offset range", replacing `MASWParameters`.
    - `Window`: "its middle, its receivers, the records it uses and the receivers each gives", replacing "`MASWWindow` (no file paths)".
    - `Exclusions`: "records and traces left out".
  - Names:
    - "`xt`, `ts`, `t`, `sampling_freq`, `dt`" become "`amplitudes`, `times`, `time`, `sampling_frequency`, `time_step`".
    - "`nt`, `nx`" become "`sample_count`, `trace_count`".
    - "`xs`, `ys`" become "`positions` (`x_positions`, `y_positions` on a plane)".
    - "a beam's `xy_map`" becomes "`powers`".
    - "`distance_min`…" becomes "`min_distance`…".
    - "`dx`" becomes "`receiver_spacing`".
    - "Each plan names its domain in full as it moves it: the fields of its objects, the parameters of its functions and the variables in them; their files and the user's runs converted by the script for people."
  - Floats: "float32 for the values sampled in time or on a grid …: a record's amplitudes (and its envelope, phase and spectra), … a beam's powers …; float64 for everything else, their axes included".
  - Defaults: "no default says what the data or the ground are …: … a record's shot time, … whoever makes the object or calls the function says it".
  - Anti-goals: "Any copy of a sigpipe object in a repo, any conversion between a repo's object and sigpipe's, any second form of an object"; "An adapter that keeps an old file form loading."
  - Checks:
    - the P2 baseline made again, "equal by value";
    - "PAC's old P2 runs converted once and loading";
    - every repo's suite green, pyright 0 and ruff clean;
    - "Inversions, sections and lines within 5 % of their time today."
- Code conventions:
  - sigpipe imports no other repo and names no workflow.
  - `Model` is the one kind of data class; nothing invented on top of pydantic.
  - Digits are grouped by thousands (`1_000`).
  - `# pyright: ignore[rule]` where pyright misreads, never worse code.
- Commands:
  - `UV_NO_SYNC=1 uv run --no-sync`; pytest's `--basetemp` under `~/tmp`, cleaned after.
  - Each task ends with `task-done` and the gate, `bash $J/suites-gate.sh sigpipe PAC PACo synthlines silex upgrade-runs` (`$J`: the job's scratch folder).
  - Where a task changes PAC's frontend: `npm run lint` and `npm run build` in `PAC/frontend`.
  - Commits are local, without a Co-Authored-By line.
- The user's runs:
  - `PAC/data/output` is written by Task 5's conversion alone, after its copy (`PAC/data/output-before-plan1c`).
  - No `measure_run` on them: Measure is the user's decision.

## Decisions (mine, within the spec; each a ruling in the ledger when taken)

1. **Names in full.**
   - `Stream(amplitudes, times, sampling_frequency, acquisition, arrivals)`:
     - its `acquisition` an `AnyAcquisition`, read back of its kind;
     - its `arrivals` a tuple of `Arrival`s a trace (`TraceArrivals` goes: nothing uses its lookup by label);
     - its properties `sample_count`, `trace_count`, `analytic_signals`, `envelopes`, `instantaneous_phases`.
   - `Arrival(label, time, amplitude, residual_phase)`.
   - `Beam(powers, x_positions, y_positions, acquisition)`.
   - `Record(name, trace_count, sampling_frequency, duration, source, trigger_time)`: `source` and `trigger_time` required, None said where a record has no shot or its file no trigger (the spec's "a record's shot time").
   - `Profile(name, kind, records, receivers)`. The summary's numbers that someone reads become its properties: `sampling_frequency`, `nyquist_frequency`, `receiver_spacing` (the median spacing along x), `modes`. Its ranges, which nobody reads, go.
   - `Windowing(length, step, min_distance, max_distance)`.
   - `Window(xmid, records, receiver_indices, acquisitions, receiver_indices_by_record, min_distance, max_distance)`: `records` by name, as `Exclusions.records`; an acquisition a record; its `nearest_offset` a property.
   - `Exclusions(records, traces)` as it is.
   - Also named in full, parameters and variables:
     - the readers of records into streams (`dataio/stream/loading.py`): `SeismicHeader(trace_count, sampling_frequency, sample_count, trigger_time)`, `sample_times` (was `compute_time_vector`), the gero readers' `sampling_frequency`;
     - the profile's reader (`dataio/profile/`);
     - the windows' building (`algorithms/windowing/`).
   - The algorithms that take a stream (processing, imaging, picking, the measures) follow the fields' names. Plan 3 names their own parameters and variables as it moves each into its folder. PAC's, PACo's and synthlines' own names wait for plan 5, synthlines' forward models for 2b.
2. **No file path in an object.**
   - A record is its file's name in the profile's folder; a window names its records; a profile holds no folder. `load_profile(name, workspace)` stays as it is (the workspace is plan 4's).
   - Whoever reads a record's file joins the workspace's input folder, the profile's name and the record's: `input_files(profile, folder)`, `load_record(record, profile, folder)`, and the `folder` of `RecordPreprocessing` and `unmuted_record`.
   - A run's measures take its profile from its run.json, as the run read it, and its records' files from `workspace.input_dir / profile.name`.
3. **Files.**
   - `Stream.HDF5` and `Beam.HDF5`: `Model.save` and `Model.load`. `save_stream`, `save_beam`, `load_beam(s)` and the profile's summary (`summarize`, `inspect_profile`) go.
   - `load_stream(file_paths, sort, acquisitions, receivers_to_load)`, the `Load` step's reader of saved streams, reads each file by `Stream.load`, then cuts and orders as before. Plan 4 replaces the step.
   - A window's file (`window.json`): `Window.save` and `Window.load`.
   - `run.json`: `RunManifest.profile` is a `Profile`; its windows' shot ranges (`WindowOutcome`) are `min_distance`, `max_distance`.
   - `base/_repr.py` goes: `Stream` and `Beam` drop their reprs, as plan 1b's objects have none, and nothing else reads it.
4. **The preset's `masw` is `windowing`** (`Preset.windowing: Windowing`), named for what it holds:
   - the messages say `windowing.length`;
   - PACo's choices name `windowing.min_distance`;
   - PAC's forms' stage is `windowing`, its stored values under a new key `${kept}.windowing`. The old key's values are left unread: the forms start once from the preset's defaults.
5. **The wavelets move with plan 2b.** synthlines' `algorithms/wavelets.py` checks a band against the modal generator's frequency grid, so the wavelets go with the forward models that use them (sigpipe imports no synthlines).
6. **PAC's own answers keep their form.** The acquisition page's `Acquisition` and the windows' preview `WindowSummary` are built from the objects' new fields. PAC moves onto sigpipe's objects in plan 5.
7. **The script for people converts:**
   - every `Stream_*.hdf5` of a run in the form before (a dataset `xt`): read into a `Stream`, its values as they were, and saved over. A report current before is current after, as plan 1b's images' are.
   - every `window.json`:
     - `selected_files` becomes `records` (each path's name);
     - `record_receivers` becomes `receiver_indices_by_record`;
     - `distance_min` and `distance_max` become `min_distance` and `max_distance`.
   - `run.json`:
     - its profile is read again from the run's profile folder under `--input` (`load_profile`), when that folder holds the files the run read: its `input_files` equal the run's `inputs` (names, sizes, SHA-256). Otherwise the run is left as it was, and the script says why;
     - its preset's `masw` becomes `windowing` (`min_distance`, `max_distance`);
     - its windows' `distance_min` and `distance_max` become `min_distance` and `max_distance`.
   - `--input` is required, since a run's profile is read from it; `--no-measure` converts alone.
8. **Unknown keys.** `Window` and `Exclusions` refuse them (`Model`'s default; their `extra="ignore"` read older files). `RunManifest` keeps its policy until plan 4: an old run.json fails anyway on its summary, where a `Profile` is expected.

## Review Focus

1. A stream of unknown positions (the gero passive reader's `UNKNOWN_ACQUISITION`, NaN coordinates), saved and read back: of kind "any", every coordinate NaN. Test in Task 1.
2. A run whose profile folder changed since the run (a record added, or its bytes changed): the script leaves the run as it was and says its input changed. It never reads the profile again from files the run did not read. Test in Task 3.
3. A window file from another machine (its records' paths under another folder): converted to its records' names, whatever the folder. Test in Task 4.
4. A window whose acquisitions, or receivers by record, are not one a record: refused when made or read, naming both counts. Test in Task 4.
5. A record's file name with several dots (`shot.1.sg2`): its preprocessed folder is the name's stem (`records/shot.1`), as before. Test in Task 3.

---

### Before Task 1: the baseline

- [ ] `~/tmp/p3/code-2a`: `git archive HEAD` of sigpipe, PAC, PACo and synthlines, the code after plan 2a.
- [ ] `CODE=~/tmp/p3/code-2a ~/tmp/p3/make.sh before-1c`, detached. The baseline is the code as it is now; `after-2a` was made before 2a's last fix (`0c8fc1a`).

### Task 1: `Stream` and `Arrival`, written as HDF5

**Files:**
- Create: `sigpipe/src/sigpipe/objects/stream.py`; `sigpipe/tests/objects/test_stream.py`, from `tests/base/test_stream.py` (deleted).
- Delete: `base/stream.py`, `base/arrivals.py`, `dataio/stream/saving.py`.
- Modify:
  - sigpipe:
    - `dataio/stream/loading.py` (Decisions 1, 3);
    - `dataio/registry.py`, `dataio/__init__.py`;
    - every user of the fields: `grep -rnE "\.xt\b|\bxt=|\.ts\b|\bts=|sampling_freq|\.nt\b|\.nx\b|xt_(analytic|envelope|phase)|TraceArrivals|save_stream|validate_shot_inputs" src tests experiments`.
  - synthlines: `transformers/{modelling,perturbing}.py`, `lines.py`, `app/server.py`, `dataio/run.py`, tests.
  - PACo: the same grep.
  - PAC: `src/masw/io/quality/{records,dispersion,files}.py` (`Stream.load(path)`), tests.
  - upgrade-runs: `upgrade_runs.py`, `test_upgrade_runs.py` (a `before_1c` fixture: `~/tmp/p3/before-1c`, `UPGRADE_RUNS_BEFORE_1C`), `README.md`.

**Interfaces:** Produces, in `sigpipe.objects.stream`:
- `Arrival(label: str, time: float, amplitude: float, residual_phase: float | None = None)`;
- `Stream(amplitudes: Float32Array, times: Float64Array, sampling_frequency: float, acquisition: AnyAcquisition, arrivals: tuple[tuple[Arrival, ...], ...] | None = None)`, `HDF5 = True`. Its properties: `sample_count`, `trace_count`, `analytic_signals` (complex64), `envelopes`, `instantaneous_phases` (float32).

Also produced:
- `read_seismic_header(path) -> SeismicHeader(trace_count, sampling_frequency, sample_count, trigger_time)`;
- `sample_times(sample_count, sampling_frequency, delay=None)`;
- `load_gero_passive` and `load_gero_active` take `sampling_frequency`.

- [ ] **Step 1: Write the failing tests** (`tests/objects/test_stream.py`):
  - `test_a_stream_saved_is_read_back_as_it_was`: two traces, four samples, at 500 Hz, on a `LinearAcquisition`; the first trace with `Arrival(label="rayleigh", time=0.004, amplitude=1.5)`, the second with none. Saved to `stream.hdf5` and loaded:
    - its amplitudes float32 and equal, its times equal;
    - its acquisition a `LinearAcquisition`;
    - its arrivals as they were.
  - `test_a_streams_file_holds_its_arrays_as_datasets_and_the_rest_as_json`: h5py sees the datasets `{"amplitudes", "times"}` and the attributes `{"sampling_frequency", "acquisition", "arrivals"}`.
  - `test_a_stream_of_unknown_positions_is_read_back_as_it_was` (Review Focus 1): one trace on `UNKNOWN_ACQUISITION`, read back of kind "any", its coordinates NaN.
  - `test_a_stream_refuses_times_not_one_a_sample` and `test_a_stream_refuses_receivers_or_arrivals_not_one_a_trace`: a ValidationError naming the two counts.
  - `test_a_streams_envelopes_and_phases_are_its_analytic_signals`: a cosine trace's envelope is 1 within 1e-2 away from its ends, its phases the cosine's, both float32.
  - upgrade-runs, `test_a_run_from_before_1c_holds_its_streams_as_sigpipe_saves_them`, on the `before_1c` passive run:
    - every `Stream_*.hdf5` reads by `Stream.load` after;
    - its amplitudes, times, sampling frequency, source and receivers are the old datasets' values;
    - a report current before is current after.
- [ ] **Step 2: Run them.** `cd sigpipe && .venv/bin/python -m pytest tests/objects/test_stream.py -q`, then the upgrade test. Expected: FAIL (no `sigpipe.objects.stream`; the old files unconverted).
- [ ] **Step 3: sigpipe**: `objects/stream.py`, the readers, every user by the grep, and the registry (`Stream: save_object`). Then synthlines, PACo and PAC. Expected: the grep lists nothing but the script for people's names of the old datasets.
- [ ] **Step 4: The script for people.** `_stream_from_before(path) -> Stream` reads the six old datasets (`xt`, `ts`, `sampling_freq`, `source`, `receivers`, `acquisition_kind`; the script's `_acquisition`). A conversion's `streams` are converted in place, one at a time, as its images are. The README says so.
- [ ] **Step 5: Commit each repo, then the gate through `task-done`.** Commit message: "A stream named in full, sigpipe's object: its amplitudes, times, sampling frequency, acquisition and each trace's arrivals (Arrival), written as HDF5 by Model; save_stream and TraceArrivals gone; the readers of records named in full". Expected: every suite passed.

### Task 2: `Beam`, written as HDF5

**Files:**
- Create: `objects/beam.py`; `tests/objects/test_beam.py`.
- Delete: `base/beamforming.py`, `base/_repr.py`, `dataio/beam/{saving,loading}.py`.
- Modify:
  - `dataio/beam/plotting.py`;
  - `dataio/registry.py`: `Beam: save_object`, `"beam": objects_loader(Beam)`;
  - `dataio/__init__.py`;
  - the beamforming's code and tests: `grep -rnE "xy_map|\.xs\b|\.ys\b|\bxs=|\bys=|load_beams?|save_beam" src tests`.

**Interfaces:** Produces `Beam(powers: Float32Array, x_positions: Float64Array, y_positions: Float64Array, acquisition: PlanarAcquisition)`, `HDF5 = True`.

- [ ] **Step 1: Write the failing tests:**
  - `test_a_beam_saved_is_read_back_as_it_was` (a 3 × 2 map);
  - `test_a_beam_refuses_powers_not_one_a_position`;
  - `test_a_beam_is_over_a_plane` (a `LinearAcquisition` refused).
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: The object, its users, the registry.** `find PAC/data/output ~/tmp/p3 ~/tmp/p2check -name "Beam_*"` finds no beam in a run, so nothing to convert (a ruling if one is found).
- [ ] **Step 4: Commit, then the gate.** Commit message: "A beam named in full, sigpipe's object: its powers at x and y positions, written as HDF5 by Model".

### Task 3: `Record` and `Profile`; a run's profile in its run.json

**Files:**
- Create: `objects/profile.py`; `tests/objects/test_profile.py`.
- Delete: `base/profile.py`, `dataio/profile/summary.py`.
- Modify:
  - sigpipe:
    - `dataio/profile/{loading,__init__}.py`, `dataio/run/{models,finding}.py`, `dataio/dispersion/picks.py`;
    - `runs/{processing,measuring}.py`, `transformers/composites/preprocessing.py`;
    - `algorithms/presets/resolving.py`, `algorithms/windowing/building.py` (`record.name`);
    - tests: `tests/dataio/test_old_runs_load.py`, `tests/runs/`.
  - PAC: `src/masw/io/profiles.py` (`folder_path` from `workspace().input_dir / name`), `src/masw/io/quality/{runs,sources,records}.py`, `src/masw/api/routers/config.py`.
  - PACo:
    - `tests/test_profiles.py`: the summary's tests become the profile's properties; `test_summary_stays_short` goes with the summary the old agent read;
    - `src/paco/workflow/{run,images,windows}.py`, `src/paco/synthetic/yardstick.py`.
  - synthlines: `dataio/run.py` and its tests.
  - upgrade-runs: `upgrade_runs.py` (`--input` required; `conversion(run, input_dir)`), tests, README.

**Interfaces:** Produces, in `sigpipe.objects.profile`:
- `ProfileKind`, `ProcessingMode`, `MODES`, moved;
- `Record(name: str, trace_count: int, sampling_frequency: float, duration: float, source: Coordinate | None, trigger_time: float | None)`;
- `Profile(name: str, kind: ProfileKind, records: tuple[Record, ...], receivers: tuple[Coordinate, ...])`, with `sampling_frequency`, `nyquist_frequency`, `receiver_spacing`, `modes`.

Also produced:
- `RunManifest.profile: Profile`;
- `input_files(profile: Profile, folder: Path) -> tuple[InputFile, ...]`;
- `load_record(record, profile, folder) -> Load`;
- `RecordPreprocessing(preset, record, profile, folder, muted)` and `unmuted_record(preset, record, profile, folder)`;
- `record_folder(records_folder, record)`, on `Path(record.name).stem`.

- [ ] **Step 1: Write the failing tests:**
  - `test_a_profile_says_its_rate_nyquist_spacing_and_modes`: receivers at x 0, 1.5, 3.0 and 4.5 and two records at 500 Hz give:
    - a `receiver_spacing` of 1.5;
    - a `sampling_frequency` of 500 and a `nyquist_frequency` of 250;
    - an active profile's `modes` ("active", "passive-active").
  - `test_a_record_says_its_shot_and_its_trigger`: a `Record` without `source` or `trigger_time` is refused (a ValidationError naming it); given None, each reads back as None.
  - `test_a_runs_manifest_holds_its_profile`: a `RunManifest` with a two-record `Profile`, written and read back as it was.
  - `test_load_profile_names_each_record_by_its_file`, in `tests/dataio/test_profile_loading.py`, on the test profile: each record's `name` is its file's ("1.dat"); no path anywhere in `profile.model_dump_json()`.
  - `test_a_records_preprocessed_folder_is_its_names_stem` (Review Focus 5): `record_folder(Path("records"), record)` of "shot.1.sg2" is `records/shot.1`.
  - upgrade-runs:
    - `test_a_run_from_before_1c_holds_its_profile`: its run.json's profile equals `load_profile` on the input, and the manifest loads.
    - `test_a_run_whose_input_changed_is_left_as_it_was` (Review Focus 2): with a copy of the input holding one record more, the run is left byte for byte, and the script says its profile's files changed since the run.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: sigpipe, then PAC, PACo and synthlines.** Expected: `grep -rnE "ProfileSummary|summarize\(|inspect_profile|record\.path|\.path\.name|n_traces|sampling_rate_hz|duration_s\b|trigger_s\b|nyquist_hz|receiver_spacing_m|profile\.folder"` lists nothing but the script for people's old names and synthlines' own `Record` (its line's settings).
- [ ] **Step 4: The script for people.**
  - `--input` is required; `--no-measure` converts alone.
  - A run.json from before (its `profile` holding `n_records`) gets its profile from `load_profile(name, Folders(input_dir=input, output_dir=root))`, when its `input_files` equal the run's `inputs` (records and position files: names, sizes and SHA-256, each file hashed once a run of the script). Otherwise the run is left as it was.
  - The README says so.
- [ ] **Step 5: Commit, then the gate.** Commit message: "A profile named in full, sigpipe's object: its records (name, trace count, sampling frequency, duration, source, trigger time) and receivers, its rate, Nyquist frequency and spacing its properties; a run's run.json holds it, the summary gone; no folder in it: whoever reads a record joins the input folder".

### Task 4: `Windowing`, `Window` and `Exclusions`; a window's file without paths

**Files:**
- Create: `objects/window.py`; `tests/objects/test_window.py`.
- Delete: `base/window.py`.
- Modify:
  - sigpipe:
    - `algorithms/windowing/{building,__init__}.py`, `algorithms/presets/{models,resolving}.py`;
    - `dataio/run/{models,finding}.py`, `dataio/dispersion/picks.py` (`near_field`);
    - `runs/processing.py` (`window.save(folder / WINDOW_FILE)`), `runs/measuring.py`;
    - `transformers/composites/preprocessing.py` (`load_preprocessed`);
    - tests (`tests/algorithms/test_windows.py`, …).
  - PAC:
    - `src/masw/api/routers/{windows,run,config,quality,acquisitions,gather,petro_inversion}.py`, `src/masw/api/jobs.py`;
    - `src/masw/io/quality/{files,sources}.py` (`Window.load`);
    - the frontend: `api.ts` (`Windowing`), `builders.tsx` (`buildWindowing`), `components/computing.tsx`, `components/GeometryPlot.tsx`, the three forms' `windowing` stage.
  - PACo: `src/paco/workflow/{windows,images,picking,run}.py`, `src/paco/synthetic/yardstick.py`, tests.
  - upgrade-runs: `upgrade_runs.py`, tests, README.

**Interfaces:** Produces, in `sigpipe.objects.window`:
- `Windowing(length: int = 5, step: int = 1, min_distance: float | None = None, max_distance: float | None = None)`, with the old bounds and descriptions;
- `Exclusions(records, traces)`, moved, unknown keys refused;
- `Window(xmid: float, records: tuple[str, ...], receiver_indices: tuple[int, ...], acquisitions: tuple[LinearAcquisition, ...], receiver_indices_by_record: tuple[tuple[int, ...], ...] | None = None, min_distance: float | None = None, max_distance: float | None = None)`, with `nearest_offset -> float | None`.

Also produced:
- `build_windows(profile, windowing) -> list[Window]`;
- `window_shots(profile, receivers, xmid, min_distance, max_distance) -> tuple[list[str], list[LinearAcquisition]]`;
- `apply_exclusions(window, exclusions, geometry) -> Window | None`;
- `Preset.windowing`;
- `WindowOutcome.min_distance` and `WindowOutcome.max_distance`.

- [ ] **Step 1: Write the failing tests:**
  - `test_a_window_saved_is_read_back_as_it_was`: two records by name, their `LinearAcquisition`s and receivers by record, saved as `window.json` and loaded equal; no path in its JSON.
  - `test_a_window_refuses_acquisitions_or_receivers_not_one_a_record` (Review Focus 4).
  - `test_windowing_refuses_a_max_distance_not_past_its_min_distance`, moved from the `MASWParameters` test.
  - The `nearest_offset` tests, on the property.
  - `test_built_windows_name_their_records` (`tests/algorithms/test_windows.py`).
  - `test_a_preset_holds_its_windowing`: `make_preset("active", {"windowing": {"min_distance": 2.0}})` takes it; `{"masw": {…}}` is refused, naming `windowing`.
  - upgrade-runs:
    - `test_a_run_from_before_1c_holds_its_windows_without_paths`:
      - every window.json loads as a `Window`, its records the old paths' names, the rest as it was;
      - the run.json's preset `windowing` and its windows' `min_distance` hold their old values.
    - `test_a_window_from_another_machine_is_converted_by_name` (Review Focus 3).
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: sigpipe, then PAC, PACo and synthlines.** PAC covers its API and its frontend (`npm run lint`, `npm run build`). Expected: `grep -rnE "MASWWindow|MASWParameters|selected_files|record_receivers|distance_min|distance_max|\"masw\"|\.masw\b|nearest_offset\("` lists nothing but the script for people's old names (and PAC's package, `masw`).
- [ ] **Step 4: The script for people:** window.json, and run.json's preset and windows (Decision 7); the README.
- [ ] **Step 5: Commit, then the gate.** Commit message: "A window named in full, sigpipe's object: its records by name (no path), receivers, acquisitions and receivers by record, its shot range min_distance and max_distance; the windowing (masw before) its preset's section; Exclusions beside them".

### Task 5: The same numbers and times on P2; your runs converted

- [ ] **Step 1: Your runs, the check's old runs and its source converted.**
  - Check `df -h ~`.
  - `cp -a --reflink=always PAC/data/output PAC/data/output-before-plan1c`.
  - Run the script for people on `PAC/data/output` with `--input PAC/data/input --no-measure --no-backup`. Expected: every run converted or up to date, none left as it was.
  - The same on `~/tmp/p2check/output` and the check's source, after copies (`~/tmp/p2check/output-before-1c`, `~/tmp/p3/source-pre-1c`), as in 2a.
- [ ] **Step 2: The check:** `~/tmp/p3/make.sh after-1c`, detached. Expected: every step in its steps.txt exits 0.
- [ ] **Step 3: The comparison.**
  - Convert a reflink copy of `before-1c` with the script: `before-1c-converted`.
  - Run `~/tmp/p3/compare.sh before-1c-converted after-1c`, at `same_outputs.py`'s relative tolerance of 1e-6.
  - Expected: every part equal. Each difference beyond the tolerance is named in the ledger, with its cause.
- [ ] **Step 4: The times side by side.** Expected: inversions, sections and lines within 5 %.
- [ ] **Step 5: PAC's API on your runs.**
  - `pac.py --answer` on reflink copies of `data/output`'s two P2 runs: before (`output-before-plan1c`, answered by `code-2a`) and after.
  - Compare with `same_api.py`.
  - Expected: the same answers, but where an answer holds a field renamed by Decisions 1 or 4; each one named in the ledger.
- [ ] **Step 6: The gate through `task-done`.** No commit, unless the steps found something.

### Task 6: Records and final review

- [ ] Update the records:
  - TASKS.md's 1c line;
  - REPOS.md: `objects/` holds stream, beam, profile and window; `base/` keeps the transformers' plumbing and the workspace until plan 4;
  - PARAMETERS.md and GATES.md, where they name `masw.*` (now `windowing.*`).
- [ ] The ledger's rulings; the final self-review against this plan and the spec. The workspace is kept until you read its rulings.
- [ ] The gate through `task-done`.
