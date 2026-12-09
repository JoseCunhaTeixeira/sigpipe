# Plan 4 with 5: the pipelines, and every repo on them

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans. It runs inline; Sonnet helpers do the follow-ups in the other repos and the mechanical moves inside sigpipe, and I review them (the user's choice, 2026-12-07). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** sigpipe ends as its three layers:
- `objects`, each with its file;
- `algorithms`;
- `sigpipe.pipelines`: typed steps, `Pipeline` written as YAML, the presets as saved pipelines, the figures, and the line runner.

`base`, `dataio`, `runs`, `transformers`, the registries and the presets' machinery go. PAC, PACo, synthlines and silex run on the new sigpipe:
- PAC answers with sigpipe's objects and computes nothing;
- PAC's petro page imports a site's own Silex model.

The user's runs are converted once, in place.

**Architecture:**
- `pipelines/step.py`:
  - `Step(Model)` is one function's settings. Its fields are the function's parameters, and a `step: Literal["<Name>"]` field names it. `run(items, folder=None) -> list` is what a pipeline calls.
  - `EachStep(Step)` applies its function to each object alone. Calling it on one object, as in `DetrendLinear()(stream)`, is calling its function.
  - Steps over every object at once (stacks, the f-k selection, `Save`, `Plot`) implement `run` themselves.
- A step is its function's name in CamelCase, its acronyms in capitals: `filter_iir` → `FilterIIR`, `dispersion_phase_shift` → `DispersionPhaseShift`, `stack_images_root` → `StackImagesRoot`, `whiten_stft_onebit` → `WhitenSTFTOnebit`, `selection_fk` → `SelectionFK`, `pick_box` → `PickBox`, `inversion_mcmc` → `InversionMCMC`. Whoever knows one knows the other.
  - Every method of every registry gets one step (the table in Task 1).
  - The modeling steps keep the spec's names (`ModalShots`, `FullWaveShots`, `ModalPassiveRecords`), and so do the noises (`WhiteNoise`, `Bursts`, `Traffic`, `BadTraces`).
- `pipelines/steps/`: `processing.py`, `imaging.py`, `picking.py`, `forward.py`, `modeling.py`, `inversion.py` and `files.py` (`Load`, `ReadSeismic`, `Save`).
- `pipelines/pipeline.py`:
  - `AnyStep` is the union of every step, tagged by `step` (`Field(discriminator="step")`).
  - `Pipeline(Model)` has `steps: tuple[AnyStep, ...]`, and `run(items=(), folder=None)` runs the steps in order.
  - `save` and `load` write and read YAML. An invalid file raises `ValueError` with `explain_errors`' lines (a misspelled step or field gets "did you mean").
- A value that comes from the data is `None` in the step and computed when the step runs, on the object it gets:
  - `FilterIIR.max_frequency` is 0.95 × the stream's Nyquist;
  - `Mute.pulse_duration` is one sample;
  - `WhitenOnebitApodized.max_frequency` is the Nyquist.
- `Shift.trigger_time = None` means each record's own trigger, from its file. The line runner gives it to each record's pipeline (`record_pipeline(processing, record)`). A bare stream cannot know it, so `Shift()` alone with `None` raises.
- `pipelines/line/processing.py`:
  - `LineProcessing(Model)` holds `mode`, `windowing`, `records: Pipeline` (each record's, once) and `windows: Pipeline` (each window's, on its records cut to its receivers). It is written as YAML.
  - The presets are `pipelines/presets/{active,passive,passive-active}.yaml`, read by `preset(mode)`. Each holds today's composite as steps, with its `Save`, `Plot` and fixed steps: detrends, apodization 0.1, correlation from the first receiver, flipped negatives.
  - `check_line(processing, profile)` raises every problem the presets' resolving finds today, before any work.
  - `run_line(processing, profile, profile_folder, runs_folder, *, workers, on_progress, packages, stop) -> RunManifest` replaces `run_processing`. The wave type sits in `DispersionPhaseShift.wave_type`, as the preset says (`rayleigh`).
- `pipelines/line/` holds the line runner and its work on a run's folder:
  - `folder.py`: the layout's names, `window_folders`, `xmid_of`, `window_folder`, `new_run_folder`;
  - `manifest.py`: `RunManifest`, its outcomes and `PetroOutcome`. Unknown keys are refused, and `processing: LineProcessing` replaces `preset`;
  - `processing.py`, `caching.py`, `stopping.py` (`finished`), `scheduling.py`, `measuring.py`, `picking.py`, `inversion.py` (with `invert_line`, the scheduling of chains moved from PAC's runner), `petro.py` and `products.py`.
- `pipelines/figures/` (Task 5b: `figures/`, a module per domain): one module per object kind, plus `style.py` and `sections.py`.
  - `figure(obj, **options)` is a `functools.singledispatch` over the object kinds.
  - The `Plot` step draws each object's figure (`normalize: bool = False`) into the folder.
  - `gather_view(stream, max_sample_count, per_trace)` is what a person sees of a gather: one sample in n kept, scaled to ±1.
- `objects/`, each with its file:
  - `spectra.py`: `TraceSpectra`, named in full and written as HDF5;
  - `chains.py`;
  - `products.py`: `LineProduct` with `made_of`, and the five products with their grids;
  - `seismic_files.py`: raw files read into `Stream`s, and `read_seismic_header`;
  - `profile_folder.py`: `read_profile(folder)`, `profile_names(input_folder)` and `ProfileError`;
  - `explaining.py`: `explain_errors`;
  - `report.py` gains `report_path` and `reported`.
- `algorithms/`:
  - `sections/` holds the grids' builders: `smoothing.py`, `velocity.py`, `petro.py`, `comparison.py`;
  - `tasks.py` holds `Stopped`, `check`, `threaded` and `ProgressCallback`. The algorithms that run tasks (SPECFEM2D's runs, the modal shots) use them below the pipelines;
  - `imaging/spectra.py` holds `trace_spectra(stream) -> TraceSpectra`;
  - `inversion/seismic/chains.py` holds a result's chains thinned for their figure.
- PAC:
  - its bookkeeping moves into `masw/bookkeeping/`: `history.py` (`Change`, `record_change`, `read_changes`, `forget`, `set_aside`), `origin.py`, `locks.py` (`run_lock`, `RunBusy`) and `staging.py` (`staging`, `commit`, `undo`);
  - its API returns sigpipe's objects;
  - its forms edit a `LineProcessing`;
  - its runners call the line runner and keep the bookkeeping.
- PACo's workflow runs on `run_line` and the steps. It takes no run lock: PAC locks a run it gives the workflow.
- Silex models:
  - sigpipe takes a model's folder (`check_silex_model(folder) -> SilexCard`, and the petro inversion on a folder);
  - PAC copies an imported model into `data/silex_models/<name>/` and lists it beside sigpipe's bundled ones.

**Tech Stack:** Python 3.14, pydantic 2, numpy, scipy, h5py, matplotlib, PyYAML; PAC (FastAPI, React and TypeScript), PACo, synthlines, silex, upgrade-runs.

**Spec:** `sigpipe/docs/superpowers/specs/2026-12-05-sigpipe-sdk-design.md`. This plan covers:
- Order items 4 and 5, the third plan of "Since 2026-12-07";
- the Layout;
- "The pipelines";
- Files;
- "Saved, never computed on view";
- "Around sigpipe";
- Checks.

## Global Constraints

- From the spec:
  - "`base`, `dataio`, `runs` and `transformers` dissolve into these three: an object's file into the object, its figure and the running of pipelines into the pipelines."
  - "**The functions are the API**, called alone in a notebook or a script."
  - "A step is a small typed model: its fields are its function's parameters, and calling it applies the function… There are no registries, method names, dicts of params, signature reading or "none" methods. A family with several methods has a step per method."
  - "`Pipeline` is a list of steps, run in order and written and read as YAML through each step's name (a union tagged by it). A preset is a saved pipeline (active, passive, passive-active), so the presets' machinery goes. A value that comes from the data (a band up to the Nyquist) is the step's own default, computed when it runs."
  - "The figures: each object's figure is a function, and a `Plot` step draws them."
  - "The line runner: a pipeline over a profile's windows into a folder: the windows in parallel, cached and stoppable, each result in its object's file. A GUI's bookkeeping on top (who changed what, locks, jobs) is PAC's."
  - "The name: the package is `sigpipe.pipelines`."
  - Files:
    - "Settings and small objects are written as their JSON; a pipeline as YAML, since people write it. Objects of large arrays… are written as HDF5."
    - "Raw seismic files… are read into `Stream`s. No CSV, GPDC or other text form of an object."
    - `save` and `load` stay each object's methods, as plans 1a–3 made them.
  - PAC:
    - "its API answers with sigpipe's objects (its `*Out` copies go); its runs are the line runner's folders, with its bookkeeping";
    - "it computes nothing: its views read saved results, its previews call sigpipe (records read through sigpipe, not obspy; a gather decimated and scaled by sigpipe; a curve's wavelengths the curve's own…); the chat stays."
  - synthlines: "its line files are what it saves, and they run without the GUI". silex: "the card it writes is sigpipe's `SilexCard`". PACo: "on sigpipe's reports, computing only what a decision needs".
  - These are anti-goals:
    - "any copy of a sigpipe object in a repo, any conversion between a repo's object and sigpipe's, any second form of an object";
    - "An adapter that keeps an old file form loading";
    - "A workflow, a GUI, jobs, an agent or a training loop in sigpipe."
  - Checks:
    - curves, images, models, sections and soil models are equal by value;
    - "PAC's old P2 runs are converted once and load";
    - lines and inversions stay within 5 % of their time.
- The user's choices:
  - the six suites run once, at the final review; a task runs the tests its changes reach;
  - checks that each behaviour breaks are made on new code only, not on moved code;
  - Sonnet helpers do the follow-ups and the mechanical moves, and I review them; sigpipe's API does not change while a helper runs;
  - P2 is made again at the SDK's end, here, against `~/tmp/p3/after-3`;
  - the user's runs are converted once, here, in place after a reflink copy;
  - PAC's petro page imports a site's own Silex model: sigpipe checks it, PAC copies it into its data and lists it beside the bundled ones.
- Code:
  - `Model` is the one data class;
  - names are in full (the spec's table), a quantity's ending with its SI unit (Task 5b3), digits are grouped;
  - sigpipe imports no other repo and names no workflow or agent; PACo never imports PAC;
  - pyright gives 0 errors and ruff is clean;
  - a `# pyright: ignore[rule]` comment goes only where pyright misses what the code does;
  - commits carry no co-author or session trailer.

## Review Focus

1. **A pipeline or a line's processing written by hand, with a step or a field misspelled.** It is refused with the step's place, the field and "did you mean". It never runs on a default.
2. **A run saved before this plan, opened by the new code**: its `preset`, its `.npz` spectra, an old `history.jsonl` key. It is refused by name until the script converts it, and the converted run shows the same views.
3. **A value the data give, left to `None` and computed when the step runs.** The filter's top, the mute's pulse, the whitening's top and each record's trigger take the same numbers as the old resolved preset.
4. **A stop during a line's records, its windows, or a line's inversion.** It behaves as today: with no window done, the run is removed; otherwise the finished windows are kept, the manifest says the run was stopped, and the results set aside come back.
5. **PAC's form switching a stage's method and back, or turning the muting off.** Its values are kept. The muting off removes `Shift` and `Mute`, and the run is not muted.

---

### Task 1: Steps and `Pipeline`; the running primitives; synthlines on the steps

**Files:**
- Create in sigpipe:
  - `pipelines/__init__.py` (docstring);
  - `pipelines/step.py`, `pipelines/pipeline.py`;
  - `pipelines/steps/{__init__,processing,imaging,picking,forward,modeling,inversion,files}.py`;
  - `algorithms/tasks.py` (from `base/stopping.py` and `base/threads.py`);
  - `objects/explaining.py` (from `base/explaining.py`);
  - `tests/pipelines/test_steps.py`, `tests/pipelines/test_pipeline.py`.
- Move: `transformers/modeling.py`, `perturbing.py` and `seeds.py` into `pipelines/steps/modeling.py` (the seeds with them); their tests too.
- Modify: every import of `base.stopping`, `base.threads` and `base.explaining`, in sigpipe and the repos (helpers).
- Delete: `base/stopping.py`, `base/threads.py`, `base/explaining.py`, `transformers/{modeling,perturbing,seeds}.py`.
- Helpers, after sigpipe's commit:
  - synthlines: `lines.py`, `config.py` (its own `ConfigError`: `transformers/config.py` goes in Task 2), `app/server.py` and the tests;
  - PACo: `stopping.py`, `synthetic/library.py`, its tests.

**Steps per registry method** (each step's fields are its function's keyword parameters, with the same defaults):

| registry | steps |
|---|---|
| apodization, correlation, filtering, flipping, muting, normalization, padding, residual phase, segmentation, selection, shifting | `ApodizeHanning`, `CorrelateCross`, `FilterIIR`, `Flip`, `Mute`, `NormalizeOnebit`, `Pad`, `ArrivalResidualPhase`, `SliceSegments`, `SelectionFK`, `Shift` |
| detrending | `DetrendConstant`, `DetrendLinear` |
| stacking (streams) | `StackLinear`, `StackRoot`, `StackPhaseWeighted` |
| whitening | `WhitenOnebit`, `WhitenOnebitApodized`, `WhitenSavgol`, `WhitenSTFTOnebit`, `WhitenSTFTSavgol` |
| the composites' correlations | `ActiveShotCorrelation`, `BidirectionalCorrelation` |
| dispersion, its stacking, beamforming | `DispersionPhaseShift`, `DispersionFTAN`, `StackImagesLinear`, `StackImagesRoot`, `StackRidgeEntropyImage`, `BeamformCross` (torch imported when it runs) |
| picking | `PickBox`, `PickLasso`, `PickTracking`, `PickArrivals` |
| inversion | `InversionMCMC`, `InversionSilex` (keras imported when it runs) |
| forward | `Dispersion` (an elastic column's curve). A petrophysical column takes its rock physics first; the step's name is a ruling if `elastic` clashes with the `Elastic` object. |
| files | `Load` (objects' files by the kind in their names), `ReadSeismic` (raw files with their acquisitions), `Save`, `Plot` (`normalize: bool = False`) |

`Plot` and `SelectionFK`'s figure call dataio's plotting until Task 3 moves it. `PlotSpectra` has no step: the stacked correlations' spectra are saved by `measure_window`, as a record's are by `measure_records` (Task 2).

**Interfaces:**
- Produces:
  - `sigpipe.pipelines.step.Step`, `EachStep`;
  - `sigpipe.pipelines.pipeline.Pipeline`, `AnyStep`;
  - `sigpipe.pipelines.steps.<family>.<Step>`;
  - `sigpipe.algorithms.tasks.{Stopped, check, threaded, ProgressCallback}`;
  - `sigpipe.objects.explaining.explain_errors`.

- [ ] **Step 1: Write the failing tests** (`tests/pipelines/`)

```python
def test_a_step_applies_its_function(stream_1000_hz):
    expected = filter_iir(stream_1000_hz, min_frequency=5.0, max_frequency=40.0)
    assert FilterIIR(min_frequency=5.0, max_frequency=40.0)(stream_1000_hz) == expected  # by value


def test_every_registry_method_has_its_step():
    steps = {cls.__name__: cls for cls in get_args(get_args(AnyStep)[0])}
    for registry in REGISTRIES:  # algorithms/registries.py's *_METHODS, while they exist
        for function in registry.values():
            step = steps[camel_case(function.__name__)]
            assert keyword_defaults(function) == field_defaults(step)  # the object left out


def test_a_band_left_to_none_is_computed_when_the_step_runs(stream_1000_hz):
    assert FilterIIR(min_frequency=1.0)(stream_1000_hz) == filter_iir(
        stream_1000_hz, min_frequency=1.0, max_frequency=0.95 * 500.0
    )
    assert Mute(min_velocity=100.0)(stream_1000_hz) == mute(
        stream_1000_hz, min_velocity=100.0, pulse_duration=1 / 1_000
    )
    assert WhitenOnebitApodized()(stream_1000_hz) == whiten_onebit_apodized(
        stream_1000_hz, max_frequency=500.0
    )


def test_a_misspelled_field_is_refused_with_its_step(tmp_path):
    (tmp_path / "p.yaml").write_text("steps:\n- step: FilterIIR\n  min_frequncy: 5.0\n")
    with pytest.raises(ValueError, match="steps.0.*min_frequncy.*did you mean.*min_frequency"):
        Pipeline.load(tmp_path / "p.yaml")


def test_a_pipeline_is_read_as_it_was_written(tmp_path):
    pipeline = Pipeline(steps=(DetrendLinear(), FilterIIR(min_frequency=5.0, max_frequency=40.0)))
    pipeline.save(tmp_path / "p.yaml")
    assert "step: FilterIIR" in (tmp_path / "p.yaml").read_text()
    assert Pipeline.load(tmp_path / "p.yaml") == pipeline


def test_a_misspelled_step_is_refused_by_name(tmp_path):
    (tmp_path / "p.yaml").write_text("steps:\n- step: FilterIRR\n")
    with pytest.raises(ValueError, match="FilterIRR.*did you mean.*FilterIIR"):
        Pipeline.load(tmp_path / "p.yaml")


def test_a_step_that_writes_needs_the_folder(stream_1000_hz):
    with pytest.raises(ValueError, match="Save"):
        Pipeline(steps=(Save(),)).run([stream_1000_hz])


def test_a_shift_left_to_the_records_own_trigger_needs_it(stream_1000_hz):
    with pytest.raises(ValueError, match="trigger_time"):
        Shift()(stream_1000_hz)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `cd sigpipe && UV_NO_SYNC=1 uv run pytest tests/pipelines -q`
Expected: FAIL, with `ModuleNotFoundError: No module named 'sigpipe.pipelines'`.

- [ ] **Step 3: Implement the steps, `Pipeline` and its YAML; move tasks, explaining, modeling and the noises**

Each step is a few lines: its fields, its literal, and its call to its function. A field the data give is `None`, with a one-line rule in the step's docstring. `Pipeline.run` passes `folder` on to each step. `Save` and `Plot` refuse to run without one, naming themselves. `SelectionFK`, given a folder, writes its `Selection` there with its figure; that figure function moves in Task 3, and until then the step calls `dataio/selection_plotting.save_selection`.

- [ ] **Step 4: Run them to verify they pass, then sigpipe's moved tests and synthlines' suite**

Run:
- `cd sigpipe && UV_NO_SYNC=1 uv run pytest tests/pipelines tests/algorithms -q -n auto`
- `cd synthlines && UV_NO_SYNC=1 uv run pytest -q -n auto`

Expected: PASS.

- [ ] **Step 5: Commit** (sigpipe, then synthlines and PACo after the helpers' review)

```bash
git commit -m "Steps and Pipeline: a typed step per method (its function's name in CamelCase), a pipeline written and read as YAML through a union tagged by each step's name; the modeling steps and the noises in pipelines.steps.modeling; Stopped, check and threaded in algorithms.tasks; explain_errors in objects.explaining"
```

### Task 2: The presets as saved pipelines; the line runner's processing; PAC's forms and PACo's workflow on them

**Files:**
- Create in sigpipe:
  - `pipelines/line/{__init__,processing,folder,manifest,caching,stopping}.py`;
  - `pipelines/presets/{active,passive,passive-active}.yaml`;
  - `tests/pipelines/line/test_processing.py`.
- Move: `runs/processing.py` → `pipelines/line/processing.py`, `runs/caching.py` → `pipelines/line/caching.py`, and `runs/stopping.py`'s `finished` → `pipelines/line/stopping.py`; `dataio/run/models.py` → `pipelines/line/manifest.py`; the run folder's names from `dataio/run/finding.py` → `pipelines/line/folder.py`.
- Rename: `trigger_shift_s` → `trigger_shift`, `shot_time_s` → `shot_time` (in `processing.py`, on a `LineProcessing` and a `Record`).
- Delete: `algorithms/presets/`, `algorithms/registries.py`, `base/transformer.py`, `base/methods.py`, `transformers/`, `runs/processing.py`, `runs/caching.py`, and their tests (the presets' checks become `check_line`'s).
- Modify:
  - `runs/measuring.py`: on a `LineProcessing`, `record_pipeline` without `Shift` and `Mute` for the record before its muting; `measure_window` saves the stacked correlations' spectra (`PlotSpectra` goes);
  - `objects/profile.py`: `ProcessingMode` stays.
- PAC:
  - `api/routers/config.py`: `GET /presets/{mode}` answers `{processing: LineProcessing, steps: {name: defaults}}`, the defaults of the steps a form may switch to, from sigpipe's step classes. `POST /config` checks with `check_line`, 422 with its problems;
  - `api/jobs.py`, `runners/computing.py`: `run_line`;
  - `io/quality/runs.py`: a setting's origin, from the run's steps against `preset(mode)`'s;
  - the front end: `presets.ts`, the three config forms, `components/computing.tsx` and `components/FilterSpectrum.tsx` edit a `LineProcessing`. A stage's method is the step's kind; switching it takes the step's defaults from `steps`.
- PACo:
  - `workflow/{run,windows,images,picking}.py`, `synthetic/yardstick.py`, `scripts/synthetic_sheet.py` and the tests, on `preset`, `run_line` and the steps;
  - `workflow/run.py` takes no run lock.
- upgrade-runs (mine): the plan-4 conversion of `run.json`, written and tested, run in Task 8. Each stage and method of `preset` becomes its step, with the same values and the derived ones kept; `wave_type` goes into `DispersionPhaseShift`; `windowing` and `mode` stay.

**Interfaces:**
- Consumes: Task 1's steps and `Pipeline`.
- Produces:
  - `sigpipe.pipelines.line.processing.{LineProcessing, preset, check_line, run_line, record_pipeline, trigger_shift, shot_time, preprocess_records, process_windows}`;
  - `sigpipe.pipelines.line.manifest.{RunManifest, RecordOutcome, WindowOutcome, InputFile, RunError}`;
  - `sigpipe.pipelines.line.folder.{RECORDS_FOLDER, WINDOW_FILE, IMAGE_FILE, window_folder, window_folders, xmid_of, new_run_folder}`.

- [ ] **Step 1: Write the failing tests**

```python
def test_each_preset_reads_as_its_mode(mode):
    processing = preset(mode)
    assert processing.mode == mode and processing.windows.steps  # parametrized over the three

def test_the_active_preset_is_the_old_composite():
    steps = [step.step for step in preset(ProcessingMode.ACTIVE).records.steps]
    assert steps == ["Shift", "DetrendConstant", "DetrendLinear", "Mute", "FilterIIR", "Save", "Plot"]

def test_a_record_left_to_its_own_trigger_takes_its_files(profile_with_trigger):
    record = profile_with_trigger.records[0]  # trigger_time 0.02 in its header
    shift = record_pipeline(preset(ProcessingMode.ACTIVE), record).steps[0]
    assert shift == Shift(trigger_time=0.02)

def test_check_line_names_a_filter_above_the_nyquist(profile_1000_hz):
    processing = preset(ProcessingMode.ACTIVE)  # FilterIIR.max_frequency set to 600 Hz
    with pytest.raises(ValueError, match=r"FilterIIR.max_frequency \(600 Hz\) must be below the Nyquist"):
        check_line(with_filter_top(processing, 600.0), profile_1000_hz)

def test_a_manifest_of_the_old_form_is_refused_by_its_key(old_run_json):
    with pytest.raises(ValidationError, match="preset"):
        RunManifest.model_validate_json(old_run_json)

def test_a_line_run_with_the_old_and_new_code_gives_the_same_images(...):
    # temporary: run_processing (before its deletion) and run_line on the test profiles, each
    # window's image equal by value; deleted with run_processing in Step 3, the P2 check (Task 8)
    # its lasting form
```

PAC (pytest and vitest):
- `test_get_preset_answers_the_saved_pipeline`: the answer validates as a `LineProcessing`, and `steps` has `StackRoot`'s defaults;
- `test_a_run_with_an_unknown_step_is_refused_with_its_name` (422);
- `computing.test.tsx`: switching stacking to root and back keeps `coherence_power`; the muting off leaves neither `Shift` nor `Mute` in `records`.

- [ ] **Step 2: Run them to verify they fail**

Run: `cd sigpipe && UV_NO_SYNC=1 uv run pytest tests/pipelines/line -q`
Expected: FAIL, with `ModuleNotFoundError: sigpipe.pipelines.line`.

- [ ] **Step 3: Implement `LineProcessing`, the presets, `check_line` and `run_line`; compare old and new on the test profiles; delete the old code**
  - `check_line` keeps `resolving.py`'s rules and their messages, each named by the step's field.
  - The cache key is made of the windows' pipeline (its JSON), the window, the records' hashes and the code's version.
  - A failing record or window is kept as today, and a stop behaves as today (Review Focus 4).

- [ ] **Step 4: Run sigpipe's suite, then PAC's tests and front end, PACo's suite and upgrade-runs' new tests**

Run:
- `cd sigpipe && UV_NO_SYNC=1 uv run pytest -q -n auto`
- `cd PAC && UV_NO_SYNC=1 uv run pytest -q -n auto && cd frontend && npm run build && npx vitest run`
- `cd PACo && UV_NO_SYNC=1 uv run pytest -q -n auto`
- `cd upgrade-runs && <PAC's python> -m pytest test_upgrade_runs.py -q -k plan4`

Expected: PASS.

- [ ] **Step 5: Commit** (each repo)

```bash
git commit -m "The presets as saved pipelines (active, passive, passive-active: each record's steps and each window's, as YAML) and the line runner's processing (run_line, check_line); the registries, the presets' machinery, the transformers and the processing runs gone; run.json holds the line's processing"
```

### Task 3: Each object's figure a function; the `Plot` step

**Files:**
- Create: `pipelines/figures/{__init__,style,stream,spectra,selection,beam,dispersion,velocity,petro,inversion,sections}.py` and `tests/pipelines/test_figures.py`.
- Move:
  - `dataio/plot_config.py` → `style.py`;
  - `dataio/stream/plotting.py` → `stream.py`, adding `gather_view`;
  - `dataio/signal_plotting.py`'s figure → `spectra.py`;
  - `dataio/selection_plotting.py`'s figure → `selection.py`;
  - `dataio/beam/plotting.py` → `beam.py`;
  - `dataio/dispersion/{plotting,section}.py` → `dispersion.py`;
  - `dataio/velocity_model/*` → `velocity.py`;
  - `dataio/petro_model/{plotting,section,window_plotting}.py` → `petro.py`;
  - `dataio/inversion/{plotting,summary}.py`' figures → `inversion.py`;
  - `dataio/section_plotting.py` and the line modules' figures → `sections.py`.
- Name in full: `plot_dispersion_curves`' `fmin`, `fmax`, `vmin` and `vmax` go (no caller passes them).
- Delete: `dataio/registry.py` (its handlers by type become `figure`, and `Save` and `Load` name files by their kind).

**Interfaces:**
- Consumes: Task 1's `Plot`, which now draws through `figure`.
- Produces:
  - `sigpipe.pipelines.figures.figure` (singledispatch: `Stream`, `TraceSpectra`, `Selection`, `Beam`, `DispersionImage`, `DispersionCurves`, `VelocityModel`, `PetroModel`, `InversionResult`);
  - `sigpipe.pipelines.figures.stream.gather_view`.

- [ ] **Step 1: Write the failing tests**

```python
def test_every_object_with_a_figure_draws_it(any_object):  # parametrized over the kinds above
    assert isinstance(figure(any_object), Figure)


def test_plot_writes_each_objects_figure(tmp_path, image):
    Pipeline(steps=(Plot(normalize=True),)).run([image], tmp_path)
    assert (tmp_path / "DispersionImage_0000.png").is_file()


def test_a_gather_view_keeps_one_sample_in_n_scaled_by_trace(stream_1000_samples):
    view = gather_view(stream_1000_samples, max_sample_count=800, per_trace=True)
    assert (
        view.sample_count == 500
        and np.abs(view.amplitudes).max(axis=1).tolist() == [1.0] * view.trace_count
    )
```

- [ ] **Step 2: Run them to verify they fail**, with `ModuleNotFoundError: sigpipe.pipelines.figures`.
- [ ] **Step 3: Move the figures (helper, mechanical), write `figure` and `Plot`; the line runner's figures call them**
- [ ] **Step 4: Run sigpipe's tests** (`tests/pipelines`, `tests/dataio`) and PAC's, PACo's and synthlines' suites. Expected: PASS.
- [ ] **Step 5: Commit**

```bash
git commit -m "Each object's figure a function in pipelines.figures (figure, by the object's kind), drawn by the Plot step; a gather as a person sees it (gather_view); plot_dispersion_curves without its unused bounds"
```

### Task 4: The objects' files; the sections' builders in algorithms; `Workspace` gone

**Files:**
- Create:
  - `objects/{spectra,chains,products,seismic_files,profile_folder}.py`;
  - `algorithms/sections/{__init__,smoothing,velocity,petro,comparison}.py`;
  - `algorithms/imaging/spectra.py`, `algorithms/inversion/seismic/chains.py`.
- Move:
  - `dataio/stream/loading.py` and `dataio/_h5.py` → `objects/seismic_files.py`. `load_stream`'s cut to receivers goes: the runner loads each record's `Stream` and cuts it with `window_records`;
  - `dataio/profile/` → `objects/profile_folder.py`: `load_profile(name, workspace)` → `read_profile(folder)`, `list_profiles` → `profile_names(input_folder)`;
  - `dataio/signal_plotting.TraceSpectra` → `objects/spectra.py` as `TraceSpectra(positions, frequencies, amplitudes, min_frequency, max_frequency)`, written as HDF5 (`TraceSpectra_<index>.hdf5`, was `.npz`); `trace_spectra` and `stream_spectra` → `algorithms/imaging/spectra.py`;
  - `dataio/inversion/window.py`'s `Chains`, `ChainTraces` and `Marginal` → `objects/chains.py`, and `window_chains` → `algorithms/inversion/seismic/chains.py`;
  - `dataio/run/products.py` and the five products with their grids → `objects/products.py`; the grids' math (`velocity_grid`, the smoothing, `along_line`, the informed elevations, the interface shares, the uncertainties, `grids_of`, `petro_grid`, `rock_physics_grid`) → `algorithms/sections/`;
  - `dataio/run/reports.py` → `objects/report.py`.
- Delete: `base/workspace.py` (`Workspace`, `Folders`). Functions take the folders they read and write, and a worker count.
- Repos (helpers): every `load_profile`, `Folders` and moved import. The plan-3 deferral: PAC's `SavedSpectra.band_hz` goes with `TraceSpectra`.
- upgrade-runs (mine): each `Spectra_<index>.npz` → `TraceSpectra_<index>.hdf5`, written and tested.

**Interfaces:**
- Produces: `sigpipe.objects.spectra.TraceSpectra`, `sigpipe.objects.chains.Chains`, `sigpipe.objects.products.{LineProduct, PseudoSections, InversionSection, InversionComparisons, PetroSections, PetroComparison}`, `sigpipe.objects.seismic_files.{read_streams, read_seismic_header}`, `sigpipe.objects.profile_folder.{read_profile, profile_names, ProfileError, RECEIVER_POSITIONS_FILE, SOURCE_POSITIONS_FILE}`, `sigpipe.objects.report.{report_path, reported}`, `sigpipe.algorithms.sections.<module>.<function>`.

- [ ] **Step 1: Write the failing tests**

```python
def test_trace_spectra_are_saved_and_loaded_by_value(tmp_path, spectra):
    spectra.save(tmp_path / "TraceSpectra_0000.hdf5")
    assert TraceSpectra.load(tmp_path / "TraceSpectra_0000.hdf5") == spectra


def test_a_profile_folder_is_read_by_its_folder(profile_folder):
    assert read_profile(profile_folder).name == profile_folder.name
```

The moved tests keep their assertions: the readers, the profile's folder, the products' files, the grids.

- [ ] **Step 2: Run them to verify they fail**, with `ModuleNotFoundError`.
- [ ] **Step 3: Move (helpers for the mechanical part), write `TraceSpectra` and `read_profile`, and run the upgrade-runs conversion's test**
- [ ] **Step 4: Run sigpipe's suite and every repo's tests that import the moved names.** Expected: PASS.
- [ ] **Step 5: Commit**

```bash
git commit -m "The objects' files: raw records read into Streams, a profile read from its folder, a stream's spectra (TraceSpectra, named in full, as HDF5), an inversion's chains, the line's products; the sections' builders in algorithms.sections; Workspace gone, each function given its folders"
```

### Task 5: The line's work on a run's folder in `pipelines/line`; PAC's bookkeeping in PAC; `dataio`, `runs` and `base` gone

**Files:**
- Move into sigpipe's `pipelines/line/`:
  - `dataio/dispersion/{modes,picks}.py` → `picking.py`. `hand_curves` takes the hand-picked modes from its caller: who picked a curve is PAC's to say;
  - `dataio/inversion/{window,files,measuring,line}.py` → `inversion.py`, `measuring.py` and `products.py`;
  - `dataio/petro_model/*` → `petro.py`, `measuring.py` and `products.py`;
  - `runs/{line,measuring,petro,scheduling}.py` → `products.py`, `measuring.py`, `petro.py` and `scheduling.py`;
  - `dataio/run/finding.py`'s rest → `folder.py`.
- New in sigpipe: `invert_line(run_folder, units, prior, sampling, modes, workers, on_window=None, stop=None) -> tuple[InversionOutcome, ...]`, PAC's `runners/inversion.py`'s scheduling of the chains, the way `invert_line_petro` is built. `InversionOutcome` sits beside `PetroOutcome` in `manifest.py`.
- Move into PAC's `masw/bookkeeping/`:
  - `dataio/run/history.py` → `history.py`, refusing unknown keys (the plan-3 deferral);
  - `dataio/run/origin.py` → `origin.py`;
  - `dataio/run/{locking,writing}.py` → `locks.py`;
  - `runs/stopping.py`'s `staging`, `commit` and `undo` → `staging.py`.
- PACo: `scripts/load_runs.py` moves to PAC's `scripts/` (it loads PAC's runs, their history with them), and PACo's imports follow.
- upgrade-runs: reads PAC's bookkeeping from PAC.
- Delete: `dataio/`, `runs/`, `base/`.

**Interfaces:**
- Consumes: Tasks 2–4's modules.
- Produces:
  - `sigpipe.pipelines.line.{picking,inversion,petro,measuring,products,scheduling}.<function>`, with the names of today's functions;
  - `sigpipe.pipelines.line.inversion.invert_line`;
  - `masw.bookkeeping.{history,origin,locks,staging}`.

- [ ] **Step 1: Write the failing tests**

`test_invert_line_inverts_each_window_and_keeps_a_failing_one_to_itself` and `test_invert_line_stopped_keeps_the_windows_done` (sigpipe) test the new code, and get the behaviour-break checks. PAC's tests of its inversion runner test it through `invert_line`. The moved tests keep their assertions.

- [ ] **Step 2: Run them to verify they fail**, with `ModuleNotFoundError`.
- [ ] **Step 3: Move (helpers), write `invert_line`; PAC's runner keeps its history, staging and lock around it**
- [ ] **Step 4: Run sigpipe's, PAC's, PACo's and synthlines' suites and upgrade-runs' tests.** Expected: PASS; `grep -rn "sigpipe\.\(dataio\|runs\|base\|transformers\)" sigpipe PAC PACo synthlines silex upgrade-runs --include=*.py` finds nothing.
- [ ] **Step 5: Commit**

```bash
git commit -m "The line's work on a run's folder in pipelines.line (picking, inversion with invert_line, petro, measuring, products, scheduling); who changed what, the curves' origin, the run's lock and the staged results are PAC's; dataio, runs and base gone"
```

### Task 5b: Every layer sorted by domain; the line an application (`applications/line/`)

The user, 2026-12-08, approving `docs/superpowers/specs/2026-12-08-sigpipe-architecture.md` by survey:
- the core (objects, io, algorithms, figures, steps, running) is sorted by the same domains in every layer, objects included;
- forward and inversion mirror each other;
- the line is an application that applies the core's steps, computing and drawing nothing, its modules directly in `applications/line/`.

The first try (the line's own three layers) is set aside in each repo's stash, unused.

**Files:**
- Move every module of sigpipe to its place in the architecture's tree (`git mv`).
  - The map (each old module → its new one, and each moved name where a module splits) is written from the tree as `$J/architecture_map.py`.
  - The imports and dotted paths are rewritten from it in sigpipe, PAC, PACo, synthlines, silex and upgrade-runs: code, tests and docs, except `docs/superpowers`' history.
- Split where the architecture says, names kept:
  - `objects/products.py`:
    - `ComparisonGrids` → `objects/dispersion/sections.py`, beside `DispersionSection` and `PseudoSection` from `objects/dispersion.py`;
    - the drawn section's grids (`AlongLine`, `SectionWindow`, `LineSection`, `RockPhysicsGrid`, `RockPhysicsQuantity`) → `objects/grounds/sections.py`;
    - `LineProduct` and its kinds → `applications/line/products.py`;
    - `Stage` → `applications/line/folder.py`.
  - Out of `objects/dispersion.py`: `pseudo_section()` → `algorithms/dispersion/sections.py`, beside `algorithms/sections/comparison.py`'s grids.
  - Out of `algorithms/measures/model.py`:
    - the posterior summaries (`sampled_values`, `shear_velocity_spread`, `dispersion_spread` and their constants) → `algorithms/inversion/dispersion/seismic/posterior.py`;
    - `depth_of` → `objects/inversion/chains.py`;
    - `INTERFACE_DEPTH_STEP` → `objects/measures/report.py`.
  - `MODEL_DEPTH_STEP` → `objects/inversion/inversion.py`.
  - `soil_dispersion` → `algorithms/forward/dispersion/petro.py`. `algorithms/forward/dispersion.py` → `algorithms/forward/dispersion/seismic.py`.
  - `pipelines/line/stopping.py` → `running/stopping.py`; `set_aside` and `replaced_folder` → `applications/line/folder.py`, with `commit` no longer calling the line's `set_aside`.
  - `pipelines/line/caching.py` → `running/caching.py`; `window_key` → `applications/line/runner.py`.
- Merge the steps and the figures by domain, as the tree says.
- Into the core, out of the line's modules:
  - what they draw (`section_figure`, `petro_figure`, `rock_physics_figure`, `SectionQuantity`, the comparisons' and the line summary's drawing) → `figures/`;
  - what they compute (`predicted_curve`, `mode_curves`, the records' common band) → their domains' algorithms.
- Move the tests to mirror the source tree, basenames unique.
- `tests/test_homogeneity.py`: the layout and import rules below.
- Each folder's `__init__.py` docstring lists its files. README: the layout block.
- `pyproject.toml`: the bundled Silex models' package data at their new place.

**Interfaces:**
- Consumes: Task 5's modules.
- Produces the architecture's tree:
  - `sigpipe.objects.<domain>.*`, `sigpipe.io.*`, `sigpipe.algorithms.<domain>.*`;
  - `sigpipe.figures.<domain>`, `sigpipe.pipelines.steps.<domain>`;
  - `sigpipe.running.{tasks,workers,scheduling,stopping,caching,locking}`;
  - `sigpipe.applications.line.{processing,folder,manifest,runner,picking,inversion,petro,measuring,products,picking_products,inversion_products,petro_products}`.
  - Names are kept but for those the architecture moves.

- [ ] **Step 1: Write the failing tests** (`test_homogeneity`):
  - `test_every_layer_is_sorted_by_domain`: `objects/`' and `algorithms/`' folders, and `figures/`' and `pipelines/steps/`' modules, are the domains, beside their shared modules (`objects/model.py`, `explaining.py`, `coordinate.py`; `figures/style.py`, `sections.py`; `steps/files.py`).
  - `test_imports_go_one_way`:
    - objects import objects; `running` imports the objects' base alone; `io` imports objects;
    - algorithms import objects, `running` and other algorithms of their own domain or of the domains above;
    - figures import objects; steps import objects, `running`, algorithms and figures;
    - applications import the core and never each other.
  - `test_the_core_never_imports_an_application`.
  - `test_the_core_imports_without_its_extras`: every module of the core imported with torch and keras blocked, but `beams/beamforming.py`'s and Silex's.
- [ ] **Step 2: Run them.** Expected: FAIL (no domain folders).
- [ ] **Step 3: Move by the map and rewrite every repo's imports (a script; my review)**
- [ ] **Step 4: Split and merge as listed, the tests moved with them**
- [ ] **Step 5: Run the six suites.** Expected:
  - PASS;
  - a grep of the map's old paths through sigpipe, PAC, PACo, synthlines, silex and upgrade-runs finds only `docs/superpowers`' history.
- [ ] **Step 6: Commit** (each repo; sigpipe in two: the move, then the splits)

```bash
git commit -m "Every layer sorted by the same domains (acquisition, records, dispersion, beams, grounds, forward, inversion, measures), forward and inversion mirrored; io and running the core's; the line an application, applications/line, applying the core's steps"
```

### Task 5b2: One way for anything: grids and columns by algorithms, each fact written once, a module per line stage, a program's own steps in its pipelines

The user, 2026-12-08, said three things:
- "i need the simplest architectures, one way for anything, no repetition, you have the liberty to change it and putting stuff back to the other repos if you find it more logical in an industrial repos";
- "i need sigpipe to become the next reference in near surface seismic processing so it needs to be modular and easy to implement on";
- by survey, a lab's own step is "Named in the lab's code" (`Pipeline[SigpipeStep | PickCNN]`, with the line application on sigpipe's steps only), with no registry.
- "do we really need to write pieplines in yaml ? i liked the >>"; "i want on way to do things, i beleive it is getting too complicated"; "aaha no do not replace yaml with json, if you necessarly need tohose file syaml is ok"; "do wahaterver yiu find best and simpler, and straight to the pint, non redundant": a pipeline is built one way, `Pipeline(steps=(...))`, the constructor pydantic reads its file through (no `>>`, a second way); its file and the presets stay YAML.

The rule this task applies:
- An object holds its data, its checks, its own file and its answers about itself, by its own definition: a column's velocities at elevations, a ground's column at a position with its water table, a wavelet's samples.
- A new object made by a method with choices of its own is an algorithm, and a figure takes the computed object. Such choices are a grid's steps or a smoothing.
- Not known is empty, never made up (the user, 2026-12-08: "if we do not know something we do not make it up, we let that empty"; "do not keep your gardner thing, it does not make sense for our applications").

**Files:**
- Grids and columns out of the objects:
  - Remove `VelocitySection.to_grid` and `PetroSection.to_grid`, which grid by the nearest model. With them go `plot_velocity_models_section` and `plot_petro_models_section`, the figures that called them; no program uses these. A section is gridded by `velocity_grid` and `petro_grid` and drawn by `plot_line_section` and `plot_petro_grid`.
  - `objects/grounds/ground.py`'s `to_grid` becomes `ground_grid(ground: Ground, positions: np.ndarray, depth_step: float, max_depth: float) -> VelocityGrid` in `algorithms/grounds/sections/velocity.py`.
  - `VelocityModel.from_shear_velocities` goes, and with it the densities 0.32 Vp + 770 kg/m³ it gave every inversion's column since sigpipe's first inversion:
    - a column's `densities` are None when not known, and an inversion's columns hold none;
    - the curves' forward (sigpipe's and the core's samplers) gives every layer one density, sigpipe-core's `EQUAL_DENSITY_KG_PER_M3` (1,000), whose value cancels: the curves depend on the densities' ratios alone;
    - what depends on the densities themselves (a mode's eigenfunctions and energy integrals, a force's excitations, the kernels to the densities, a mesh, a shot) refuses a column without them;
    - a soil column's substratum holds its densities; a varying synthetic line keeps each layer's drawn density (no 1/4-power scaling with the velocities).
  - `VelocityModel.smoothed` (with its transitions) becomes `smoothed_column(column: VelocityModel, depth_step: float, max_depth: float) -> VelocityModel` in `algorithms/grounds/columns/smoothing.py`.
- A program's own steps:
  - In `pipelines/pipeline.py`, `SigpipeStep` is the union of sigpipe's steps; `AnyStep` goes, and its tag moves onto the pipeline's field.
  - `class Pipeline[Steps: Step = SigpipeStep]` holds `steps: tuple[Annotated[Steps, Field(discriminator="step")], ...]`.
  - `Pipeline[SigpipeStep | PickCNN]` holds, reads and writes a lab's step beside sigpipe's; a bare `Pipeline` holds sigpipe's steps.
  - README's guide to adding a method says both ways.
- Each fact written once:
  - A package's docstring says what the package is, without listing its files.
  - A module's docstring says what it holds and what to call.
  - README's layout shows the top level only.
- One module per line stage: `picking_products.py` merges into `picking.py`, `inversion_products.py` into `inversion.py`, and `petro_products.py` into `petro.py`.
- `objects/measures/report.py`'s `figure` (a number as the measures' texts write it) is renamed `number_text`, leaving one `figure` in sigpipe, the dispatcher.
- Every repo's imports follow: PAC, PACo, synthlines, silex and upgrade-runs.

- [ ] **Step 1: Write the failing tests:**
  - `test_a_programs_own_step_runs_in_its_pipelines_read_and_written` (tests/pipelines/test_pipeline.py):
    - a `Gain` step (`factor`, the amplitudes times it) is defined in the test;
    - `Pipeline[SigpipeStep | Gain](steps=(Gain(factor=3.0), DetrendLinear()))` is that pipeline;
    - it runs on a stream as `detrend_linear` of the amplitudes tripled;
    - it is read back as written from its YAML by `Pipeline[SigpipeStep | Gain].load`;
    - `Pipeline.load` of that file refuses it, naming `Gain`.
  - `test_every_module_says_what_it_holds_and_a_package_lists_no_files` (tests/test_homogeneity.py): every module of `src/sigpipe` has a docstring, and no `__init__.py` holds a line `- <name>.py:` or anything but its docstring. It replaces `test_a_folder_lists_its_files_and_what_to_call_in_each`.
  - The ground's grid tests move to tests/algorithms/grounds/sections/test_sections_velocity.py on `ground_grid`: `test_a_ground_on_a_grid_samples_its_columns`, `test_a_grid_gives_back_the_columns_whose_interfaces_lie_on_its_cells` and `test_a_ground_on_a_grid_keeps_its_surfaces_elevations`.
  - The column's smoothing tests move to tests/algorithms/grounds/columns/test_columns_smoothing.py.
  - Densities not known:
    - test_velocity_model.py: `test_a_column_whose_densities_are_not_known_holds_none`, `test_a_grid_without_densities_gives_its_columns_without_them`;
    - test_sections_velocity.py: `test_a_ground_without_densities_is_gridded_without_them`;
    - test_forward_dispersion.py: `test_a_column_without_densities_has_the_curves_of_any_one_density_in_every_layer`, `test_what_depends_on_the_densities_themselves_needs_them`;
    - `test_an_inversions_columns_hold_no_densities` (test_inversion_mcmc.py), `test_a_soil_columns_substratum_holds_its_densities` (test_petro_model.py), `test_a_variation_scales_thickness_and_velocities_and_keeps_each_layers_density` (test_ground.py), `test_a_mesh_needs_its_grounds_densities` (test_forward_fullwave_mesh.py), `test_a_modes_excitations_need_its_columns_densities` (test_forward_modal_paths.py).
- [ ] **Step 2: Run them.** Expected: FAIL. The new names do not exist yet, and the packages' docstrings still list their files.
- [ ] **Step 3: Move, merge and rename as listed, and follow in every repo.** README and the architecture doc say each rule once.
- [ ] **Step 4: Run the six suites.** Expected: PASS, with pyright 0 and ruff clean in each.
- [ ] **Step 5: Commit** each repo.

```bash
git commit -m "One way for anything: a section's, a ground's and a column's grids and smoothing algorithms; densities not known left empty (the objects hold their data, checks, files and answers about themselves); a program's own steps in its pipelines (Pipeline[SigpipeStep | Mine]); each module's docstring says what it holds, a package's what it is; the line a module per stage"
```

### Task 5b3: SI units everywhere, every quantity's name with its unit

The user, 2026-12-08: "all si units everywhere and write the units in the variables names everywhere". By survey: a unit at a name's end, a '/' written `_per_` and powers as digits (`shear_velocities_m_per_s`, `densities_kg_per_m3`, `frequencies_hz`, `depth_step_m`, `excitations_m_per_n`); degrees and dB the only units outside SI (`azimuth_degrees`, `snr_db`); coherent SI without prefixes (m, s, kg, Hz, Pa, N; no km, ms, GPa or g/cm³), the core's CPS internals too; every repo and name, the files' keys, the YAML step settings, PAC's API and front end; the user's runs renamed at Task 8.

The rule this task applies:
- A name holding a quantity ends with its unit: fields, parameters, constants (capitals: `FINE_VELOCITY_STEP_M_PER_S`), locals, files' keys and step settings. A step, a spread or a bound takes its quantity's (`depth_step_m`, `velocity_stds_m_per_s`, `min_frequency_hz`); the units: `_m`, `_s`, `_hz`, `_kg`, `_pa`, `_n`, `_m_per_s`, `_s_per_m`, `_kg_per_m3`, `_m_per_n`, `_rad_per_m`, `_rad_per_s`, `_degrees`, `_db`.
- A dimensionless quantity takes none: ratios, fractions, factors, counts, indices, modes, types and kinds, a quality factor. A stored percentage becomes a fraction.
- A name names what it holds where a unit alone would mislead: a window's `length` and `step`, counted in receivers, become `receiver_count` and `receiver_step`; a pressure head is metres of water (`pressure_heads_m`); a coordinate's `x`, `y`, `z` become `x_m`, `y_m`, `z_m`, its own name (`position`) none.
- A record's amplitudes are in its instrument's units and an image's energies or a beam's powers relative: no unit. A library's names (matplotlib's `linewidth`, obspy's `sampling_rate`) are its own.

**Files:**
- The core computes in SI: CPS's km, km/s and g/cm³ go from its insides, with `SI_PER_CPS` and every conversion at its boundary; its constants named with their units (`DC_KM_S` → `VELOCITY_STEP_M_PER_S`, 5 m/s; `FINE_DC_KM_S` → `FINE_VELOCITY_STEP_M_PER_S`, 0.2 m/s); its Python functions' keywords with theirs (`sigpipe_core.pyi`).
- sigpipe: every object's fields, every function's parameters, the constants and locals, the HDF5, JSON and YAML keys its writers write, the steps' settings.
- A profile's positions files (`receiver_positions.yaml`, `source_positions.yaml`) are written with `x_m` and `z_m`: PAC's test profiles converted here, the user's profiles at Task 8 with their runs.
- PAC (its API's models, its front end's types and uses, its presets), PACo (its workflow, its presets), synthlines (its configuration, its files, its web app), silex and upgrade-runs follow. upgrade-runs keeps reading old runs' keys as they were and writes sigpipe's.

- [ ] **Step 1: Write the failing tests:**
  - `test_every_quantity_names_its_unit` (tests/test_homogeneity.py): in `src/sigpipe`, every field, parameter and module constant typed as a number (`float`, `int`, an array, a tuple of them, or None of them) whose name holds a quantity's word (velocity, frequency, period, time, duration, delay, lag, depth, thickness, elevation, position, distance, offset, spacing, wavelength, slowness, wavenumber, density, modulus, pressure, stress, excitation, azimuth, angle, snr) ends with a unit, unless its name ends as a dimensionless one does (`_ratio`, `_fraction`, `_factor`, `_count`, `_index`, `_type`, `_kind`, `_mode`, their plurals).
  - `test_the_core_computes_in_si` (tests/core): core/src's Rust and the stub hold no `KM`, `_km`, `km/s`, `g/cm` or `SI_PER_CPS`.
- [ ] **Step 2: Run them.** Expected: FAIL, listing the names without their units and the core's km.
- [ ] **Step 3: The core in SI.** Its curves, eigenfunctions and kernels agree with the km version to 1e-12 relative on the disba reference's and the count's grounds; what is pinned on them moves by no more than the roots' tolerance, and is re-pinned with that evidence.
- [ ] **Step 4: sigpipe's names, one quantity at a time** (velocities, frequencies, lengths, times, then densities, moduli, pressures, slownesses, wavenumbers, excitations, angles and dB), its tests with them. Expected: Step 1's tests PASS.
- [ ] **Step 5: Every repo follows**, PAC's front end with its API.
- [ ] **Step 6: Run the six suites.** Expected: PASS, with pyright 0 and ruff clean in each, PAC's front end built.
- [ ] **Step 7: Commit** each repo.

```bash
git commit -m "SI units everywhere, every quantity's name with its unit: the core computing in SI (no km, km/s or g/cm³ inside), every field, parameter, constant, local, file key and step setting named with its unit (_m, _s, _hz, _m_per_s, _kg_per_m3, …; _degrees and _db the two others), a dimensionless one with none"
```

### Task 5b4: A profile's traces in any order of its receivers

The user, 2026-12-08, by survey: sreg_active_p1's last box (channels 73 to 96) was wired backwards, channel 73 at 38.4 m down to channel 96 at 29.2 m; its `receiver_positions.yaml` (installed) lists each channel's place in the records' trace order. sigpipe refuses receivers not sorted by x. A profile's receivers stay sorted by x (its windows, offsets and sections count on it); each record's traces are put in that order as it is read, so nothing after the reading knows the file's order.

**Files:**
- sigpipe:
  - `objects/acquisition/profile.py`: `Profile.trace_indices: tuple[int, ...]`, each receiver's trace (`receivers[i]` is trace `trace_indices[i]` of every record), refused unless a permutation of the traces;
  - `io/profile_folder.py`: `receiver_positions.yaml` lists the receivers in the records' trace order, in any order of x (`test_unsorted_receivers_are_refused` goes); `read_profile` sorts them by x, ties in the file's order, into `receivers` and `trace_indices`; `read_stream(folder, profile, record, acquisition) -> Stream`, the record read by `read_streams`, its traces in its receivers' order;
  - `applications/line/runner.py`, `measuring.py`: each record read by `read_stream`;
  - the README's profile folder and the SDK design's: the positions file in the records' trace order.
- PAC: `api/routers/gather.py`'s gather and spectrum read the record by `read_stream` on its profile (Task 6 then moves their views into sigpipe).
- upgrade-runs (the upgrade helper's, by message): a run's profile without `trace_indices` gets 0 to n − 1, true of every older run (its receivers were sorted by x, each trace its receiver).

**Interfaces:**
- Consumes: Task 5b3's names.
- Produces: `Profile.trace_indices`; `sigpipe.io.profile_folder.read_stream(folder: Path, profile: Profile, record: Record, acquisition: Acquisition) -> Stream`.

- [x] **Step 1: Write the failing tests:**
  - `test_a_profile_reads_its_receivers_in_any_order` (tests/io/test_profile_folder.py): two 4-trace records, the positions file listing x 0, 1, 3, 2 m: `read_profile` gives receivers at 0, 1, 2, 3 m and `trace_indices == (0, 1, 3, 2)`;
  - `test_a_record_is_read_in_its_receivers_order` (same file): each trace written holding its own index: `read_stream`'s traces hold 0, 1, 3, 2, on receivers at 0, 1, 2, 3 m;
  - `test_trace_indices_are_a_permutation_of_the_traces` (tests/objects/acquisition/test_profile.py): three receivers with `trace_indices` (0, 0, 1) or (0, 1) raise ValidationError;
  - `test_a_run_without_trace_indices_gets_its_traces_in_order` (upgrade-runs): a run.json whose profile has no `trace_indices` gets 0 to n − 1.
- [x] **Step 2: Run them.** Expected: FAIL (the positions file refused, "must be sorted by x"; `read_stream` not found; the profile's field missing).
- [x] **Step 3: The order kept at the reading;** the runner, the measures and PAC's gather on `read_stream`; upgrade-runs writing `trace_indices`.
- [x] **Step 4: sreg_active_p1 read** (a scratch script on a scratch copy, its positions files' keys in metres; nothing written in PAC's data). Expected: 96 receivers at 0.4 to 38.4 m by 0.4 m, `trace_indices` 0 to 71 then 95 down to 72, and shot 1001's (at 0.2 m) first breaks later along x over the last box as over the others.
- [x] **Step 5: Run sigpipe's, PAC's and upgrade-runs' suites.** Expected: PASS, pyright 0, ruff clean in the repos; upgrade-runs at its 100 columns, never ruff there.
- [x] **Step 6: Commit** (sigpipe, PAC; upgrade-runs is no repository)

```bash
git commit -m "A profile's traces in any order of its receivers: receiver_positions.yaml lists each trace's receiver in the records' order; the profile's receivers sorted by x, each one's trace kept (Profile.trace_indices), each record's traces put in that order as it is read (read_stream), by the line's runs and PAC's gather"
```

### Task 5b5: Only the physics the user chose: elastic grounds dry; SPECFEM2D's active shots sigpipe's one forward model

The user, 2026-12-08: "You either model elastic models dry, or you model soil models with water table that are converted to elastic models through santiludo code thats all. Do not add any kind of physics that was not in the previous code before asking me explicitly"; "we only keep things physically validated not approximations (unless we explicitly want them like the vp over vs ratio for the dispersion curve inversion)". That evening: "only keep the active modeling in both modal and specfem", then "And actually keep only specfem active / No modal", then "And the passive active gens also go away". This replaces the task's first version, which kept the modal generator on smooth grounds.

The approximations kept, each named in its module's docs as the user's choice: one Q in every layer (SPECFEM2D's standard linear solids, their velocities at 10 Hz); the drawing's water table sloping at most 1 in 4, and its soil columns' shortcuts.

**Files:**
- sigpipe:
  - `algorithms/forward/waveform/modal/` goes, with its tests and references: the modal shots, the passive records, the vehicles, the modes' excitations, a shot's truth (`ShotTruth`), `Draw.TRAFFIC` and `Draw.FIELD`.
  - `objects/grounds/velocity_model.py`, `ground.py`, `algorithms/forward/families.py`: the elastic water table goes. A soil model's water table (a PetroModel's, through the rock physics) stays.
  - `algorithms/forward/families.py`: the mode-0 check on sigpipe's dispersion forward (`mode_velocities`), on `GRID_FREQUENCIES_HZ` (1 to 120 Hz by 0.5 Hz); the five reference draws unchanged.
  - `algorithms/forward/waveform/fullwave/`:
    - a plane-strain record a line source's (`point_source` goes);
    - an axisymmetric run refused on a ground that changes along the line; its source the factor 1/(2π) for a force of 1 N (`AXISYMMETRIC_FORCE_FACTOR`, measured);
    - records at SPECFEM2D's own amplitude;
    - `FullWaveShots.quality_factor` required (`ShotContent` goes); `NO_ATTENUATION_QUALITY_FACTOR` for an elastic run;
    - a shot's parts (`Part`, `shot_parts`, `part_mesh`) go.
  - `objects/forward/wavelet.py`: the air wave's high-pass goes (`sampled()` and `wavelet_at` take none).

**Interfaces:**
- Consumes: Task 5b3's names.
- Produces, for Task 5c:
  - `FullWaveShots(quality_factor=...)`; `synthesize_shots(..., quality_factor, ...) -> list[np.ndarray]`;
  - `fullwave.runs.{Q_REFERENCE_FREQUENCY_HZ, NO_ATTENUATION_QUALITY_FACTOR, AXISYMMETRIC_FORCE_FACTOR}`;
  - `along(ground, x_m)`, `station_positions`, `run_mesh`, `fullwave.shots.{unchanged, derivative}`;
  - line grounds without `water_table_depth_m`; `Wavelet.sampled()`.

- [x] **Step 1: Write the failing tests:** `test_an_axisymmetric_run_is_refused_on_a_ground_that_changes_before_any_run`, `test_a_plane_strain_record_is_a_line_sources_with_the_runs_own_amplitude`, `test_a_force_of_1_n_is_an_axisymmetric_runs_factor_one_over_2_pi_and_a_sections_1`, `test_specfem2d_shots_damp_their_waves_by_the_quality_factor`, `test_the_grid_is_1_to_120_hz_by_half_a_hertz`, and `unchanged`'s and `derivative`'s where they now live.
- [x] **Step 2: Run them.** Expected: FAIL.
- [x] **Step 3: The code** (a helper; my review). The tests of what went go too, named in the ledger.
- [x] **Step 4: Run sigpipe's, PAC's and silex's suites.** Expected:
  - PASS, pyright 0, ruff clean;
  - `grep -rn "waveform.modal\|ShotContent\|PassiveField\|ShotTruth\|point_source\|with_water_table\|WATER_COMPRESSIONAL\|high_pass" src tests` finds nothing.
- [x] **Step 5: Commit** (sigpipe)

```bash
git commit -m "Only the physics the user chose: SPECFEM2D's active shots sigpipe's one forward model (the modal generator, the passive records, the vehicles and a shot's truth gone); elastic grounds dry (a water table a soil model's, through the rock physics); a plane-strain record a line source's, an axisymmetric run only on a ground the same all along and its force 1/(2π), records at SPECFEM2D's own amplitude, the quality factor required; the families' mode-0 check on the dispersion forward; the wavelet without the air wave's high-pass"
```

### Task 5c: A line modelled by sigpipe (`model_line`); synthlines computing nothing; synthlines and PACo on it

The user, 2026-12-08: the line modelling "belongs in sigpipe next to run_line, using the same scheduling and stopping", writing "a profile folder that read_profile and run_line read directly"; "the recipes (default grounds and settings) stay each repo's own"; "every processing I do in a repo I need to be able to do it by code in sigpipe". Since then: SPECFEM2D's active lines only (Task 5b5); the drawing in sigpipe and PACo's tests on "Stored SPECFEM2D lines" (both by survey); the ground families PACo's (the review page); a line's truth "Curves only but trigger and mute should be tuned in synthetic data", "With Q's effect" (by survey), and "All this true curve computing should be in paco also since it will only be used to tweak it". (The first version's Tasks 5c and 5d, done as one.)

**Files:**
- Create in sigpipe:
  - `applications/line/modelling.py`:
    - a synthetic line's description (synthlines' `config.LineFile`, an active SPECFEM2D line: no mode, field, traffic, generator or drawn family; its YAML read with each error said where it is): the ground, receivers, shots, record and SPECFEM2D's settings required, tuning defaults kept;
    - what the line drew and applied (each shot's position, time and trigger error, the bad traces), stated and never computed;
    - `model_line(description, workers, on_progress=None, stop=None) -> ModeledLine`: its shots on `running/scheduling.py`, stopped by `sigpipe.running.tasks.Stopped`;
    - `write_line(line, folder) -> None`: the profile folder `read_profile` reads, its description and what it drew beside it, and one function reading those back.
  - What computes, by its data: the shots' positions and times and the trigger errors → `algorithms/acquisition/`.
  - synthlines' `app/shapes.py`: the drawn section (`Shapes`, its regions and curves) → `objects/grounds/drawing.py`; its painting onto a grid → `algorithms/grounds/drawing.py`; its water table the soils' only (an elastic region dry, a water table with no soil region refused).
  - synthlines' `app/meshes.py`'s checks (`Check`, `shot_meshes`, `grid_check`, `mesh_checks`) → `algorithms/forward/waveform/fullwave/checks.py`.
  - What synthlines' server computes for its pages (the drawn grid's picture, the wavelet's plot, the gather shown) → `figures/` by domain. The gather shown is one function for every program; PAC's gather route takes it at Task 6.
- Delete in sigpipe: `algorithms/forward/families.py` and its test (PACo's).
- sigpipe's slow physics test runs SPECFEM2D elastic and compares the image's ridge with the elastic dispersion forward, its bar from what it measures.
- Move synthlines' tests, their assertions kept: `test_config.py`, `test_lines.py`, `test_lines_fullwave.py` and `test_run.py` → `tests/applications/line/test_modelling*.py`; `tests/app/test_shapes.py` and `test_meshes.py` → beside the modules they test. A test of what went (modal, passive or passive-active lines, vehicles, surface windows, the paths' lattice, the truth) goes, named.
- synthlines: `config.py` becomes its recipes; its server and CLI call `model_line`, `write_line` and sigpipe's figures; `lines.py`, `dataio/` and what computes in `app/` go; its sources import neither numpy, scipy, obspy nor PIL; its web app loses the generator, the mode, the passive field, the traffic, the drawn family and the water table's Vp, and takes the API's names.
- PACo:
  - `synthetic/families.py` and its test, from Task 5b5's commit as they are;
  - `synthetic/truth.py`: a line's truth from its description: the ground's column under each receiver and halfway between, each mode's curve there by sigpipe's dispersion forward, with Q's effect to first order in 1/Q (the modal generator's formula, as it was) at `Q_REFERENCE_FREQUENCY_HZ`; written beside the line, read back by its `load_truth`;
  - its library draws active SPECFEM2D descriptions, elastic and dry, and its scores take the truth's curves;
  - its tests read a few small stored lines (`tests/lines/active/`, made once by `scripts/test_lines.py`) and model none; the passive and passive-active test lines go;
  - PACo imports synthlines nowhere, and its `pyproject.toml` drops it.

**Interfaces:**
- Consumes: Task 5b's `sigpipe.applications.line` and `sigpipe.running`; Task 5b5's SPECFEM2D shots.
- Produces:
  - `sigpipe.applications.line.modelling.{LineDescription, model_line, write_line}`, what the line drew (`DrawnLine`) and its reader (`read_line_files`) (names settled from synthlines' own, a ruling each). From the review:
    - the line's Q is one fact: `quality_factor` at the description's top, required, None for elastic (`Specfem2D.attenuation` gone);
    - `Specfem2D.geometry` and `source_type` are required;
    - a line's folder holds its ground's file (`ground.hdf5`, `ground.json`);
    - `LineNoise.snr_db` is None (no white noise) unless given;
  - `sigpipe.objects.grounds.drawing.Shapes`, `sigpipe.algorithms.grounds.drawing`, `sigpipe.algorithms.forward.waveform.fullwave.checks` (`drawing_checks`: a drawing's checks in one call);
  - `paco.synthetic.truth` (its `load_truth`) and `paco.synthetic.families`.

- [x] **Step 1: Move the tests first** (onto sigpipe's imports), and add:
  - `test_a_modelled_line_is_a_profile_run_line_processes`: a two-shot line on SPECFEM2D's fake programs, written by `write_line`, read by `read_profile` and run by `run_line` in active mode; one window imaged;
  - a slow one on SPECFEM2D itself: a small elastic line's mode-0 ridge at one midpoint against the column's curve;
  - `test_synthlines_computes_nothing`: no module of `src/synthlines` imports numpy, scipy, obspy or PIL.
- [x] **Step 2: Run them.** Expected: FAIL (`ModuleNotFoundError`; synthlines importing numpy).
- [x] **Step 3: Move the code; synthlines and PACo onto it** (helpers; my review).
- [x] **Step 4: Run sigpipe's, synthlines' and PACo's suites, and synthlines' web build, lint and vitest.** Expected:
  - PASS, with as many moved tests as before, less those named;
  - `grep -rn "synthlines" PACo/src PACo/tests PACo/scripts PACo/pyproject.toml` finds nothing.
- [x] **Step 5: Commit** (sigpipe, synthlines, PACo)

```bash
git commit -m "A line modelled by sigpipe (model_line, write_line): its description and what it drew sigpipe's objects, its SPECFEM2D shots on the line runner's scheduling and stopping, its folder a profile run_line reads; a drawn section painted, a shot's meshes checked and the pages' figures made by sigpipe; synthlines keeps its GUI and recipes, computing nothing; PACo models its lines with sigpipe and computes their truth"
```

### Task 5e: SPECFEM2D's mesh following every boundary (Gmsh)

The user, 2026-12-08, by survey ("Exact, new mesher"): SPECFEM2D's runs are exact, their mesh following every boundary of the ground, faults and cliffs included. Today's mesher (`fullwave/mesh.py`) has three shortcuts:
- a fault, or a boundary steeper than 45°, becomes a 45° ramp;
- the surface is gentled to 45°;
- a jump of Vp alone may lie inside an element.

**Files:**
- sigpipe:
  - `algorithms/forward/waveform/fullwave/mesh.py`:
    - the ground's boundaries as curves: its layers' interfaces, faults, channels, a drawing's regions, the surface;
    - a mesh of quadrilaterals on them by Gmsh (the `gmsh` package, in a `fullwave` extra), each element inside one region;
    - each element's size set by the slowest S wave in it, at the points per wavelength the checks hold;
    - written as SPECFEM2D's external mesh: elements, nodes, materials, free surface, absorbing edges and, axisymmetric, the axis;
    - the shortcuts above go, and `section_mesh` and `side_mesh` keep their signatures.
  - `fullwave/checks.py` (Task 5c): the checks on the new mesh (points per wavelength, the elements' shapes).
  - `pyproject.toml`: the `fullwave` extra.

**Interfaces:**
- Consumes: Task 5b5's full-wave runs; Task 5c's checks.
- Produces: `section_mesh` and `side_mesh`, their meshes Gmsh's.

- [x] **Step 1: Write the failing tests:**
  - `test_every_element_lies_in_one_region`: on a fault, a channel, a drawing with a circle and a surface with a cliff, the ground at each element's GLL points is one region's;
  - `test_the_mesh_s_top_is_the_ground_s_surface`: the free surface's nodes lie on the ground's surface, within 1e-6 m, a cliff included;
  - `test_a_fault_shot_runs_on_the_new_mesh` (SPECFEM2D, where installed): no blow-up; on the fault's 1D side, mode 0's phase velocities from its image match the column's curve.
- [x] **Step 2: Run them.** Expected: FAIL (the 45° ramps).
- [x] **Step 3: The mesher.**
- [x] **Step 4: Run sigpipe's suite, with SPECFEM2D where installed.** Expected: PASS, pyright 0, ruff clean.
- [x] **Step 5: Commit** (sigpipe)

```bash
git commit -m "SPECFEM2D's mesh following every boundary of the ground (Gmsh, the fullwave extra): faults, channels, a drawing's regions and the surface as they are, each element in one region, written as SPECFEM2D's external mesh; the 45° ramps and the gentled surface gone"
```

### Task 6: PAC on sigpipe's objects, computing nothing

**Files:**
- Modify in PAC:
  - `api/routers/{dispersion_images,inversion,petro_inversion,gather,quality,windows}.py`. A response model that copies a sigpipe object's fields goes, and the route returns the object (`DispersionCurveOut`, `DispersionImageOut`, `PseudoSectionOut`, `VelocitySectionOut`, `SectionWindowOut`, `PseudoSectionComparisonOut`, `PetroSectionOut`, `ContinuousSectionOut`). A model that gathers PAC's own answer (a count, a card, a session) stays;
  - `io/**`: what computes goes to sigpipe.
- Move to sigpipe:
  - the gather and its spectrum read with `read_streams`, then `gather_view` and `trace_spectra`;
  - a curve's wavelengths become `DispersionCurve.wavelengths`;
  - a column's top depths become `VelocityModel.top_depths`;
  - a profile thinned for display becomes `figures/grounds.thinned_profile`.
- The soil sections' shear moduli in SI: `RockPhysicsGrid` holds Pa (`rock_physics_grid` by its quantity, no scale); the figures and PAC's petro panel show GPa (before Task 8, so the runs are converted once).
- Request models refuse unknown fields (`extra="forbid"`, the plan-3 deferral).
- `_labels` reads `min_frequency` from what was said, never a default of 0.
- The front end: its types are sigpipe's objects' fields. The short locals (`nf`, `nv`, `t0`, `t1`) are named in full.

- [x] **Step 1: Write the failing tests**

```python
def test_the_image_answer_is_sigpipes_image(client, run_with_image):
    DispersionImage.model_validate(client.get(f"/dispersion-images/{run_with_image}/xmid_5.00").json())

def test_a_request_with_an_unknown_field_is_refused(client):
    assert client.post("/config", json={..., "unknown": 1}).status_code == 422

def test_pac_neither_reads_records_nor_computes():
    sources = [path.read_text() for path in Path("src/masw").rglob("*.py")]
    assert not any(re.search(r"^\s*(import|from) (numpy|obspy|scipy)\b", s, re.M) for s in sources)
```

- [x] **Step 2: Run them to verify they fail.**
- [x] **Step 3: Move the computing into sigpipe; return its objects; follow in the front end (helper, then my review)**
- [x] **Step 4: Run PAC's tests, its build and vitest, and sigpipe's tests of the new properties and `gather_view`.** Expected: PASS.
- [x] **Step 5: Commit** (sigpipe, then PAC)

```bash
git commit -m "PAC's API answers with sigpipe's objects (its Out copies gone) and computes nothing: records and spectra read through sigpipe, a gather viewed by sigpipe, a curve's wavelengths and a column's depths the objects' own; requests refuse unknown fields"
```

### Task 7: PAC's petro page imports a site's own Silex model

**Files:**
- sigpipe:
  - `algorithms/inversion/petro/silex.py`: `check_silex_model(folder) -> SilexCard` reads its card, vocabulary and network, and says what is missing or wrong;
  - the petro inversion (`pipelines/line/petro.py`, `InversionSilex`) takes a model's folder. `bundled_silex_model_dir(name)` gives a bundled model's folder.
- PAC:
  - `POST /petro/models` takes a model's folder as a zip. It is checked by sigpipe and copied into `data/silex_models/<name>/`; a name already taken, bundled or imported, is refused;
  - `GET /petro/models` lists the bundled and the imported models, each with its card;
  - the petro page gets an "Import a model" button beside the model's choice. A run names the model it was inverted with.

- [x] **Step 1: Write the failing tests**

```python
def test_a_model_without_its_network_is_refused_saying_so(tmp_path, silex_model_folder):
    (silex_model_folder / "model.keras").unlink()
    with pytest.raises(ValueError, match="model.keras"):
        check_silex_model(silex_model_folder)


def test_an_imported_model_is_listed_beside_the_bundled_ones(client, silex_model_zip): ...
def test_a_model_named_as_a_bundled_one_is_refused(
    client, silex_model_zip_named_as_bundled
): ...  # 409
```

- [x] **Step 2: Run them to verify they fail.**
- [x] **Step 3: Implement the check, the folder-taking inversion, the two routes and the button**
- [x] **Step 4: Run PAC's and sigpipe's tests and PAC's build.** Expected: PASS.
- [x] **Step 5: Commit** (sigpipe, then PAC)

```bash
git commit -m "A site's own Silex model imported on the petro page: sigpipe checks it (check_silex_model) and inverts on a model's folder; PAC copies it into its data and lists it beside the bundled ones"
```

### Task 8: The same numbers and times on P2; your runs converted in place

**Files:**
- `~/tmp/p3/make.sh`, `pac.py`: the processing requests as a `LineProcessing`.
- `~/tmp/p3/explained_4.py`: each difference explained by its cause.
- upgrade-runs: plan 4's conversions (Tasks 2 and 4), and its README.
- upgrade-runs: the curves a person picked before PAC kept its records, recorded as changed by hand (the user, 2026-12-08, by survey: "Yes, mark them mine").
  - On your P2 runs these are 12: 6 of mode 0 in `active_p2/20261130-211201-3e6e`, 6 of mode 1 in `passive_p2/20261130-213242-5f11` and `-213942-eb59`.
  - The rule: no change by hand recorded, and no automatic pick known (none recorded, no older agent's pick in the run's QC log).
  - Each is written into its window's `picks_edited.json` at the curves file's time, so PAC counts it the person's (`masw.bookkeeping.origin`).

- [ ] **Step 1: Make the after-4 phase** from `~/tmp/p3/source`, converted by the script first, as plan 3 did.
- [ ] **Step 2: Compare with `after-3`.**
  - Curves, images, models, sections and soil models are equal by value.
  - The differences explained:
    - `run.json`'s `processing`;
    - `TraceSpectra` for the `.npz`;
    - the figures' bytes;
    - the products' times;
    - the outcomes' durations;
    - PAC's API answers: their new shape, each view answering on every converted run;
    - PACo's seconds.
  - Times within 5 %.
  - Run: `python ~/tmp/p3/explained_4.py`. Expected: "every difference explained", exit 0.
- [ ] **Step 3: Convert the user's runs once, in place**:
  - `cp -a --reflink=always PAC/data/output PAC/data/output-before-plan4`;
  - the script on `PAC/data/output` with `--no-measure` (never Measure the user's runs);
  - every run loads (`PAC/scripts/load_runs.py`).

  The copy stays until the user deletes it.
- [ ] **Step 4: Ledger the rulings this check needed.**

### Task 9: Records and final review

- [ ] sigpipe's README: the three layers, `sigpipe.pipelines` (the steps, `Pipeline`, the presets, the figures, the line runner). PAC's `REPOS.md`, `TASKS.md`, `PARAMETERS.md` (each method's settings by its step) and `GATES.md`.
- [ ] The six suites, pyright and ruff (`bash $J/suites-gate.sh sigpipe PAC PACo synthlines silex`, PAC's front end and upgrade-runs' tests). Expected: "GATE: every suite passed".
- [ ] Final review: a self-review against the Review Focus, its fixes by TDD, the minors deferred. A fresh reviewer is offered with its cost.
