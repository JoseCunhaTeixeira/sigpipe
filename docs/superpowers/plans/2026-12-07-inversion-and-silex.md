# Plan 1d: inversion and Silex, their objects and their files

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans (the user's standing choice: inline, no subagents). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The seismic inversion's settings and result, and Silex's card, vocabulary, training settings and network, become sigpipe's objects, named in full, each with one way to save and load it. A window's inversion is one HDF5 file. Every repo uses them, and the script for people converts the runs' and the Silex models' files.

**Architecture:**
- `sigpipe/objects/inversion.py` (new) holds the seismic inversion's objects:
  - the prior: `LayerPrior`; `Prior`, the base of `FreeLayers` and `FixedLayers`; `AnyPrior`, either one, read back as its own kind by its `layering`;
  - `Sampling`;
  - the result: `KeptModels`, `DispersionSpread`, `ShearVelocitySpread` and `InversionResult`, the last written as HDF5 by `Model`.
  - `base/inversion.py` and `algorithms/inversion/seismic/{parameters,priors}.py` go.
- `sigpipe/objects/silex.py` (new) holds `GenerationConfig`, `SilexCard` and `Vocab`, which need no keras. `SilexModel`, the network with its card and vocabulary, stays beside its algorithm in `algorithms/inversion/petro/silex.py` (the `silex` extra), so that `sigpipe.objects` never imports keras.
- A window's inversion is one file, `SeismicInversion_Result_0000.hdf5`:
  - its report keeps its name, and its chains their file;
  - its figures are drawn from it;
  - the seven kinds of file it replaces go: the parameters, the samples, the log, the five models, their five curves and the two spreads.
- The script for people (`code/upgrade-runs/`) converts a run's inversions and a Silex model's folder.

**Tech Stack:** Python 3.14, pydantic 2, numpy, h5py, keras 3 on torch, pytest; PAC's frontend in React and TypeScript.

**Spec:** `sigpipe/docs/superpowers/specs/2026-12-05-sigpipe-sdk-design.md`. This plan covers:
- Order item 1's fourth domain ("Objects and files, by domain: …; inversion and Silex; …");
- the objects table's seismic and petro inversion rows, Names and Files;
- 2a's "the inversion's saved settings and results (their files) named with 1d".

## Global Constraints

- From the spec:
  - "Each object is clear: plainly named fields in SI units (s, Hz, m, m/s, kg/m³, Pa), numbers in read-only numpy arrays, and one way to save and load it."
  - "Objects of large arrays (`Stream`, `DispersionImage`, grids, `InversionResult`) are written as HDF5: the arrays as datasets, the rest as the object's JSON." "No CSV, GPDC or other text form of an object."
  - The objects table:
    - seismic inversion:
      - "`FreeLayers`, `FixedLayers` (of `LayerPrior`) | the prior: layers the data choose, or given | `VsLayer` with `ThicknessLayer`, `InversionParameters`, `SavedInversionParameters`";
      - "`Sampling` | iterations, burn-in, chains";
      - "`InversionResult` | its models (best, median, ensemble, smoothed), the kept models, misfits, predicted curves, the chains' diagnostics".
    - petro inversion: "`GenerationConfig`, `SilexCard`, `Vocab`, `SilexModel` | how the training data were made (its under layers a `VelocityModel`, its `RockPhysics`); the card; the vocabulary; the trained network | silex's `GenerationConfig`, `RockPhysicsConstants`, vocab classes; the card's GPDC text".
  - Names:
    - "every name in full, an array in the plural with its quantity, a single value in the singular, … a bound `min_<quantity>` and `max_<quantity>`, a count `<thing>_count`";
    - "`vs_min`, `depth_max`…" become "`min_shear_velocity`, `max_depth`…";
    - "`dz`" becomes "`depth_step`"; "`n_freqs`" becomes "`frequency_count`";
    - "`fmin`, `vmin`" become "`min_frequency`, `min_velocity`";
    - "a soil's `n`, `frac`" become "`coordination_number(s)`, `non_slipping_fraction(s)`".
  - "silex, the training tool: the dataset from sigpipe's `GenerationConfig`, rock physics and forward; the network, its training and evaluation; the card it writes is sigpipe's `SilexCard`."
  - Defaults:
    - "no default says what the data or the ground are";
    - the inversion's Vp/Vs is 1.77 by choice, warned above 2.25 (the user, 2026-12-06).
  - Floats: float64 for every value here, none being sampled in time or on a grid.
  - Anti-goals:
    - "Any copy of a sigpipe object in a repo, any conversion between a repo's object and sigpipe's, any second form of an object";
    - "An adapter that keeps an old file form loading."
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
  - Commits are local, without a Co-Authored-By line; silex and synthlines on their main.
- The user's runs:
  - `PAC/data/output` is written by Task 4's conversion alone, after its copy (`PAC/data/output-before-plan1d`).
  - No `measure_run` on them: Measure is the user's decision.

## Decisions (mine, within the spec; each a ruling in the ledger when taken)

1. **The prior** (`objects/inversion.py`):
   - `LayerPrior(min_shear_velocity=100.0, max_shear_velocity=1_000.0, fixed_shear_velocity=None, min_thickness=1.0, max_thickness=10.0, fixed_thickness=None)`, in m/s and m:
     - a layer of the fixed layering; the half-space's thickness bounds are None;
     - a fixed value is not sampled, and its bounds are not read.
   - `Prior(max_shear_velocity_drop=0.2, compressional_to_shear_ratio=1.77)`: what both layerings share. Its properties are `min_shear_velocity_ratio` (1 minus the drop) and `bottom` (the models' bottom, m).
   - `FreeLayers(Prior)`: `layering: Literal["free"]`; `min_shear_velocity`, `max_shear_velocity`, `min_depth` and `max_depth`, each None to be found from the curves (`resolved(frequencies, velocities)`); `max_layer_count=8`.
   - `FixedLayers(Prior)`:
     - `layering: Literal["fixed"]` and `layers`, top down with the half-space last;
     - by default a layer and a half-space up to 2_000 m/s, PAC's starting values, so `priors.py`'s `PriorRules` goes;
     - `fixed_values()`, keyed `vs1`, `thick1`… (the measures' keys, Decision 7).
   - `type AnyPrior = Annotated[FreeLayers | FixedLayers, Field(discriminator="layering")]`.
   - `Sampling(iteration_count=200_000, burn_in_count=50_000, chain_count=5)`:
     - the burn-in is a quarter of the iterations when only they are given;
     - two chains at least: every saved run has three.
   - `SAVE_EVERY` (150) and `HIGHEST_CHECKED_COMPRESSIONAL_TO_SHEAR_RATIO` (2.25) sit beside them.
   - Gone:
     - `VsLayer`, `ThicknessLayer`, `InversionParameters` and `SavedInversionParameters`;
     - the perturbation stds, which nothing reads;
     - the keys of older runs (`tune_steps`, a layering read from its layers), which the script converts.
2. **The samplers take them:**
   - `inversion_mcmc(dispersion_curves, position, *, prior: AnyPrior = FreeLayers(), sampling: Sampling = Sampling(), depth_step=0.01, chain_jobs=1, seed=None)`.
   - Its parts before they run, `Sampling` today, become `InversionParts`, made by `inversion_parts` (was `inversion_sampling`).
   - A window's, `WindowSampling` and `window_sampling`, become `WindowParts` and `window_parts`.
   - A step's parameters reach its method as given (`base/methods.py`): a pipeline gives the prior and the sampling as objects. Plan 4's typed steps read them from files.
3. **The result** (`objects/inversion.py`), every value the chains made and the models it gives:
   - `KeptModels(interface_depths, shear_velocities, noise_factors, misfits, chain_count)`:
     - it replaces `LayeredSamples`, the samples' noise and the misfits;
     - its methods are `layer_counts`, `model(index)`, `at(depths)` and `per_chain(values)`;
     - the named samples (`vs1`…, `thick1`…, `layers`, `noise`) are read from it by `sampled_values(kept_models, prior)` in `algorithms/inversion/measuring.py`.
   - `DispersionSpread`, from `dataio/inversion/files.py`, and `ShearVelocitySpread`, from `algorithms/inversion/measuring.py`, as they are.
   - `type ModelName` and `MODEL_NAMES`, from `line.py` and `forward.py`.
   - `InversionResult(observed_curves, prior, sampling, best, smooth_best, median, smooth_median, ensemble, predicted_curves, kept_models, dispersion_spreads, shear_velocity_spread, acceptance_rates, move_acceptance_rates, exchange_rate, steps)`, `HDF5 = True`:
     - `observed_curves`: the curves inverted, as given, one of each kind and mode;
     - `prior`: as the chains ran, the free layering's bounds found;
     - `predicted_curves`: each model's curves at the observed frequencies, by `ModelName`; empty where none of its modes exists;
     - `dispersion_spreads` (one per observed curve) and `shear_velocity_spread`: the kept models' 10th, 50th and 90th percentiles.
   - Gone:
     - `n_layers`: it is the median's `layer_count`;
     - `samples`: in `KeptModels`;
     - the kept models' predicted velocities: their spreads are saved;
     - `log`: its settings and diagnostics are fields;
     - `tuning`: no saved run holds any;
     - `parameters`: typed now.
   - `inversion_result` makes all of it, the models' curves and both spreads included. `forward_model_all` moves into it from `dataio/inversion/forward.py`, which goes with `saving.py`.
4. **A window's files** (`dataio/inversion/files.py`):
   - `RESULT_FILE = "SeismicInversion_Result_0000.hdf5"` and `load_result(folder) -> InversionResult | None`. Its report is `SeismicInversion_Report_0000.json` as before (`report_path`).
   - Its chains (`CHAINS_FILE`) stay, current with the result:
     - `ChainTraces(parameter, sample_step, values)`;
     - `Marginal(parameter, min_value, max_value, counts)`.
   - Gone: `SAMPLES_FILE`, `PARAMETERS_FILE`, `LOG_FILE`, `MODEL_STEM`, `model_path`, `predicted_path`, `DISPERSION_SPREAD_FILE`, `SHEAR_VELOCITY_SPREAD_FILE`, `WindowParameters`, and their savers and loaders.
   - `finish_window` saves the result, then its report, chains and figures from it.
   - These read the result: the measures, the figures, the line's sections and comparisons, the run's measuring, PAC's views and history, and PACo's script.
5. **Silex** (`objects/silex.py`):
   - `GenerationConfig(model_count, soils, max_layer_count, layer_count_weights, min_thickness, thickness_step, max_depth, min_water_table_depth, max_water_table_depth, water_table_depth_step, coordination_numbers, non_slipping_fraction, depth_step, min_depth_step, substratum, min_frequency, max_frequency, frequency_step, rock_physics)`:
     - silex's settings, named in full;
     - its soils are `SoilType`s, its under layers a `VelocityModel` (`substratum`), its rock physics sigpipe's `RockPhysics`;
     - `model_count` is required; the rest keep silex's defaults.
   - `SilexCard(name, min_frequency, max_frequency, frequency_step, frequency_count, min_velocity, max_velocity, token_count, generation)`:
     - its fields are the training band, the velocities trained on, the output's tokens at most, and how its data were made;
     - its properties are `frequencies`, `band_needed` and `velocities_allowed`.
   - `Vocab(words, forbidden_indices)`:
     - a word's index is its place;
     - at each step of the output, the indices it may not take;
     - its property `indices` gives each word's index.
   - `SilexModel(network, card, vocab)`:
     - `load(folder)` and `save(folder)` read and write a folder of `network.keras`, `card.json` and `vocab.json`;
     - `predict(curve, position)`.
   - Gone:
     - sigpipe's `load_silex_card`, `text_column`, `silex_rock_physics` and `SILEX_PRESSURES`;
     - silex's `CheckpointParams`, `VocabData`, `VocabParams`, `RockPhysicsConstants`, `save_checkpoint`, `load_checkpoint`, `GenerationConfig.from_dict` and santiludo's dispersion options.
     - silex builds a `Vocab` from a `GenerationConfig` (`build_vocab(config)`) and saves and loads a `SilexModel`.
6. **The script for people converts:**
   - each window's inversion into its result:
     - its old files are its parameters, samples, log, five models, their curves and its two spreads;
     - the result is saved with the samples' time, so that its report, its chains and the line's products that were current before stay current.
     - Each part converted:
       - the free layering's bounds, and the fixed layering's `vs_layers` with `thickness_layers` (the half-space without thickness), into the prior;
       - the effort into the sampling;
       - the samples' layers into the kept models, or, in older runs, their `vs1`…, `thick1`…, with the noise factors and misfits;
       - a model's missing curves into none;
       - a missing spread, or one with an older header: the dispersion spread becomes none, and the shear velocity spread is made from the kept models (`shear_velocity_spread`, the figure's fallback before);
       - the acceptance read from the log when the parameters hold none.
   - each window's history: an inversion's inputs' `parameters` into its `prior` and `sampling`.
   - a Silex model's folder: its params into a card, its vocabulary into a `Vocab`, its network renamed. The script converts sigpipe's bundled model and silex's own, and both are committed.
7. **What waits for plan 1e:**
   - the measures' objects (`InversionMeasures`, `ModelReport`) and their keys:
     - the chains' series (`vs1`, `thick1`, `layers`, `noise`, `vs@2.5m`);
     - the moves' names (sigpipe-core's `vs` and `noise`);
     - the steps' keys.
   - The measuring functions take the new objects and keep their outputs. Renaming the moves rebuilds the core, once, together with the keys.
8. **PAC and PACo:**
   - PAC's API:
     - `InversionRunConfig(folder, positions, modes, prior: AnyPrior, sampling: Sampling, n_workers)`;
     - the defaults: `InversionDefaultsOut(free_layers, fixed_layers, sampling, layer, highest_checked_compressional_to_shear_ratio)`, each one sigpipe's default.
   - PAC's frontend:
     - the types;
     - `layers.ts` on one list of `LayerPrior`s, the half-space last without thickness;
     - `LayerTable`;
     - `InversionPage`, which keeps a prior per layering and carries the drop and the ratio across the toggle. Its stored values go under a new key, and the old key's values are left unread.
   - PAC's views read the result: the inversion's card, settings and chains, its models and spreads, the history and the changes.
   - PACo:
     - `scripts/load_runs.py` reads the result;
     - `tests/test_presets.py` explains `Sampling`'s errors.

## Review Focus

1. A fixed layering whose half-space is given a thickness, or with a layer above it given none: refused, naming the half-space or the layer by its place. Test in Task 1.
2. A request to PAC's API naming the old fields (`n_iterations`, `vs_layers`): a 422 naming the field unknown, not a run with the defaults. Test in Task 1.
3. A result of the fixed layering, with a model that holds none of the observed modes (its predicted curves empty), saved and loaded: equal, its prior still a `FixedLayers`. Test in Task 2.
4. An old window without its dispersion spread, with its shear velocity spread in an older header and one model's curves missing: converted, the spread made, the model's curves none, its report still current. Test in Task 2.
5. A curve outside a card's band, or with velocities outside the card's: refused, the message naming the card's range in Hz and m/s, as before. Test in Task 3.

---

### Before Task 1: the baseline

- [ ] `~/tmp/p3/after-1c` is 1d's baseline, since plan 1c's last commits (its inputs hashed by name, its README) changed no number. Ledger it as a ruling.

### Task 1: The prior and the sampling

**Files:**
- Create: `sigpipe/src/sigpipe/objects/inversion.py`, `sigpipe/tests/objects/test_inversion.py`
- Delete: `sigpipe/src/sigpipe/algorithms/inversion/seismic/{parameters,priors}.py`, `sigpipe/tests/algorithms/test_inversion_priors.py`
- Modify:
  - sigpipe: `algorithms/inversion/{seismic/mcmc.py,measuring.py}`, `algorithms/quality/model.py`, `dataio/inversion/{files,window,measuring}.py` and their tests;
  - PAC: `src/masw/{models/inversion.py,api/routers/inversion.py,io/inversion.py,io/changes.py,io/quality/inversion.py,runners/inversion.py}`, `frontend/src/{InversionPage.tsx,components/LayerTable.tsx,components/layers.ts,components/viz/types.ts}`, `tests/{test_inversion_parameters.py,test_api.py,test_quality.py}`;
  - PACo: `tests/test_presets.py`;
  - the script for people: `upgrade-runs/{upgrade_runs.py,test_upgrade_runs.py,README.md}`.

**Interfaces:**
- Produces:
  - in `sigpipe.objects.inversion`: `LayerPrior`, `Prior`, `FreeLayers`, `FixedLayers`, `AnyPrior`, `Sampling`, `SAVE_EVERY`, `HIGHEST_CHECKED_COMPRESSIONAL_TO_SHEAR_RATIO`;
  - `inversion_mcmc(dispersion_curves, position, *, prior, sampling, depth_step, chain_jobs, seed)`, `inversion_parts(...) -> InversionParts`, `inversion_result(parts, ran)`;
  - `window_parts(folder, prior, sampling, modes, seed) -> WindowParts`, `finish_window(window, ran, output_folder)`, `invert_window(folder, prior, sampling, modes, chain_jobs, output_folder, seed)`.
- The window's parameters file holds `prior` and `sampling` until Task 2 folds it into the result.

- [ ] **Step 1: Write the failing tests:**
  - `tests/objects/test_inversion.py`:
    - `test_a_fixed_layering_ends_with_its_half_space`: `FixedLayers(layers=(LayerPrior(), LayerPrior()))` raises `ValidationError` matching "half-space"; a layer above it with `min_thickness=None` raises matching "layer 1".
    - `test_a_prior_is_read_back_as_its_kind`: `TypeAdapter(AnyPrior).validate_json(FixedLayers().model_dump_json())` is a `FixedLayers` equal to it; the same for `FreeLayers(max_depth=12.0)`.
    - `test_the_burn_in_is_a_quarter_unless_given`: `Sampling(iteration_count=2_000).burn_in_count == 500`; `Sampling(chain_count=1)` raises; `Sampling(iteration_count=1_000, burn_in_count=900)` raises matching "150".
    - `test_free_layers_found_from_the_picks`: from frequencies `[10, 40]` Hz and velocities `[400, 200]` m/s, `resolved` gives shear velocities 100 to 1_200 m/s and depths 1.67 to 20.0 m.
    - `test_nothing_left_to_sample_is_refused`: a `FixedLayers` whose every shear velocity and thickness is fixed raises matching "nothing is left to sample".
  - PAC's `tests/test_inversion_parameters.py`:
    - a posted run with `prior: {"layering": "fixed", "layers": [...]}` and a `sampling` validates;
    - one naming `n_iterations` is a 422 naming it (Review Focus 2).
  - The script's test: an old window's parameters converted, the fixed layers zipped, the half-space's thickness none, `vs_perturb_std` dropped.
- [ ] **Step 2: Run them.** `cd sigpipe && .venv/bin/python -m pytest tests/objects/test_inversion.py -q --no-cov`, then PAC's and the script's. Expected: FAIL (no `sigpipe.objects.inversion`).
- [ ] **Step 3: sigpipe, then PAC and PACo.**
  - sigpipe: the module, the samplers (Decision 2), the measuring functions and `model_depth` on `AnyPrior`, and the window's parameters file.
  - PAC: its API, its frontend and its views.
  - Expected: `grep -rnE "InversionParameters|SavedInversionParameters|VsLayer\b|ThicknessLayer|PriorRules|n_burnin_iterations|max_vs_drop|inversion_sampling|WindowSampling|window_sampling"` over the repos' code lists nothing but the script for people's old names.
- [ ] **Step 4: The script for people.** `_prior_from_before(parameters: dict) -> FreeLayers | FixedLayers` and `_sampling_from_before(parameters: dict) -> Sampling`; each window's parameters file and history converted in place.
- [ ] **Step 5: Commit each repo, then the gate through `task-done`.** Commit message: "The seismic inversion's prior and sampling named in full, sigpipe's objects: FreeLayers and FixedLayers (of LayerPrior, the half-space last without thickness) on Prior's Vs drop and Vp/Vs, read back as their kind by their layering; Sampling's iterations, burn-in and chains; InversionParameters, VsLayer, ThicknessLayer and the priors' rules gone". Expected: every suite passed.

### Task 2: The result in one HDF5 file

**Files:**
- Modify: `sigpipe/src/sigpipe/objects/inversion.py`, `sigpipe/tests/objects/test_inversion.py`
- Delete: `sigpipe/src/sigpipe/base/inversion.py`, `sigpipe/src/sigpipe/dataio/inversion/{forward,saving}.py`
- Modify:
  - sigpipe: `algorithms/inversion/{seismic/mcmc.py,measuring.py}`, `dataio/inversion/{files,window,measuring,line,summary,plotting}.py`, `dataio/registry.py`, `runs/measuring.py`, `transformers/invert.py`, and their tests (`tests/dataio/test_old_runs_load.py` among them);
  - PAC: `src/masw/io/{quality/inversion.py,history.py,changes.py}` and its views' tests;
  - PACo: `scripts/load_runs.py`;
  - the script for people.

**Interfaces:**
- Consumes: Task 1's prior and sampling.
- Produces:
  - in `sigpipe.objects.inversion`: `KeptModels`, `DispersionSpread`, `ShearVelocitySpread`, `ModelName`, `MODEL_NAMES`, `InversionResult`;
  - in `sigpipe.dataio.inversion.files`: `RESULT_FILE`, `load_result(folder) -> InversionResult | None`;
  - `sampled_values(kept_models: KeptModels, prior: AnyPrior) -> dict[str, np.ndarray]`.

- [ ] **Step 1: Write the failing tests:**
  - `tests/objects/test_inversion.py`:
    - `test_a_result_is_read_back_as_saved`: a small result saved to `tmp_path / RESULT_FILE` and loaded is equal to it, every array read-only, its prior a `FixedLayers` (Review Focus 3). The result has two observed curves of two kinds, a `FixedLayers` prior, and `predicted_curves["best"]` empty.
    - `test_kept_models_by_depth_and_chain`: `LayeredSamples`' tests, moved.
  - `tests/algorithms/test_inversion_mcmc.py`: a seeded run's result holds the five models' curves at the observed frequencies. Its spreads equal what the CSV writer gave before on the same seed.
  - `tests/runs/test_line.py` and the window's tests:
    - after `invert_window`, the folder holds `RESULT_FILE`, the report, the chains and the four figures;
    - it holds no `SeismicInversion_Model_*`, `*_DispersionCurves_*`, `*.csv`, `*.npz`, `*.log` or `*_Parameters_*` file.
  - The script's test (Review Focus 4).
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: sigpipe, then PAC and PACo.** Expected: `grep -rnE "LayeredSamples|SAMPLES_FILE|PARAMETERS_FILE|LOG_FILE|MODEL_STEM|model_path|predicted_path|DISPERSION_SPREAD_FILE|SHEAR_VELOCITY_SPREAD_FILE|WindowParameters|load_samples|load_misfits|load_profiles|load_parameters|save_inversion_result|forward_model_all|result\.predicted_velocities|result\.log"` lists nothing but the script's old names.
- [ ] **Step 4: The script for people.** Decision 6's first item, `_result_from_before(window: Path) -> InversionResult`. A converted window keeps no old file.
- [ ] **Step 5: Commit each repo, then the gate.** Commit message: "A window's seismic inversion one file, sigpipe's InversionResult written as HDF5: the curves it inverted, its prior and sampling as run, its five models and their curves, its kept models (interface depths, shear velocities, noise factors, misfits by chain), the spreads of their curves and shear velocities, the chains' acceptance and steps; the samples, parameters, log, models' and curves' files and the CSVs gone".

### Task 3: Silex's card, vocabulary, training settings and network

**Files:**
- Create: `sigpipe/src/sigpipe/objects/silex.py`, `sigpipe/tests/objects/test_silex.py`
- Delete: silex `src/silex/checkpoint.py`
- Modify:
  - sigpipe: `algorithms/inversion/petro/{silex,silex_catalog}.py`, `dataio/petro_model/*`, `tests/algorithms/test_silex_catalog.py`, `tests/runs/test_petro.py`, and the bundled model's folder (converted);
  - PAC: `src/masw/io/quality/petro.py`, `src/masw/io/petro_inversion.py`;
  - silex: `src/silex/{generation,vocab,data,decoding,evaluation,training,config}.py`, `scripts/*.py`, `experiments/grand_est/*.py`, `tests/test_generation.py`, `models/[202407170928]` (converted), and `pyproject.toml` (sigpipe required);
  - the script for people.

**Interfaces:**
- Produces:
  - in `sigpipe.objects.silex`: `GenerationConfig`, `SilexCard`, `Vocab`;
  - in `sigpipe.algorithms.inversion.petro.silex`: `SilexModel(network, card, vocab)`, with `load(folder) -> SilexModel`, `save(folder) -> None` and `predict(curve, position) -> PetroModel`;
  - `list_bundled_silex_models()`, `bundled_silex_model_dir(name)`, `range_gaps(card, curve)` and `resampled_velocities(card, curve)`, as before;
  - silex's `build_vocab(config: GenerationConfig) -> Vocab`.

- [ ] **Step 1: Write the failing tests:**
  - `tests/objects/test_silex.py`:
    - `test_a_card_is_read_back_as_saved`: a `SilexCard` saved and loaded is equal. The bundled card's `frequencies` run from 15 to 50 Hz, 36 of them.
    - `test_the_bundled_card_says_what_it_was_trained_on`:
      - its substratum is a `VelocityModel` of 5 m at a Vs of 1_000 m/s over a half-space at 2_000 m/s;
      - its soils are clay, loam, silt and sand;
      - its rock physics is `RockPhysics()` (the defaults, the suction);
      - its non-slipping fraction is 0.3 and its depth step 0.1 m.
    - `test_a_vocab_indexes_its_words`: the bundled vocab has 50 words, `indices["[END]"] == words.index("[END]")`, and 27 steps of forbidden indices.
  - `test_a_silex_model_is_saved_and_loaded` (the silex extra): the bundled model, saved to `tmp_path` and loaded, predicts the same `PetroModel` on a curve as before. Keep the values of the test that predicts today.
  - The range gaps (Review Focus 5): the messages name the card's band and velocities as before.
  - silex's `test_generation.py`: `build_vocab(GenerationConfig(model_count=1_500_000))` gives exactly the bundled vocab's words and forbidden indices, which `vocab.py`'s port was checked against.
  - The script's test: a Silex model's folder in the old form converted (its params, vocab and network renamed), its card equal to the bundled one.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: sigpipe, the bundled model converted by the script, then PAC and silex.** Expected: `grep -rnE "silex_params|load_silex_card|text_column|silex_rock_physics|SILEX_PRESSURES|CheckpointParams|VocabData|VocabParams|RockPhysicsConstants|save_checkpoint|load_checkpoint|from_dict|under_layers|min_freq|max_freq|n_freqs|min_vel|max_vel|output_seq_length|word_to_index|index_to_word|forbidden_tokens"` over sigpipe, PAC and silex lists nothing but the script's old names.
- [ ] **Step 4: The script for people.** `convert_silex_model(folder: Path) -> None`, run as `--silex FOLDER…`; the README says so.
- [ ] **Step 5: Commit each repo, then the gate.** Commit message: "Silex's objects named in full, sigpipe's: GenerationConfig (its substratum a VelocityModel, its rock physics sigpipe's RockPhysics), SilexCard (its training band, velocities and tokens, its generation), Vocab (its words and each step's forbidden indices), SilexModel saved and loaded as a folder of network.keras, card.json and vocab.json; the GPDC text, silex's checkpoint and vocab classes gone; the bundled model converted".

### Task 4: The same numbers and times on P2; your runs converted

- [ ] **Step 1: Your runs, the check's old runs and its source converted.** Reflink `PAC/data/output` to `PAC/data/output-before-plan1d`, then convert it with `--no-measure`. Convert `~/tmp/p2check/output` and a copy of `~/tmp/p3/after-1c` too. Expected: every window converted, none left in the old form.
- [ ] **Step 2: The check:** `~/tmp/p3/make.sh after-1d`, detached. Expected: every step exits 0.
- [ ] **Step 3: The comparison:** the converted `after-1c` against `after-1d`, each read by the new readers (`compare.sh` on the result). Expected: curves, images, models, sections and soil models equal by value.
- [ ] **Step 4: The times side by side.** Expected: inversions, sections and lines within 5 %.
- [ ] **Step 5: PAC's API on your runs:** every window's inversion card, chains, models and section load, and the line's products are as current as before. Expected: nothing says "Not saved" that did not before.
- [ ] **Step 6: The gate through `task-done`.** No commit, unless the steps found something.

### Task 5: Records and final review

- [ ] **Step 1: The records:**
  - sigpipe's README: the objects tree gains "the seismic inversion (LayerPrior, FreeLayers, FixedLayers, Sampling, KeptModels, InversionResult); Silex (GenerationConfig, SilexCard, Vocab)"; base/ loses the inversion's results;
  - PAC's `TASKS.md`, `REPOS.md` and `PARAMETERS.md`.
- [ ] **Step 2: The final review:** a self-review against the package (`review-package`), checking the Review Focus one item at a time; each fix RED→GREEN.
- [ ] **Step 3: Commit the records, then the gate through `task-done`.**
