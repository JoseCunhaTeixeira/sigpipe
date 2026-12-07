# Plan 3 with 1e: the algorithms in their folders, named in full, and the measures' objects

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans. It runs inline; since 2026-12-07 Sonnet helpers do the follow-ups in the other repos and the mechanical renames inside sigpipe, and I review them (the user's choice). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every algorithm sits in the folder of what it computes, by method, named in full: its parameters and its variables. The measures' objects move into `sigpipe.objects`, named in full, each with one file form:
- the reports and their parts;
- their limits;
- the pickers' settings;
- the segment selection.

Every repo moves onto them in this plan. The script for people converts the saved forms this plan changes, and runs at the SDK's end.

**Architecture:**
- `algorithms/__init__.py` is a docstring listing its folders and files. It exports nothing, so each function has one import path.
- `algorithms/processing/` holds Stream → Stream:
  - a family of one method is a file: `apodization.py`, `correlation.py`, `filtering.py`, `flipping.py`, `muting.py` (was `mutting/`), `normalization.py`, `padding.py`, `residual_phase.py`, `segmentation.py`, `selection.py`, `shifting.py`, `noises.py` (as it is);
  - a family of several methods is a folder of a file each: `detrending/{constant,linear}.py`, `stacking/{linear,root,phase_weighted}.py`, `whitening/{onebit,onebit_apodized,savgol,stft_onebit,stft_savgol}.py`.
- `algorithms/imaging/` holds Stream → an image:
  - `phase_shift.py`, `ftan.py`, `beamforming.py`;
  - `stacking/` for the images: `linear.py`, `root.py`, `entropy.py`, and `stacked.py` for the stack's reference and image the three share.
- `algorithms/picking/` holds an image → its curves:
  - `peaks.py` for what every picker shares: a column's peaks, their refinement, the Lorentzian spread, a curve resampled by wavelength, picks cleaned and smoothed;
  - `box.py` (was `pick_curves`), `lasso.py`, `tracking/{modes,ridges,plane_waves}.py`, `line.py` (was `lines.py`), `arrivals.py` (a stream's).
- `algorithms/resolution.py`: the wavelengths an acquisition resolves (receiver spacings, the shortest and longest).
- `algorithms/inversion/`: `seismic/{mcmc,dream,transdimensional,curves}.py` (`curves.py` was `data.py`) and `petro/{silex,catalog}.py` (`catalog.py` was `silex_catalog.py`).
- `algorithms/measures/`: `signal.py`, `traces.py`, `image.py`, `pick.py`, `curve.py`, `model.py` and `soil.py`.
  - `signal.py` is `quality/measures.py`'s `measure_signal` and its checks.
  - `traces.py` is `quality/signal.py`, the per-trace measures.
  - `model.py` is `inversion/measuring.py` and `quality/model.py`: an inversion is measured in one place.
- `algorithms/registries.py` holds every `*_METHODS` registry, as the presets and the transformers read them, until plan 4 replaces both. Silex keeps its deferred import there.
- `forward/`, `windowing/` and `presets/` stay where they are (presets until plan 4).
- `objects/`:
  - `picking.py`: `Picking` (was `PickingParameters`) and `LineRules`;
  - `selection.py`: `Selection` (was `SelectionScores`);
  - `report.py`: `Measure`, `Report`, `SignalReport` (with `DirectWave`), `ImageReport`, `CurveReport` (with `PickMeasures`), `ModelReport` (with `InversionMeasures`, `ModelFit`, `BandFit`, `BoundShare`, `ModeCheck`) and `SoilReport` (with `PetroMeasures`);
  - `limits.py`: `SignalLimits`, `ImageLimits`, `PickLimits`, `CurveLimits`, `ModelLimits` and `SoilLimits`.
- `PickedMode` goes. The tracker gives `DispersionCurves`, and a curve's measures are made on its image, as `pick_of` already makes them for every saved curve.
- `sections/` waits for plan 4. Its builders live in dataio's line modules, beside their files and figures, and plan 4 dissolves dataio.

**Tech Stack:** Python 3.14, pydantic 2, numpy, scipy, h5py; PAC (FastAPI, React and TypeScript), PACo, synthlines, silex, upgrade-runs.

**Spec:** `sigpipe/docs/superpowers/specs/2026-12-05-sigpipe-sdk-design.md`. This plan covers:
- Order item 3 with 1e, the fourth plan of "Since 2026-12-07";
- the Layout and its bullets;
- the objects table's measures, picking and windows rows;
- Names;
- "Saved, never computed on view";
- Checks.

## Global Constraints

- From the spec:
  - "Every folder sorted as `forward/` is: by what it computes, then by method, a folder for a method of several files…, a file per method otherwise, holding its functions; each folder's `__init__.py` says in its docstring which files it holds and what to call in each. There are no package exports: a function has one import path."
  - "the shared part becomes its own module, each picker one module, a measure reads curves and images."
  - "The two places measuring an inversion (`inversion/measuring.py`, `quality/model.py`) become one, `measures/model.py`."
  - "The registries and presets go with plan 4."
  - Names: "every name in full, an array in the plural with its quantity, a single value in the singular, a spread `<quantity>_stds`, a bound `min_<quantity>` and `max_<quantity>`, a count `<thing>_count`. An acronym the field writes as one stays one (`snr`, `rms`, `ess`, `rhat`, `fk`)."
    - Kept: `xmid`; a coordinate's `x`, `y`, `z`; `i`, `j` and `_` as loop indices.
    - SI units are not named; other units are (`_db`, `_degrees`; a length in receiver spacings `_in_spacings`, in window lengths `_in_window_lengths`).
  - "Each plan names its domain in full as it moves it: the fields of its objects, the parameters of its functions and the variables in them; their files and the user's runs converted by the script for people."
  - "The limits stay sigpipe's settings objects with their defaults…; each report keeps the thresholds it was judged at."
  - These are anti-goals:
    - "an adapter that keeps an old file form loading": `extra="ignore"`, defaults for "older measures", and RunManifest's dropped stages all go, and the script converts instead;
    - "any copy of a sigpipe object": a report holds the numbers its measures were made of, never a copy of its unit.
  - Checks:
    - P2 is made again after 3's algorithms;
    - curves, images, models, sections and soil models are equal by value;
    - lines and inversions stay within 5 % of their time.
- The user's choices (2026-12-07):
  - the runs are converted once, at the SDK's end: the script's plan-3 conversions are written and tested here, and run on copies;
  - the six suites run once in this plan, at its final review;
  - checks that each behaviour breaks are made on new code only;
  - Sonnet helpers do the follow-ups and the mechanical renames, sigpipe's included, and I review them;
  - sigpipe's API does not change while a helper runs.
- Kept as they are until plan 4, which replaces them with steps: the registries' method names (`"iir"`, `"onebit_apod"`, `"mute"`, `"maximum"`…) and the transformers' names. The runs save the method names.
- The measures' names (`Measure.name`: `"snr"`, `"band_share_of_usable"`…) are values PAC formats and the agent reads. They stay as they are.
- Code:
  - `Model` is the one data class;
  - digits are grouped (`1_000`);
  - sigpipe imports no other repo and names no workflow or agent;
  - pyright gives 0 errors and ruff is clean;
  - a `# pyright: ignore[rule]` comment goes only where pyright misses what the code does.

## Review Focus

1. **A form saved before this plan, read by the new code.** Examples: a run's preset with `fmin`, a report with `band`, a line picker's rules with `max_gap_hz`. It is refused, the message naming the key, and never read with a default. The script converts it.
2. **A derived parameter left null under its new name.** Examples: the filter's `max_frequency`, the muting's `pulse_duration`. It is still filled from the profile when the preset is resolved.
3. **A hand-picked curve (box, lasso, a person's edit) measured after `PickedMode` goes.** Its pick measures and its report are the same numbers as before.
4. **A report the new form cannot hold whole**, such as an older report lacking a field. The script removes it and its unit is measured again. With `--no-measure`, the unit shows as not measured.
5. **sigpipe without the `silex` extra.** Importing the registries, the measures or PAC's views needs no keras. The Silex inversion says how to install it.

---

### Task 1: The baseline; processing and imaging in their folders, named in full

**Files:**
- Move (`git mv`, then name in full), in sigpipe's `algorithms/`:
  - `apodization/`, `correlation/`, `detrending/`, `filtering/`, `flipping/`, `mutting/`, `normalization/`, `padding/`, `residual_phase/`, `segmentation/`, `selection/`, `shifting/`, `stacking/stream/` and `whitening/` into `processing/`;
  - `dispersion/`, `beamforming/` and `stacking/dispersion/` into `imaging/`.
- Create: `algorithms/registries.py`; `objects/selection.py`.
- Delete: every family's `registry.py`, and `algorithms/__init__.py`'s exports.
- Modify: `presets/presets.yaml`, `presets/resolving.py`, `presets/stages.py`, `transformers/*` (`mutting.py` becomes `muting.py`), `transformers/composites/*`, `dataio/selection_plotting.py`, `dataio/run/models.py` (the dropped-stages adapter goes), and the tests (`test_<family>.py` keep their names).
- Helpers, after sigpipe's commit:
  - PAC: the processing page, its API and tests, the selection view;
  - PACo: the workflow's presets and its scripts;
  - synthlines and silex: imports.
- upgrade-runs (mine): the plan-3 conversion of `run.json`'s preset and of `Selection_0000.json`.

**Names** (parameters, and the presets' names with them):

| function | new file | renamed |
|---|---|---|
| `apodize_hanning` | `processing/apodization.py` | `frac` → `taper_fraction` |
| `filter_iir` | `processing/filtering.py` | `fmin`, `fmax` → `min_frequency`, `max_frequency` |
| `mute` | `processing/muting.py` | `tmin`, `tmax`, `vmin`, `vmax` → `min_time`, `max_time`, `min_velocity`, `max_velocity`; `width` (kept after the slowest arrival) → `pulse_duration`; `taper` (samples) → `taper_sample_count` |
| `pad` | `processing/padding.py` | `n` → `sample_count`; `taper` → `taper_sample_count` |
| `arrival_residual_phase` | `processing/residual_phase.py` | `f0` → `frequency` |
| `selection_fk`, `fk_ratio`, `fk_ratios`, `select_by_ratio`, `selection_scores` | `processing/selection.py` | `vmin`, `vmax` → `min_velocity`, `max_velocity`; `flip` → `flip_negatives` |
| `shift` | `processing/shifting.py` | `t0` → `trigger_time` |
| `stack_root`, `rs` → `root_stack` | `processing/stacking/root.py` | `n` → `root_order` |
| `stack_phase_weighted`, `stack_phase_weighted_given`, `pws` → `phase_weighted_stack`, `instantaneous_phase` | `processing/stacking/phase_weighted.py` | `nu` → `coherence_power`; `xt` → `amplitudes` |
| `whiten_onebit_apod` → `whiten_onebit_apodized` | `processing/whitening/onebit_apodized.py` | `fmin`, `fmax`, `taper_width_Hz` → `min_frequency`, `max_frequency`, `taper_bandwidth` |
| `whiten_savgol`, `whiten_stft_savgol` | `processing/whitening/{savgol,stft_savgol}.py` | `savgol_window_size_pts`, `savgol_order`, `epsilon` → `smoothing_bin_count`, `smoothing_order`, `water_level` |
| `whiten_stft_onebit`, `whiten_stft_savgol` | `processing/whitening/…` | `sfft_window_duration_sec` → `frame_duration` |
| `dispersion_phase_shift`, `phase_shift` | `imaging/phase_shift.py` | `fmin`, `fmax`, `vmin`, `vmax`, `nv` → `min_frequency`, `max_frequency`, `min_velocity`, `max_velocity`, `velocity_count`; `compute_frequency_vector(nt, …)` → `fft_frequencies(sample_count, …)` |
| `dispersion_ftan`, `ftan` | `imaging/ftan.py` | as the phase shift's, `nf` → `frequency_count`; `alpha` (its Gaussian filter's, the larger the narrower) → `filter_sharpness` |
| `beamform_cross` | `imaging/beamforming.py` | `xgrid_lims`, `ygrid_lims` → `min_x`, `max_x`, `min_y`, `max_y`; `grid_spacing` → `grid_step`; `fmin`, `fmax` → `min_frequency`, `max_frequency` |
| `stack_root` (the images') | `imaging/stacking/root.py` | `n` → `root_order` |
| `stack_ridge_entropy`, `stack_ridge_entropy_image` | `imaging/stacking/entropy.py` | `alpha` (the weights' exp(−α z)) → `weight_sharpness`; `dispersion_images` → `images` (the three) |

The other functions keep their names and parameters (`correlate_cross`, `detrend_*`, `flip`, `normalize_onebit`, `slice_segments`, `whiten_onebit`, `stack_linear`). The variables inside every moved file are named by the spec's table.

`Selection` (`objects/selection.py`, `Selection_0000.json`) has these fields:
- `threshold`, `flip_negatives` (was `flip`);
- `ratios`, `kept`;
- `segment_count` (was `segments`), `kept_count`, `flipped_count`, `kept_share`.

**Interfaces:**
- Produces:
  - `sigpipe.algorithms.registries.<NAME>_METHODS`, the same names except `MUTING_METHODS` (was `MUTTING_METHODS`);
  - the functions above at their new paths;
  - `Selection`.
- Each of these is listed in its folder's `__init__` docstring: `- <file>.py: <what it computes>; call <function>`.

- [ ] **Step 1: The baseline, detached.** `git archive` today's sigpipe, PAC, PACo and synthlines into `~/tmp/p3/code-3`, then run `CODE=~/tmp/p3/code-3 ~/tmp/p3/make.sh before-3` (about 16 min). Expected: `steps.txt` says exit 0 for pac, sl, paco and loads.
- [ ] **Step 2: Failing tests:**
  - in `tests/test_homogeneity.py`:
    - `LAID_OUT` takes `algorithms/processing` and `algorithms/imaging`, and the top `algorithms/__init__.py` lists the folders and files at its level;
    - new `test_names_are_in_full`: no parameter of a public function and no field of a `Model` under `NAMED_IN_FULL` (this task: `algorithms/processing`, `algorithms/imaging`, `objects/selection.py`) is an old name of the spec's table (`fs`, `vs`, `xt`, `ts`, `dt`, `nt`, `nf`, `nv`, `fmin`, `fmax`, `vmin`, `vmax`, `tmin`, `tmax`, `t0`, `f0`, `n`, `nu`, `frac`, `alpha`, `params`…), nor ends `_hz`, `_Hz`, `_m`, `_s`, `_sec` or `_pts`, nor starts `n_`;
  - in `tests/algorithms/test_layout.py`: `test_the_old_folders_are_gone` (`mutting`, `whitening`, `stacking`, `dispersion` and the rest found by no `find_spec`);
  - in `tests/algorithms/test_presets_file.py`:
    - `test_a_preset_named_as_before_is_refused_by_name` (a run's preset with `fmin` in its filtering: a ValidationError naming `fmin`);
    - `test_derived_parameters_are_filled_under_their_names_in_full` (the filter's `max_frequency` and the muting's `pulse_duration` left null, then resolved from a profile: its Nyquist and its pulse, as `fmax` and `width` were).

  Run: `UV_NO_SYNC=1 uv run --no-sync pytest tests/test_homogeneity.py tests/algorithms/test_layout.py tests/algorithms/test_presets_file.py -q`. Expected: FAIL.
- [ ] **Step 3: Move and name.** I do the `git mv`, the public names and the registries. A Sonnet helper does the variables inside the moved files, by the table, and I review its diff. Run sigpipe's suite. Expected: all pass; pyright 0; ruff clean.
- [ ] **Step 4: Commit sigpipe. Then the helpers on PAC, PACo, synthlines and silex in parallel**, each told: no sigpipe edits, the names as sigpipe's, its own suite, pyright and ruff. PAC's processing page shows the same fields under their new names, with the same units, bounds and hints.
- [ ] **Step 5: The script's conversion (TDD in `upgrade-runs`).**
  - `test_a_run_from_before_plan_3_holds_its_preset_named_in_full`: each stage's parameters by the table, each value as it was. It covers the passive stages too, and the stages RunManifest dropped are now dropped by the script.
  - `test_a_selection_from_before_plan_3_is_named_in_full`.
  - The README's "Plan 3" entry.

  Run its suite. Expected: PASS.
- [ ] **Step 6: Commit each repo; `task-done`** with sigpipe's suite and the repos this task touched.

### Task 2: Picking and resolution in their folders; the pickers' settings in objects; `PickedMode` gone

**Files:**
- Move in sigpipe's `algorithms/picking/`:
  - `dispersion/curve.py` splits: `pick_curves` → `box.py` (`pick_box`); the shared parts → `peaks.py`; the wavelengths an acquisition resolves → `algorithms/resolution.py`;
  - `dispersion/{lasso,lines}.py` → `lasso.py`, `line.py`;
  - `dispersion/tracking/` → `tracking/` (its `models.py` goes: `Picking` to `objects/picking.py`, `PickedMode` deleted);
  - `stream/arrival.py` → `arrivals.py`.
- Create: `objects/picking.py` (`Picking`, `LineRules`).
- Modify:
  - `dataio/dispersion/{modes,picks}.py`;
  - `algorithms/quality/{pick,curve}.py`: their `PickedMode` parameters become a curve and its image. Task 3 gives them their own pass;
  - the transformers' `Pick`;
  - the tests (`test_picking*.py`).
- Helpers: PAC (Auto-pick, the box and lasso pickers' API, the picking settings it records) and PACo (`workflow/picking.py`).
- upgrade-runs (mine): the plan-3 conversion of the rules a window's picks record (`modes`, `labels`).

**Names:**
- `Picking` (from `PickingParameters`):
  - `mode_min_ratio`, `point_min_ratio` → `min_mode_ratio`, `min_point_ratio`;
  - `min_on_data` → `min_on_data_share`;
  - `max_wavelength`, `min_wavelength` → `max_wavelength_in_window_lengths`, `min_wavelength_in_spacings`;
  - `max_gap_hz` → `max_frequency_gap`;
  - `fmin`, `fmax` → `min_frequency`, `max_frequency`;
  - `max_modes` → `mode_count`;
  - `min_frequencies` (the fewest kept points) → `min_point_count`;
  - `guide`, `lasso` → `guide_points`, `lasso_vertices`;
  - kept: `threshold`, `corridor`, `smoothness`, `min_relative_coherence`, `min_contrast`, `break_slope`, `reach_slope`, `max_low_fall`, `wavelength_step`.
- `LineRules`:
  - `vmin` → `min_velocity`;
  - `min_spacings`, `max_lengths` → `min_wavelength_in_spacings`, `max_wavelength_in_window_lengths`;
  - `max_gap_hz` → `max_frequency_gap`;
  - `min_points` → `min_point_count`;
  - `most_segments` → `max_segment_count`;
  - `states` → `state_count`;
  - the costs `unexplained`, `missing_lower`, `below_cutoff`, `lateral`, `jump` → `<name>_cost`, as `label_cost`;
  - `min_shared` → `min_shared_point_count`;
  - the others kept.
- `line.py`'s models:
  - `Segment`: `fs`, `vs` → `frequencies`, `velocities`;
  - `Verdict`: `fmin`, `fmax` → `min_frequency`, `max_frequency`;
  - `WindowSegments` and `WindowLabels`: as their fields read.
- `pick_box`: `fmins`, `fmaxs`, `vmins`, `vmaxs`, `lbdmins`, `lbdmaxs`, `modeled_curves`, `modeled_dvs` → `min_frequencies`, `max_frequencies`, `min_velocities`, `max_velocities`, `min_wavelengths`, `max_wavelengths`, `modelled_curves`, `modelled_velocity_stds`.
- `pick_arrivals`: `tmins`, `tmaxs` → `min_times`, `max_times`.
- `peaks.py`: `clean_picks`, `smoothed` and `lorentzian_uncertainty` take `frequencies`, `velocities`; `resample_wavelength`'s `wmax` → `max_wavelength`.
- The tracker: `pick_modes(image, picking: Picking) -> DispersionCurves`, and `pick_tracking(image, **parameters)` is the registry's.

- [ ] **Step 1: Failing tests:**
  - `LAID_OUT` and `NAMED_IN_FULL` take `algorithms/picking`, `algorithms/resolution.py` and `objects/picking.py`;
  - in `test_layout.py`, `test_each_picker_is_one_module_and_the_measures_read_curves` (no module of `algorithms/quality` imports `algorithms.picking.tracking`; `box`, `lasso` and `tracking` import `peaks`, never each other);
  - in `test_picking.py`, `test_a_hand_curve_is_measured_on_its_image_as_before`: a fixture's box-picked and lasso-picked curves, their `CurveReport` equal to the one today's code gives, saved once in `tests/algorithms/data/hand_curve_reports.json`;
  - `test_line_rules_named_as_before_are_refused_by_name`.

  Run them. Expected: FAIL.
- [ ] **Step 2: Move, split and name; `PickedMode` goes.** A helper renames the variables, and I review. Run sigpipe's suite. Expected: all pass, and the tracker's curves are the same as before on its tests.
- [ ] **Step 3: Commit sigpipe; then the PAC and PACo helpers.**
- [ ] **Step 4: The script's conversion:** `test_a_window_from_before_plan_3_records_its_picking_rules_in_full`. It covers the picks' records and the history's entries that hold `modes` or a picker's settings. Then the README.
- [ ] **Step 5: Commit; `task-done`.**

### Task 3: The measures' objects and files (1e); the measures and the inversions in their folders

**Files:**
- Create: `objects/report.py`, `objects/limits.py`.
- Move:
  - `algorithms/quality/*` → `algorithms/measures/{signal,traces,image,pick,curve,soil}.py`;
  - `algorithms/inversion/measuring.py` with `quality/model.py` → `measures/model.py`;
  - from `dataio/{inversion,petro_model}/measuring.py`, the computing: `measure_inversion(result, curves, depths…)` and `measure_petro(column, curve, …)` take objects, not folders. Their folder parts (`save_model_report`, `save_soil_report`) stay in dataio for plan 4;
  - `inversion/seismic/data.py` → `curves.py`; `inversion/petro/silex_catalog.py` → `catalog.py`;
  - `inversion/registry.py` → `registries.py`.
- Modify:
  - `dataio/run/reports.py`: `save_report` and `load_report` become `report.save` and `kind.load` at `report_path`;
  - `runs/measuring.py`, `dataio/*` (`summary.py`, `picks.py`, `line.py`), the tests (`test_quality_*` become `test_measures_*`).
- Helpers:
  - PAC: `io/quality/*`, `io/dispersion_images.py`, `io/changes.py`, `api/routers/quality.py`;
  - PACo: `workflow/{run,windows,picking}.py`, `synthetic/yardstick.py`;
  - silex: `inversion.petro` paths.
- upgrade-runs (mine): its imports and the plan-3 conversion of every report.

**Names** (the reports' fields; their parts the same way):

| object | renamed |
|---|---|
| `SignalReport` | `noise_where` → `noise_window`; `median_snr` → `median_snr_db`; `band` → `usable_band`; `imaged` → `imaged_band`; `fit` (t0, v, scatter) → `direct_wave: DirectWave(trigger_error, velocity, scatter)`; `scatter` → `first_break_scatter`; `pulse` → `pulse_duration`; `snrs` → `trace_distances`, `trace_snrs_db`; `reach_m` → `reach` |
| `ImageReport` | `coherent` → `coherent_columns`; `band` → `coherent_band`; `low`, `high` → `low_edge_column_count`, `high_edge_column_count`; `competing` → `competing_columns`; `band_share` → `coherent_band_share`; `usable` → `usable_band` |
| `CurveReport` | `fs`, `vs` → `frequencies`, `velocities`; `shortest`, `longest` → `min_wavelength`, `max_wavelength`; `aliased`, `beyond`, `air` → `aliased_share`, `beyond_reach_share`, `air_wave_share`; `ratio` → `wavelength_ratio`; `jump` → `largest_jump`; `trend` → `wavelength_trend`; `uncertainty` → `median_relative_uncertainty` |
| `PickMeasures` | `n_points` → `point_count`; `band_hz` → `band`; `on_data` → `on_data_share` |
| `ModelReport` | `rhat` → `worst_rhat`; `ess` → `min_ess`; `acceptance` → `median_acceptance`; `agree` → `chains_agree`; `depth` → `model_depth`; `useful` → `useful_depth`; `contrast` → `least_contrast`, `least_contrast_layer`; `piled` → `most_at_bound` |
| `InversionMeasures` | `rhat`, `ess`, `autocorrelation`, `acceptance`, `steps` → `rhats`, `effective_sample_sizes`, `autocorrelations`, `acceptance_rates`, `step_sizes`; `watched` → `watched_series`; `samples_per_chain` → `chain_sample_count`; `at_bounds` → `bound_shares`; `useful_depth_m` → `useful_depth`; `depth_max_m` → `max_depth`; `vs_at_depths` → `depths`, `shear_velocities`; `vs_layers`, `interfaces_m` → `layered_shear_velocities`, `layered_interface_depths`; `interfaces` → `interface_shares`. `useful_reference` goes: there is one way now. |
| `BandFit`, `ModelFit`, `ModeCheck` | `wavelength_m` → `wavelength_band`; `n_points` → `point_count`; `n_missing` → `missing_point_count`; `lowest_missing_hz` → `lowest_missing_frequency`; `best` → `best_mode` |
| `PetroMeasures` | `water_table_m` → `water_table_depth`; `vs_at_depths` → `depths`, `shear_velocities`. `soils`, `thicknesses_m` and `ns` go: they copied the soil column beside the report, and no measure reads them. |
| the limits | each `_s`, `_hz`, `_m` and count named in full: `vg_min`, `vg_max` → `min_group_velocity`, `max_group_velocity`; `pad_s` → `window_padding`; `max_pulse_s`, `max_trigger_error_s`, `max_trigger_scatter_s` → without `_s`; `spectra_fmin_hz`, `spectra_fmax_share` → `spectra_min_frequency`, `spectra_max_frequency_share`; `min_band_hz` → `min_bandwidth`; `pulse_traces`, `trigger_traces`, `spectra_neighbours`, `spectra_near_traces`, `rms_outlier_mads` → `…_count`; `min_coherent_columns`, `max_edge_columns`, `max_competing_columns` → `…_column_count`; `vmin_floor` → `min_velocity_floor`; `min_points` → `min_point_count`; `max_air_share` → `max_air_wave_share`; `n_bands` → `band_count`; `min_samples_per_chain` → `min_chain_sample_count`; `max_at_bound` → `max_bound_share` |

The other fields keep their names. Every `extra="ignore"` and every default kept for older measures goes.

- [ ] **Step 1: Failing tests:**
  - `LAID_OUT` and `NAMED_IN_FULL` take `algorithms/measures`, `algorithms/inversion`, `objects/report.py` and `objects/limits.py`. At this task's end, `NAMED_IN_FULL` holds every folder this plan laid out and all of `objects/`;
  - `test_layout.py`: `test_an_inversion_is_measured_in_one_place` (nothing in sigpipe imports `inversion.measuring` or `quality`; `measures/model.py` is the only module defining `InversionMeasures`' measuring);
  - `test_a_report_from_before_is_refused_by_name` (a `SignalReport` JSON with `band`: a ValidationError naming `band`; an `InversionMeasures` with `useful_reference`: naming it);
  - `test_the_registries_and_measures_import_without_keras` (a subprocess with `keras` blocked by an import hook imports `sigpipe.algorithms.registries`, `sigpipe.algorithms.measures.soil` and `sigpipe.objects.report`).

  Run them. Expected: FAIL.
- [ ] **Step 2: The objects, the moves and the names.** A helper renames the variables, and I review. Run sigpipe's suite. Expected: all pass.
- [ ] **Step 3: Commit sigpipe; then the PAC, PACo and silex helpers.** PAC's cards show the same sentences and numbers.
- [ ] **Step 4: The script's conversion (TDD):**
  - `test_a_report_from_before_plan_3_is_named_in_full_and_current`: one report of each kind, each value as it was, dated as it was;
  - `test_a_report_the_new_form_cannot_hold_is_measured_again`: an `InversionMeasures` without `interfaces`. With `--no-measure`, the unit is left unmeasured and the run's message says so.

  Then the README.
- [ ] **Step 5: Commit; `task-done`.**

### Task 4: The same numbers and times on P2; the copies converted

- [ ] **Step 1:** `~/tmp/p3/make.sh after-3`, detached. Expected: exit 0 for each part.
- [ ] **Step 2:** Reflink-copy `before-3`'s output and PACo folders to `before-3-converted`, then run `upgrade_runs.py --no-backup --no-measure` over them. Expected: every run converted, with no report removed except the kinds Step 4 of Task 3 names.
- [ ] **Step 3:** `~/tmp/p3/compare.sh before-3-converted after-3`.
  - Expected: equal by value: curves, images, models, kept models, sections, comparisons, soil models and reports.
  - PAC's API answers are the same, except where the processing and picking settings are named in full. Each such difference is listed by its cause.
- [ ] **Step 4:** The times side by side. Expected: the lines, inversions and Silex within 5 %. A step over 5 % is timed again, three rounds in turn, before any ruling.
- [ ] **Step 5:** `task-done` (the compare script's exit).

### Task 5: Records and final review

- [ ] Update:
  - sigpipe's README (the folders and their contents; the measures' objects);
  - `PAC/REPOS.md`, `TASKS.md`, `PARAMETERS.md` (every setting under its new name) and `GATES.md`;
  - PACo's docs that name a parameter or a report's field;
  - the script's README.
- [ ] The six suites once, side by side. Expected: every suite passes, pyright 0, ruff clean.
- [ ] The final self-review against the package (`review-package`), the Review Focus one item at a time, each fix RED→GREEN.
- [ ] Commit; `task-done`; the report lists every ruling and deferred minor.
