# Plan 2a: dispersion generalist, every kind of curve inverted, the floats' rule, names in full

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** sigpipe models every dispersion curve disba models (Rayleigh and Love waves, phase and group velocities, every mode, with their ellipticity, eigenfunctions and sensitivity kernels), a soil column's through its elastic column, and its MCMC inverts every such curve; images and curves say their wave as they say their velocity type, a mode is a number, and no object or product mixes kinds; float64 everywhere but the large sampled values; every name of this code in full.

**Architecture:** sigpipe-core 0.3.0 finds the roots: its count and its located search (the samplers') for both waves, a group velocity at its own period from the phase velocities at period / (1 ± 0.025) as surf96 computes it, each mode's eigenfunctions as CPS's sregn96/slegn96 (disba's port), and the samplers' curves of any kind; its Python API in m, m/s and kg/m³, named in full. sigpipe's `algorithms/forward/dispersion.py` gives them as arrays and objects, the kernels by disba's finite differences; `rock_physics.elastic` makes a soil column the `VelocityModel` the one dispersion function takes. Each object's field annotation sets its float type.

**Tech Stack:** Rust (pyo3 0.30, numpy 0.30, maturin), Python 3.14, numpy, pydantic; disba 0.7.0 once, in a scratch venv, for the reference values.

**Spec:** `sigpipe/docs/superpowers/specs/2026-12-05-sigpipe-sdk-design.md`: The objects (Floats), The algorithms (Forward models, Inversions), Names, Order 2a, Checks, Left to the builder.

## Decisions

1. **Floats.** float32 where the memory goes, the values sampled in time or on a grid: `Stream.xt` (and what has a record's shape: its envelope, its phase, its spectra), `DispersionImage.energies`, `Beam.xy_map`, and the grids' values (`VelocityGrid`'s, `PetroGrid.coordination_numbers`, a `PseudoSection`'s and a `ComparisonGrids`' grids, the line's other grids), as `Float32Array`. Every other float field float64 (`Float64Array`, or `Array`, whose floats are float64): the axes (`Stream.ts`, an image's frequencies and velocities, a beam's `xs`, `ys`, a grid's positions and elevations), the curves, the models, the coordinates, the chains, the measures: kilobytes, where float64 spares the algorithms their casts (the user, 2026-12-06: "if float64 is not strictly required float32 everywhere was ok to use less ram": the memory is in the sampled values). Algorithms write no `float32`, `float64` or `.astype` of a float, except to allocate float32 values (a record, an image, or an array multiplied into a record, which would otherwise make it float64), and the torch tensors (Silex, beamforming).
2. **sigpipe-core 0.3.0's API**, named by the spec's table, in SI units, converted to CPS's km, km/s and g/cm³ inside: `thickness, vp, vs, rho` → `thicknesses, compressional_velocities, shear_velocities, densities`; `dc` (km/s) → `velocity_step` (m/s, 5.0); `c` → `phase_velocity`; `threads` → `thread_count`; `rayleigh_phase` → `located_curves`, for both waves, NaN where a mode does not exist; `FINE_DC` → `FINE_VELOCITY_STEP` (m/s); `THIN_LAYER_VS_FRACTION` → `THIN_LAYER_SHEAR_VELOCITY_FRACTION`; new `GROUP_PERIOD_STEP = 0.025`; the phase shift's `fs, vs, x0, dx, xf, held` → `frequencies, velocities, first_offset, receiver_spacing, spectra`; the samplers' parameters and returned keys (Task 7). It takes any float array (numpy's `PyArrayLike1<f64, AllowTypeChange>`).
3. **A group velocity** (surf96's, disba's): U = (1/t₁ − 1/t₂) / ((1/t₁)/c₁ − (1/t₂)/c₂), with c₁, c₂ the phase velocities at t₁ = t / (1 + 0.025) and t₂ = t / (1 − 0.025). It is NaN where either does not exist. One function in the core serves the count, the thin layers and the located search. synthlines' records keep their own group velocities until 2b (`_grid_group_velocities`, moved from surf96 into its `modes.py`): differentiated along the record's frequencies, of attenuated phase velocities. 2b's survey asks whether they switch to the core's.
4. **A missing mode** is NaN in an array. A curve object holds only the frequencies where its mode exists, and a mode found nowhere gives no curve. `phase_dispersion`, `DispersionError`, `by_period` and every catch of the error go.
5. **An image's and a curve's wave, as their velocity type; a mode, a number** (the user, 2026-12-06: no letter for the waves or the modes; "people should give the good type of wave to their dispersion curve and images, like phase and group"; "pac will only deal with rayleigh").
   - `WaveType = Literal["rayleigh", "love"]`, beside `VelocityType`; a wave sigpipe models later (Lamb, Scholte) is one more name, with its forward.
   - `DispersionImage.wave_type` and `DispersionCurve.wave_type: WaveType`, beside their `velocity_type: VelocityType`, both required, no default (the user: "request users to precise so they do not mistake"): whoever makes one says both. The image makers take the wave type (`wave_type`, required; their method gives the velocity type), the pickers give a curve its image's, the forward and the core model the wave type and velocity type asked, never one by default. PAC and PACo say "rayleigh" where they make an image, written once each. The images and curves saved before get theirs by the conversion (Task 2).
   - `DispersionCurve.mode: int` (0 the fundamental mode). `Mode`, its labels and every letter go. A mode's name is its wave's and its number's, `mode_name(wave_type, mode)` (`f"{wave_type}_{mode}"`: rayleigh_0, love_1; plan revised 2026-12-06, the user: "why not f"{wave_type}_{mode}" ? M does not make sense anymore"): figures' names and legends, PAC's labels, the keys of the picks' records (`picks_auto.json`, the edits) and of the line's products, a truth folder's `curves_<name>.json`. Prose says "mode 0", identifiers `mode_0`, never M0. Data hold the number: the curve's field, the spread file's column, PAC's API.
   - **No mixing** (the user: "we should not be able to mix wave types and velocity types… make it secure and logical"): a window's curves (`DispersionCurves`) are of one wave and one velocity type, a curve a mode, and they are saved only beside an image of that wave and velocity type (`save_curves`). A section (`DispersionSection`) and a pseudo-section are of one wave, one velocity type and one mode. A pseudo-section, and a comparison's grids, are of phase velocities, and they say their wave and mode. The line's products hold one wave, each section under its mode's name. Stacked images, and a curve measured on an image (`pick_of`), are of one wave and one velocity type. An inversion alone takes curves of several kinds, one curve of each (wave, velocity type, mode).
   - PAC deals with Rayleigh waves only, its users knowing it: its images and picks are Rayleigh's (PAC says so where it makes an image), a person picks a mode by its number, shown as rayleigh_0, rayleigh_1…, and nothing asks for a wave.
6. **A `VelocityModel`'s dispersion takes its own columns.** A model from shear velocities alone is `VelocityModel.from_shear_velocities(thicknesses, shear_velocities, compressional_to_shear_ratio)`: Vp = ratio × Vs, density 0.32 × Vp + 770 kg/m³. That replaces `vp_rho_from_vs`, the forward's Vp/Vs option and data.py's copy of it; the samplers in Rust keep their own (data.rs).
7. **Waiting for 1d:** the inversion's saved settings and results named in full, with their files converted: `InversionParameters`, `VsLayer`…, `InversionResult.n_layers`, the samples' names (vs1, thick1), the moves' labels, `LayeredSamples.vs`, the CSV files. 2a changes only what generality forces. `InversionResult.dpred` (in memory) becomes `predicted_velocities`, one per inverted curve. The spread file's rows say their curve's wave, velocity type and mode (its number), the runs' files converted (Task 2).
8. **Kernels** as disba's srfker96: each layer's parameter divided by 1.025, the curve again, kernel = (v′ − v) / (p′ − p) per layer (m/s per the parameter's unit). The half-space's thickness kernel is 0, and so is a Love wave's to the compressional velocities. **Eigenfunctions** as CPS normalizes them, at the layers' tops, stresses in Pa (CPS's × 10⁶). No fluid layer (the `VelocityModel` has none): the core refuses a shear velocity of 0.
9. **disba's reference values:** `sigpipe/tests/algorithms/disba_reference.py`, run once in the scratch venv with disba 0.7.0, writes `disba_reference.json`, replacing `surf96_reference.json`. Models: surf96_reference's four, with each layer's Vp = 1.77 Vs and density 0.32 Vp + 770 kg/m³, and "a soft layer" (Vs 300, 150, 450 m/s over 3, 4 m and the half-space). Each holds the phase and group velocities of modes 0–2 for both waves at its 12 periods; ellipticities of modes 0 and 1; the eigenfunctions of modes 0 and 1 for both waves at periods 0.02, 0.05 and 0.1 s; the kernels of mode 0 for both waves and both velocity types at those periods, to the four parameters. Names in full.
10. **No default says what the data are** (the user, 2026-12-06: "Required. And look for other defaults that should instead have a required value"). A default that says what the data or the ground are (their kinds, place, time, unit; a soil's grains; the Vp/Vs ratio a forward model takes), or which of them a function works on (a mode, the modes inverted), goes: whoever calls says it. The inversion's Vp/Vs ratio is one of its parameters, 1.77 by default (the user, 2026-12-06: "expose compressional_to_shear_ratio so users can chose it either in the sigpipe api and in pac inversion pages / With its current value as the default"), above √2, with a warning above 2.25, the highest ratio its forward model is checked at ("high values can lead to errors in mode identifications in the forward computing"). A default that tunes how a computation runs (a step, a count, a tolerance, threads, a prior's bounds, a figure's options), a universal constant (the minerals' moduli, gravity), and None for "not known" stay. Task 3 removes those found and a test keeps them out.

## Global Constraints

- Every repo on agent/workflow (synthlines on main), in place, inline, no subagents; commits local, without a trailer.
- `UV_NO_SYNC=1` always. The core is built once a change into one wheel and installed into the sigpipe, PAC, PACo and synthlines venvs (`$J/core.sh`; silex runs on sigpipe's venv).
- After each task: every repo's suite green, pyright 0 and ruff clean (`$J/suites.sh sigpipe PAC PACo synthlines silex upgrade-runs`); the core's `cargo test` and `cargo clippy --all-targets -- -D warnings`.
- Names by the spec's table, digits grouped by thousands with `_`.
- disba is no dependency of any repo.
- Your runs converted in place after a reflinked copy (`data/output-before-plan2a`), by the script for people with `--no-measure`; never measured.
- The same numbers as P2 after 1b+ at float32's rounding where a float32 went (the spec's Left to the builder). Inversions, sections and lines within 5 % of their time.

## Review Focus

1. A higher mode with its cutoff inside the band: NaN below it in an array, its curve holding only where it exists, its group velocity NaN where a shifted period lacks it (Task 4, `test_a_cut_off_mode_is_missing_below_its_cutoff_for_both_velocity_types`).
2. Kinds mixed where one is meant: a Love curve saved beside a Rayleigh image, a group curve in a window of phase curves, two modes in a pseudo-section, a wave not modelled ("lamb", a letter): each refused, naming what it is and what is wanted (Task 2, `test_a_windows_curves_are_saved_only_of_its_images_kind` and its neighbours).
3. A window with a phase and a group curve of one mode: each predicted, its spread saved and read apart (Task 7, `test_a_phase_and_a_group_curve_of_one_mode_are_saved_apart`).
4. Files saved before: float32 curves and axes read as float64 (Task 1, `test_an_image_saved_with_float32_axes_loads_float64_axes`); curves with lettered modes, spreads without their kinds, converted by the script for people, every value kept (Task 2, `test_a_run_from_before_2a_is_converted`).
5. Love waves under a soft layer: the located roots the count's (Task 4, `test_located_curves_are_the_counts_for_both_waves`).

---

### Task 1: The floats, each object's own type

**Files:** Modify sigpipe `objects/{dispersion,velocity_model,petro_model,acquisition}.py`, `base/{stream,beamforming}.py`, the casts in `algorithms/` and `dataio/` (grep list in Step 3), `runs/measuring.py`; PAC `src/masw/api/routers/dispersion_images.py`; PACo `src/paco/synthetic/scoring.py`; synthlines `src/synthlines/{algorithms/specfem,transformers/perturbing,transformers/modelling,lines,dataio/run,app/server}.py`; silex `src/silex/{data,decoding}.py` (torch: kept). Test: `sigpipe/tests/objects/test_floats.py`.

**Interfaces:** Produces: `DispersionCurve`'s arrays, an image's, a beam's and a grid's axes, `Stream.ts` float64; the sampled values float32 (a grid's too, `Float32Array`); `Array` holding its floats as float64.

- [ ] **Step 1: Write the failing tests** in `tests/objects/test_floats.py`:
  - `test_a_curve_holds_float64_whatever_it_is_given`: float32 frequencies, velocities and stds give float64 arrays, equal by value.
  - `test_an_image_holds_float32_energies_on_float64_axes`, `test_a_record_holds_float32_amplitudes_at_float64_times`, `test_a_beam_holds_float32_powers_on_float64_axes`.
  - `test_an_image_saved_with_float32_axes_loads_float64_axes`: an image file whose axes h5py wrote as float32 loads them float64, equal by value.
  - `test_grids_hold_float32_values_on_float64_axes`: a `VelocitySection`'s grid, a `PetroSection`'s, a pseudo-section.
  - `test_acquisitions_and_columns_hold_float64`: an acquisition's offsets, a column's sampled values.
  - `test_any_array_field_holds_floats_as_float64_and_the_rest_as_given`.
- [ ] **Step 2: Run them.** `cd sigpipe && .venv/bin/python -m pytest tests/objects/test_floats.py -q`. Expected: FAIL (float32).
- [ ] **Step 3: The annotations, then every cast.** `grep -rn "float32\|float64" src/sigpipe` and each other repo's src: a cast goes, unless it allocates float32 values (Decision 1) or a torch tensor. Tests asserting float32 on what is now float64 follow, along with the comments on float32's precision (`algorithms/quality/curve.py`).
- [ ] **Step 4: The rule holds.** The same grep lists only the `Float32Array` fields, the allocations of values and torch. Every suite: `$J/suites.sh sigpipe PAC PACo synthlines silex upgrade-runs`. Expected: all green, pyright 0.
- [ ] **Step 5: Commit** each repo: "The floats, each object's own: float32 for a record's amplitudes, an image's energies and a beam's powers; float64 for everything else, their axes too; no algorithm writes one (numpy's default), but to allocate such values".

### Task 2: An image's and a curve's wave, a mode a number, no kinds mixed

**Files:** Modify:
- sigpipe: `objects/dispersion.py`; `algorithms/dispersion/{phase_shift,ftan}.py`; `algorithms/picking/dispersion/{curve,lasso}.py`, `tracking/modes.py`; `algorithms/stacking/dispersion/__init__.py`; `algorithms/quality/curve.py`; and every other user of `Mode` (`grep -rn "Mode\b\|\.label\b\|from_label\|WAVE\b" src`): `dataio/dispersion/{modes,picks,plotting}.py`, `dataio/run/origin.py`, `dataio/inversion/{window,line,files,plotting,measuring,forward}.py`, `dataio/petro_model/{files,line}.py`, `algorithms/forward/{surf96,petro}.py`, `algorithms/inversion/{measuring,petro/silex,seismic/data,seismic/mcmc}.py`, `algorithms/presets/resolving.py`, `runs/measuring.py`;
- PAC: `src/masw/api/routers/{dispersion_images,inversion}.py`, `src/masw/io/{dispersion_images,inversion,changes,history,pick_origin}.py`, `src/masw/io/quality/{dispersion,inversion,runs}.py`; the frontend's `DispersionPickingPage.tsx`, `InversionPage.tsx`, `PetroInversionPage.tsx`, `components/{DispersionImageCanvas,PseudoSectionCanvas}.tsx`, `components/viz/{types,DispersionPanel,PickedSection,plots}.tsx`, and a new `components/modes.ts` (`modeName`);
- synthlines `src/synthlines/{lines,dataio/run}.py`; PACo `src/paco/synthetic/workflow_scores.py`; silex's fundamental Rayleigh curve;
- upgrade-runs: `upgrade_runs.py`, `README.md`.

Tests: sigpipe `tests/objects/test_dispersion.py`, `tests/dataio/test_picks.py`, `tests/algorithms/test_{picking,phase_shift,stacking,quality_curve}.py`, `tests/dataio/test_products.py`; PAC `tests/test_api.py`; upgrade-runs `test_upgrade_runs.py`.

**Interfaces:** Produces, in `sigpipe.objects.dispersion`:
- `type WaveType = Literal["rayleigh", "love"]`; `DispersionImage.wave_type`, `DispersionCurve.wave_type: WaveType` and their `velocity_type: VelocityType`, all required; `DispersionCurve.mode: int` (≥ 0); `mode_name(wave_type: WaveType, mode: int) -> str`;
- `PseudoSection.wave_type: WaveType`, `PseudoSection.mode: int`; `pseudo_section(positions, curves, points)` as before, its curves of one wave and one mode, of phase velocities.

Also:
- `dispersion_phase_shift(stream, *, wave_type: WaveType, …)`, `dispersion_ftan(stream, *, wave_type: WaveType, …)`, the wave type required; `curve_from_picks(image, frequencies, velocities, mode: int)`;
- the pickers, the lasso, `dataio.run.origin`, `dataio.dispersion.picks` and `dataio.inversion` on `mode: int`;
- `ComparisonGrids.wave_type`, `ComparisonGrids.mode`;
- the spread file's columns `wave_type,velocity_type,mode,frequency_Hz,p10_m/s,p50_m/s,p90_m/s`; `load_dispersion_spread(folder) -> dict[tuple[WaveType, VelocityType, int], DispersionSpread]`;
- PAC's API: a curve's `wave_type`, `velocity_type` and `mode` (no `label`); the lasso's `mode: int`; `DELETE …/pick/{mode}`, `GET /dispersion_pseudo_section/{folder}/{mode}` and `GET /inversion/pseudo_section_comparison/{folder}/{mode}`; `GET /dispersion_image_modes/{folder} -> list[ModeCountOut]` (`mode`, `window_count`), in place of `/dispersion_image_labels`; a position's picks' `modes: list[int]`; the inversion's request `modes: list[int]`.

- [ ] **Step 1: Write the failing tests.** sigpipe:
  - `test_an_image_and_a_curve_say_their_wave_type_and_velocity_type`: neither made without both (ValidationError naming the missing one); a Love image and a Love group curve saved and loaded as they were.
  - `test_an_image_maker_needs_the_wave_type`: `dispersion_phase_shift` without `wave_type` refused (TypeError).
  - `test_a_wave_sigpipe_does_not_model_is_refused`: "lamb" and "R" refused (ValidationError naming "rayleigh" and "love").
  - `test_a_mode_is_a_number_named_with_its_wave`: `mode_name("rayleigh", 0) == "rayleigh_0"`, `mode_name("love", 2) == "love_2"`; a mode of −1 refused.
  - `test_a_windows_curves_are_of_one_wave_and_one_velocity_type`: a Rayleigh and a Love curve refused, a phase and a group curve refused, two curves of mode 1 refused naming M1.
  - `test_a_section_is_of_one_wave_one_velocity_type_and_one_mode`.
  - `test_a_pseudo_section_says_its_wave_and_mode_and_mixes_none`: curves of two waves, or two modes, refused; its wave and mode its curves'.
  - `test_a_lines_products_hold_one_wave_each_section_under_its_modes_name`: `PseudoSections` and `InversionComparisons` refuse a section under another mode's name, and two waves.
  - `test_a_windows_curves_are_saved_only_of_its_images_kind`: `save_curves` of a Love curve, or a group curve, beside a Rayleigh phase image: ValueError naming both kinds, the file as it was.
  - `test_a_pick_takes_its_images_wave_and_velocity_type`: a Love image (`dispersion_phase_shift(…, wave_type="love")`) lassoed for mode 1 gives a Love phase curve of mode 1.
  - `test_images_of_two_waves_are_not_stacked`; `test_a_curve_is_measured_only_on_an_image_of_its_kind` (`pick_of`); `test_a_comparison_is_of_one_kind` (`grids_of`, a Love predicted section against a Rayleigh picked one).
  - PAC: `test_a_lasso_pick_takes_a_mode_number` (`"label": "R0"` refused, 422; `mode: 1` gives a Rayleigh curve of mode 1); the modes' counts and the positions' picks by number.
  - upgrade-runs: `test_a_run_from_before_2a_is_converted`. A run's picks (`"mode": {"wave": "M", "number": 1}`), an inversion's modelled curves (`"R"`), a truth folder's `curves_M0.json` (then `curves_rayleigh_0.json`), an image and a spread (`mode` "M0") become Rayleigh curves of mode 1 or 0 and a Rayleigh image, the spread's rows `rayleigh,phase,0,…`, every value as it was; a run converted once is left as it is.
- [ ] **Step 2: Run them.** Expected: FAIL (no `wave_type`; `Mode` required).
- [ ] **Step 3: sigpipe.** The objects and their checks, then every user of `Mode` by the grep; the records keyed by `mode_name`. silex checks `wave_type == "rayleigh"`, `mode == 0` and `velocity_type == "phase"`, saying so in words. Then synthlines and PACo on the same.
- [ ] **Step 4: The script for people:** 2a's conversion, as its 1b+ one. In every curve file of a run and of a truth folder, `"mode": {"wave", "number"}` becomes `"wave_type": "rayleigh", "mode": number`; every image file (a window's, a coherence trial's) gets its `wave_type` "rayleigh". A spread CSV gets the columns `wave_type,velocity_type,mode`. The README says so.
- [ ] **Step 5: PAC.** The API on numbers. The lasso asks for the mode as a number (0 the fundamental mode, rayleigh_0), the next free one by default; every label shown is `modeName(waveType, mode)`; the soil column's page takes mode 0. eslint, `tsc -b --force`, the build, and a screenshot of the picking page.
- [ ] **Step 6: Your runs converted:** `df` checked; `cp -a --reflink=always data/output data/output-before-plan2a`; the script for people with `--no-measure` on `data/output`. PAC's API on them answers as before, but for the modes' numbers (`~/tmp/p3/api_dump.py`, compared).
- [ ] **Step 7: Every suite** (`$J/suites.sh sigpipe PAC PACo synthlines silex upgrade-runs`). Expected: all green. Commit each repo: "An image's and a curve's wave named in full (rayleigh, love), as its velocity type; a mode a number, named with its wave (rayleigh_0, love_1); no object or product mixes kinds; Mode and its letters gone; PAC's picks by number".

### Task 3: No default that says what the data are

**Files:**
- Modify: `objects/velocity_model.py`, `objects/petro_model.py` (positions, `Soil`), `algorithms/quality/measures.py` (`shot_s`, `Measure.unit`), `algorithms/inversion/seismic/{mcmc,data}.py` (the Vp/Vs ratio, named in full by the spec's table: `compressional_to_shear_ratio`, an inversion parameter, 1.77 unless chosen, warned above 2.25, the highest ratio its forward model is checked at; PAC's inversion page's field, its sign above it), the mode defaults Task 2 leaves (`comparison_grids`, `invert_window`, `InversionMeasures.modes`, `ProfileSummary.modes`), and every caller in sigpipe, PAC, PACo, synthlines and silex; each `Measure(` its `unit` ("" where a measure has none).
- Test: `tests/test_no_default_says_what_the_data_are.py`.

**Interfaces:** Produces the rule (Decision 10) every later task follows: `mode_velocities`, `eigenfunctions`, `sensitivity_kernels` and the core take `wave_type`, `velocity_type` and `mode` without defaults (Tasks 4–7).

- [ ] **Step 1: Write the failing test** `test_no_default_says_what_the_data_are`: over sigpipe's public functions, methods and objects' fields (walked from `sigpipe`'s modules), none named `wave_type`, `velocity_type`, `mode`, `modes`, `position`, `shot_s`, `compressional_to_shear_ratio`, `coordination_number`, `non_slipping_fraction` or `unit` has a default, but the inversion parameters' ratio; one that tunes a count of modes is named so (`mode_count`, `max_modes`). The failure lists each one found, where.
- [ ] **Step 2: Run it.** Expected: FAIL, listing the found ones (2026-12-06's audit: `VelocityModel.position`, `PetroModel.position`, `Soil.coordination_number`, `Soil.non_slipping_fraction`, `measure_signal`'s and `trace_snrs`' `shot_s`, `inversion_mcmc`'s and `inversion_sampling`'s `Vp_Vs_ratio`, `Measure.unit`, the modes' defaults; `LineRules.modes` (a count) renamed `mode_count`).
- [ ] **Step 3: Remove them**, every caller saying its value: a column its position, a soil its grains, a record its shot time, an inversion its ratio, a measure its unit, a product its mode.
- [ ] **Step 4: Every suite.** Expected: all green, the same numbers (only where a default was, a value is said).
- [ ] **Step 5: Commit** each repo: "No default that says what the data are: a column's position, a soil's grains, a record's shot time, a measure's unit and a product's mode said by whoever makes them; the inversion's Vp/Vs ratio a setting, 1.77 unless chosen, warned above 2.25, the highest checked".

### Task 4: sigpipe-core 0.3.0: dispersion named in full, in SI units; Love waves located; group velocities as surf96

**Files:** Create `sigpipe/tests/algorithms/disba_reference.py`, `disba_reference.json`; delete `surf96_reference.json`. Modify `core/src/{lib,surf96,thin_layers}.rs`, `core/sigpipe_core.pyi`, `core/{Cargo.toml,pyproject.toml}` (0.3.0), `sigpipe/pyproject.toml` (`sigpipe-core==0.3.0`), the core's Python callers (`algorithms/forward/{surf96,petro}.py`, `algorithms/inversion/seismic/data.py`, `algorithms/dispersion/phase_shift.py`), tests `tests/algorithms/test_{inversion_surf96,thin_layers,core_located,core_count}.py`.

**Interfaces:** Produces (sigpipe_core, m, m/s, kg/m³, periods in s; `WaveType = Literal["rayleigh", "love"]`, `VelocityType = Literal["phase", "group"]`):
- `mode_curves(periods, thicknesses, compressional_velocities, shear_velocities, densities, max_mode, *, wave_type, velocity_type, velocity_step=5.0, thread_count=1) -> (max_mode + 1, periods)`, NaN where a mode does not exist;
- `located_curves(periods, …, max_mode, *, wave_type, velocity_type, velocity_step=5.0)`: the same shape, periods increasing;
- `thin_layer_curves(periods, …, max_mode, *, wave_type, velocity_type, accuracy=1e-4)`;
- `period_equation(period, phase_velocity, thicknesses, …, *, wave_type) -> float`;
- `phase_dispersion` and `DispersionError` stay until Task 6, renamed alike.

- [ ] **Step 1: The reference values.** Write `disba_reference.py` (Decision 9; disba's `PhaseDispersion`, `GroupDispersion`, `Ellipticity`, `EigenFunction`, `PhaseSensitivity`, `GroupSensitivity` in km, converted to SI; a module docstring saying how it was run), run it: `$J/disba-venv/bin/python tests/algorithms/disba_reference.py`. Its phase velocities equal surf96_reference.json's to 1e-9 relative (checked, then that file deleted, its tests on the new one).
- [ ] **Step 2: Write the failing tests.** Rust, in surf96.rs: `love_roots_located_are_the_counts` (both models of `layered()` and a soft layer); `a_half_space_group_velocity_is_its_phase_velocity`; `the_group_formula_is_surf96s` (c₁ = 0.2, c₂ = 0.21 at t = 0.1: U by hand). Python (renamed from test_inversion_surf96.py: `test_core_dispersion.py`):
  - `test_phase_velocities_are_disbas` (both waves, modes 0–2, rtol 2 × TOLERANCE);
  - `test_group_velocities_are_disbas` (rtol 1e-4);
  - `test_located_curves_are_the_counts_for_both_waves`;
  - `test_thin_layer_group_velocities_are_the_counts` (rtol 1e-3);
  - `test_a_cut_off_mode_is_missing_below_its_cutoff_for_both_velocity_types`;
  - `test_the_core_takes_any_float_array` (float32 and lists);
  - `test_the_core_answers_in_si_units` (a half-space's Rayleigh wave √(2 − 2/√3) × 300 m/s).
- [ ] **Step 3: Run them.** `cd core && cargo test` and the Python tests (on the 0.2.0 core). Expected: FAIL (no Love located, no group, km units).
- [ ] **Step 4: The core.** `Isolated` takes the wave: its count is `modes_below`, or for Love waves `love_propagation`'s half-turns. That count must be 0 below mode 0: a Rust test asserts it. Its period equation and refinement are the wave's. `located_curves` replaces `rayleigh_phase`'s Rayleigh-only one. `group_velocities(periods, phase)` holds the formula (Decision 3) for the count, the thin layers and the located search. The bindings follow Decision 2; units are converted at the binding.
- [ ] **Step 5: The callers.** surf96.py and petro.py call the renamed API in SI units with the same results (their public functions unchanged until Task 6); data.py calls `located_curves`; phase_shift.py the renamed phase shift. `$J/core.sh` builds and installs the core. Expected: every test green, the reference's numbers unchanged.
- [ ] **Step 6: Every suite**, then commit sigpipe: "sigpipe-core 0.3.0: dispersion in m, m/s and kg/m3, named in full; Love waves located as Rayleigh waves are; group velocities as surf96 computes them; disba's reference values".

### Task 5: sigpipe-core: each mode's eigenfunctions

**Files:** Create `core/src/eigen.rs`; modify `core/src/lib.rs`, `core/sigpipe_core.pyi`. Test: `sigpipe/tests/algorithms/test_core_eigenfunctions.py`, Rust tests in eigen.rs.

**Interfaces:** Produces `eigenfunctions(period, thicknesses, compressional_velocities, shear_velocities, densities, mode, *, wave_type, velocity_step=5.0) -> tuple[float, NDArray] | None`. It gives the phase velocity (m/s), and a row per layer at its top: Rayleigh waves' (horizontal displacement, vertical displacement, vertical stress, horizontal stress), Love waves' (displacement, stress); stresses in Pa. None where the mode does not exist.

- [ ] **Step 1: Write the failing tests.**
  - Rust: `a_poisson_half_space_has_its_known_ellipticity` (|ur/uz| at the surface 0.6812, rtol 1e-4); `love_eigenfunctions_of_a_layer_over_a_half_space_hold_no_stress_at_the_surface`.
  - Python: `test_eigenfunctions_are_disbas`: both waves, modes 0 and 1, the reference's three periods, each column within 1e-4 of its largest value; stresses against disba's × 10⁶.
  - Python: `test_a_fluid_layer_is_refused` (ValueError naming it).
- [ ] **Step 2: Run them.** Expected: FAIL (no `eigenfunctions`).
- [ ] **Step 3: Port disba's `_swegn96.py`** into eigen.rs (`evalg`, `varl`, `varsv`, `hskl`, `hska`, `dnka`, `shup`, `svup`, `svdown`, `shfunc`, `svfunc`), without its water-layer branches. The root comes from the count (`mode_curves`' at the period), and the module's head carries disba's and CPS's licence notice (as surf96.rs does).
- [ ] **Step 4: Run them**, `cargo clippy`, `$J/core.sh`. Expected: PASS.
- [ ] **Step 5: Commit**: "sigpipe-core: each mode's eigenfunctions as CPS computes them (disba's port), in Pa".

### Task 6: sigpipe's dispersion forward; a soil column through its elastic column

**Files:** Create `src/sigpipe/algorithms/forward/dispersion.py`. Modify:
- `objects/dispersion.py` (`Eigenfunctions`), `objects/velocity_model.py` (`from_shear_velocities`), `algorithms/forward/rock_physics.py` (`elastic`, `soil_dispersion`);
- the users: `algorithms/inversion/{registry,measuring}.py`, `algorithms/inversion/seismic/mcmc.py`, `transformers/forward.py`, `dataio/inversion/{forward,plotting}.py`, `dataio/petro_model/window.py`, `algorithms/inversion/petro/silex_catalog.py`;
- synthlines `src/synthlines/algorithms/modes.py`, silex `src/silex/generation.py`;
- the core: `phase_dispersion` and `DispersionError` removed.

Delete `algorithms/forward/{surf96,petro}.py`. Tests: create `tests/algorithms/test_forward_dispersion.py` and `test_forward_soil.py` (absorbing `test_model_modes.py` and `test_petro_forward.py`); update `tests/transformers/test_forward_transformer.py`, synthlines `tests/algorithms/test_modes.py`, silex's.

**Interfaces:** Consumes Tasks 2–5. Produces, in `forward/dispersion.py` (`WaveType`, `Method = Literal["count", "thin_layers"]`, `PARAMETER_STEP = 0.025`; `KernelParameter = Literal["shear_velocities", "compressional_velocities", "densities", "thicknesses"]`):
- `mode_velocities(model: VelocityModel, frequencies, *, wave_type, velocity_type, mode_count=1, method="count", thread_count=1) -> np.ndarray`: (mode_count, frequencies) m/s, NaN where a mode does not exist, frequencies in any order;
- `dispersion(…the same…) -> DispersionCurves | None`: each mode's curve where it exists, of the `wave_type` and `velocity_type` asked, its `mode` the number, `UNKNOWN_ACQUISITION`; None where no mode exists;
- `ellipticities(model, frequencies, mode=0) -> np.ndarray`: H/V (ur/uz at the surface), NaN where the mode does not exist;
- `eigenfunctions(model, frequency, *, wave_type, mode) -> Eigenfunctions | None`;
- `sensitivity_kernels(model, frequencies, parameter: KernelParameter, *, wave_type, velocity_type, mode) -> np.ndarray` (frequencies, layers), as Decision 8.

Also produced:
- `Eigenfunctions(Model)`: `frequency`, `wave_type`, `mode: int`, `phase_velocity`, `depths`, `horizontal_displacements`, `horizontal_stresses`, `vertical_displacements | None`, `vertical_stresses | None` (None for Love waves).
- `VelocityModel.from_shear_velocities(thicknesses, shear_velocities, compressional_to_shear_ratio, *, shear_velocity_stds=None, position=…) -> VelocityModel`.
- `elastic(model: PetroModel, *, depth_step=0.01, constants=RockPhysics()) -> VelocityModel`: its rock physics' profile as layers over its substratum, as `_layer_arrays` paired them.
- `soil_dispersion(model: PetroModel, frequencies, *, depth_step, min_depth_step, constants) -> DispersionCurve`: mode 0's phase velocities with the column at `depth_step`, a tenth of it while mode 0 lacks a frequency, down to `min_depth_step`. It gives the frequencies found, ValueError where none.

- [ ] **Step 1: Write the failing tests.**
  - `test_dispersion_curves_are_disbas`: both waves, both velocity types, modes 0–2, on `from_shear_velocities` models.
  - `test_dispersion_leaves_out_where_a_mode_does_not_exist`.
  - `test_ellipticities_are_disbas` (rtol 1e-4).
  - `test_eigenfunctions_hold_their_columns_by_wave`.
  - `test_sensitivity_kernels_are_disbas`: each parameter, both waves, both velocity types, atol 1e-3 of the largest.
  - `test_a_love_wave_is_blind_to_compressional_velocities`.
  - `test_a_model_from_shear_velocities_holds_gardners_densities`.
  - `test_a_soil_columns_curve_is_its_elastic_columns`, and `test_a_soil_column_is_resolved_by_a_finer_step` (the old `fwd_petro_resolved` cases).
  - The forward transformer's on the new names.
  - synthlines' `test_modes.py`: the same velocities as before, and the grid group velocities unchanged.
- [ ] **Step 2: Run them.** Expected: FAIL (no module).
- [ ] **Step 3: Write `dispersion.py`, `Eigenfunctions`, `from_shear_velocities`, `elastic`, `soil_dispersion`.** Move every user: each `fwd_seismic_phase` or `model_modes` call becomes `mode_velocities` or `dispersion`, an inversion's model forward-modelled on its own columns. `transformers.forward.Forward`'s parameters: `frequencies`, `mode`, `wave_type`, `velocity_type`, `method`, `depth_step`, `constants`. `FORWARD_METHODS` and `fwd_function` go, and so does `fwd_petro_all_modes`. Then the core's `phase_dispersion` and `DispersionError`, with every catch.
- [ ] **Step 4: Run them**, then every suite. Expected: all green; synthlines' records the same bits (its suite's pinned values).
- [ ] **Step 5: Commit** sigpipe, synthlines, silex: "One dispersion function for every curve (Rayleigh or Love, phase or group, every mode), with ellipticities, eigenfunctions and sensitivity kernels; a soil column's curves those of its elastic column; surf96.py and petro.py gone".

### Task 7: Every kind of curve inverted

**Files:** Modify:
- the core: `core/src/{data,lib,transdimensional,dream}.rs`, `core/sigpipe_core.pyi`;
- sigpipe: `algorithms/inversion/seismic/{data,transdimensional,dream,mcmc}.py`, `base/inversion.py`, `algorithms/inversion/measuring.py` (`mode_checks`), `dataio/inversion/{files,plotting,window}.py`;
- PAC `src/masw/io/quality/inversion.py`.

Tests: `tests/algorithms/test_inversion_kinds.py` (new), updated `test_inversion_mcmc.py`, `test_inversion_measuring.py`, PAC `tests/test_quality.py`.

**Interfaces:** Consumes Task 6's `mode_velocities`. Produces:
- core `Curve = tuple[WaveType, VelocityType, int, periods, velocities, velocity_stds]`;
- `predicted_velocities(curves, thicknesses, shear_velocities, compressional_to_shear_ratio) -> list[NDArray] | None` (data.rs's forward, its group velocities from `located_curves` at the shifted periods);
- the samplers' parameters and keys in full (`min_shear_velocity`, `max_shear_velocity`, `min_depth`, `max_depth`, `max_layer_count`, `min_shear_velocity_ratio`, `compressional_to_shear_ratio`, `min_noise`, `max_noise`, `min_thickness`, `iteration_count`, `burn_in_count`, `temperature_count`, `max_temperature`, `chain_count`; keys `layer_counts`, `shear_velocities`, `noise_factors`, `exchanges`, `best_shear_velocities`…; the moves' labels kept, Decision 7);
- data.py's `Curve` with `wave_type` and `velocity_type`;
- `InversionResult.predicted_velocities: tuple[Array, ...]`, a row per inverted curve, in its order;
- the inversion's curves one of each kind: (wave, velocity type, mode);
- the fit figure a panel per wave and velocity type it holds, titled by them ("Rayleigh waves, phase velocities"), its modes named by `mode_name` (rayleigh_0, love_1…).

- [ ] **Step 1: Write the failing tests.**
  - `test_each_curve_is_inverted_as_its_own_wave`: a Rayleigh and a Love curve of mode 0, each predicted as its wave.
  - `test_an_inversion_takes_one_curve_of_each_kind`: two curves of one wave, velocity type and mode refused, naming them.
  - `test_a_love_and_a_group_curve_recover_their_ground`: the "three layers" reference model's Love mode 0 phase velocities and Rayleigh mode 0 group velocities, the fixed layering's chains seeded and short; median shear velocities within 10 % of the model's in the depths the curves resolve.
  - `test_the_predicted_velocities_are_the_dispersion_functions`: core against `mode_velocities` for each kind, rtol 1e-5.
  - `test_rayleigh_phase_chains_are_the_same_bits`: a seeded chain on mode 0 phase curves equal to the one pinned before this task.
  - `test_mode_checks_predict_each_curve_as_its_kind`.
  - `test_a_phase_and_a_group_curve_of_one_mode_are_saved_apart`.
  - PAC: a window's group curve shows its own spread.
- [ ] **Step 2: Run them.** Expected: FAIL (group curves refused, no kinds in the core).
- [ ] **Step 3: The core's curves of every kind, then sigpipe's samplers and results, then PAC.** Every unsaved name of these modules in full (`vs`, `vp_vs`, `thickness`, `d`, `a`, `b`, `r`, `fs`, `sigma`, `n_points`…).
- [ ] **Step 4: Every suite**, `$J/core.sh` first. Expected: all green; the pinned chains the same bits.
- [ ] **Step 5: Commit** sigpipe, PAC: "Every kind of curve inverted, one of each: each predicted as its own wave and velocity type, its spread saved by its kind; the samplers named in full".

### Task 8: The same numbers and times

- [ ] **Step 1:** `CODE= ~/tmp/p3/make.sh after-2a` detached (`setsid nohup`), with `df` checked first (14 GB).
- [ ] **Step 2:** `~/tmp/p3/compare.sh after-1bplus after-2a`, after-1bplus's twin converted by the script for people first (as 1b's), with `same_outputs.py`'s tolerance relative 1e-6 (`--rtol`, added if missing) for the floats now float64. Expected: every part equal at that tolerance. Each difference beyond it is named, with its cause (a near tie in a pick, an accept in a chain), in the ledger.
- [ ] **Step 3:** The times side by side. Expected: inversions, sections and lines within 5 %.
- [ ] **Step 4:** Your runs (converted in Task 2): PAC's API on `data/output` (`~/tmp/p3/api_dump.py`) answers as after Task 2; the script for people's suite green.

### Task 9: Records and review

- [ ] TASKS.md's 2a line; REPOS.md (sigpipe-core 0.3.0, your release before sigpipe's push); the ledger's rulings; the final self-review against this plan and the spec; the workspace deleted.
