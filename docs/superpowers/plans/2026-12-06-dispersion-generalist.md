# Plan 2a: dispersion generalist, every kind of curve inverted, the floats' rule, names in full

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** sigpipe models every dispersion curve disba models (Rayleigh and Love waves, phase and group velocities, every mode, with their ellipticity, eigenfunctions and sensitivity kernels), a soil column's through its elastic column, and its MCMC inverts every such curve; float64 everywhere but the large sampled values; every name of this code in full.

**Architecture:** sigpipe-core 0.3.0 finds the roots: its count and its located search (the samplers') for both waves, a group velocity at its own period from the phase velocities at period / (1 ± 0.025) as surf96 computes it, each mode's eigenfunctions as CPS's sregn96/slegn96 (disba's port), and the samplers' curves of any kind; its Python API in m, m/s and kg/m³, named in full. sigpipe's `algorithms/forward/dispersion.py` gives them as arrays and objects, the kernels by disba's finite differences; `rock_physics.elastic` makes a soil column the `VelocityModel` the one dispersion function takes. Each object's field annotation sets its float type.

**Tech Stack:** Rust (pyo3 0.30, numpy 0.30, maturin), Python 3.14, numpy, pydantic; disba 0.7.0 once, in a scratch venv, for the reference values.

**Spec:** `sigpipe/docs/superpowers/specs/2026-12-05-sigpipe-sdk-design.md`: The objects (Floats), The algorithms (Forward models, Inversions), Names, Order 2a, Checks, Left to the builder.

## Decisions

1. **Floats.** The float32 fields: `Stream.xt`, `DispersionImage.energies`, `Beam.xy_map` (the values). Every other float field `Float64Array`, the axes too (`Stream.ts`, an image's frequencies and velocities, a beam's `xs`, `ys`), the curves too. Algorithms write no `float32`, `float64` or `.astype` of a float, except to allocate float32 values (a record, an image, or an array multiplied into a record, which would otherwise make it float64), and the torch tensors (Silex, beamforming).
2. **sigpipe-core 0.3.0's API**, named by the spec's table, in SI units, converted to CPS's km, km/s and g/cm³ inside: `thickness, vp, vs, rho` → `thicknesses, compressional_velocities, shear_velocities, densities`; `dc` (km/s) → `velocity_step` (m/s, 5.0); `c` → `phase_velocity`; `threads` → `thread_count`; `rayleigh_phase` → `located_curves`, for both waves, NaN where a mode does not exist; `FINE_DC` → `FINE_VELOCITY_STEP` (m/s); `THIN_LAYER_VS_FRACTION` → `THIN_LAYER_SHEAR_VELOCITY_FRACTION`; new `GROUP_PERIOD_STEP = 0.025`; the phase shift's `fs, vs, x0, dx, xf, held` → `frequencies, velocities, first_offset, receiver_spacing, spectra`; the samplers' parameters and returned keys (Task 5). It takes any float array (numpy's `PyArrayLike1<f64, AllowTypeChange>`).
3. **A group velocity** (surf96's, disba's): U = (1/t₁ − 1/t₂) / ((1/t₁)/c₁ − (1/t₂)/c₂), with c₁, c₂ the phase velocities at t₁ = t / (1 + 0.025) and t₂ = t / (1 − 0.025). It is NaN where either does not exist. One function in the core serves the count, the thin layers and the located search. synthlines' records keep their own group velocities until 2b (`_grid_group_velocities`, moved from surf96 into its `modes.py`): differentiated along the record's frequencies, of attenuated phase velocities. 2b's survey asks whether they switch to the core's.
4. **A missing mode** is NaN in an array. A curve object holds only the frequencies where its mode exists, and a mode found nowhere gives no curve. `phase_dispersion`, `DispersionError`, `by_period` and every catch of the error go.
5. **A curve's wave**, from its `Mode.wave`: "R", and "M" (the pickers' label), are Rayleigh's; "L" is Love's; any other refused, named (ValueError).
6. **A `VelocityModel`'s dispersion takes its own columns.** A model from shear velocities alone is `VelocityModel.from_shear_velocities(thicknesses, shear_velocities, compressional_to_shear_ratio)`: Vp = ratio × Vs, density 0.32 × Vp + 770 kg/m³. That replaces `vp_rho_from_vs`, the forward's Vp/Vs option and data.py's copy of it; the samplers in Rust keep their own (data.rs).
7. **Waiting for 1d:** the inversion's saved settings and results named in full, with their files converted: `InversionParameters`, `VsLayer`…, `InversionResult.n_layers`, the samples' names (vs1, thick1), the moves' labels, `LayeredSamples.vs`, the CSV files. 2a changes only what generality forces. `InversionResult.dpred` (in memory) becomes `predicted_velocities`, one per inverted curve. The spread file gains a `velocity_type` column, and a file without it reads as phase.
8. **Kernels** as disba's srfker96: each layer's parameter divided by 1.025, the curve again, kernel = (v′ − v) / (p′ − p) per layer (m/s per the parameter's unit). The half-space's thickness kernel is 0, and so is a Love wave's to the compressional velocities. **Eigenfunctions** as CPS normalizes them, at the layers' tops, stresses in Pa (CPS's × 10⁶). No fluid layer (the `VelocityModel` has none): the core refuses a shear velocity of 0.
9. **disba's reference values:** `sigpipe/tests/algorithms/disba_reference.py`, run once in the scratch venv with disba 0.7.0, writes `disba_reference.json`, replacing `surf96_reference.json`. Models: surf96_reference's four, with each layer's Vp = 1.77 Vs and density 0.32 Vp + 770 kg/m³, and "a soft layer" (Vs 300, 150, 450 m/s over 3, 4 m and the half-space). Each holds the phase and group velocities of modes 0–2 for both waves at its 12 periods; ellipticities of M0 and M1; the eigenfunctions of modes 0 and 1 for both waves at periods 0.02, 0.05 and 0.1 s; the kernels of M0 for both waves and both velocity types at those periods, to the four parameters. Names in full.

## Global Constraints

- Every repo on agent/workflow (synthlines on main), in place, inline, no subagents; commits local, without a trailer.
- `UV_NO_SYNC=1` always. The core is built once a change into one wheel and installed into the sigpipe, PAC, PACo and synthlines venvs (`$J/core.sh`; silex runs on sigpipe's venv).
- After each task: every repo's suite green, pyright 0 and ruff clean (`$J/suites.sh sigpipe PAC PACo synthlines silex upgrade-runs`); the core's `cargo test` and `cargo clippy --all-targets -- -D warnings`.
- Names by the spec's table, digits grouped by thousands with `_`.
- disba is no dependency of any repo.
- The same numbers as P2 after 1b+ at float32's rounding where a float32 went (the spec's Left to the builder). Inversions, sections and lines within 5 % of their time.

## Review Focus

1. A higher mode with its cutoff inside the band: NaN below it in an array, its curve holding only where it exists, its group velocity NaN where a shifted period lacks it (Task 2, `test_a_cut_off_mode_is_missing_below_its_cutoff_for_both_velocity_types`).
2. A pick labelled M inverted as a Rayleigh wave's; a curve labelled SH refused by name (Task 5, `test_each_curve_is_inverted_as_its_own_wave`).
3. A window with a phase and a group curve of one mode: each predicted, its spread saved and read apart (Task 5, `test_a_phase_and_a_group_curve_of_one_mode_are_saved_apart`).
4. Files saved before: float32 curves and axes, spread files without a velocity type, read as before (Task 1, `test_an_image_saved_with_float32_axes_loads_float64_axes`; Task 5, `test_a_spread_saved_before_reads_as_phase`).
5. Love waves under a soft layer: the located roots the count's (Task 2, `test_located_curves_are_the_counts_for_both_waves`).

---

### Task 1: The floats, each object's own type

**Files:** Modify sigpipe `objects/{dispersion,velocity_model,petro_model,acquisition}.py`, `base/{stream,beamforming}.py`, the casts in `algorithms/` and `dataio/` (grep list in Step 3), `runs/measuring.py`; PAC `src/masw/api/routers/dispersion_images.py`; PACo `src/paco/synthetic/scoring.py`; synthlines `src/synthlines/{algorithms/specfem,transformers/perturbing,transformers/modelling,lines,dataio/run,app/server}.py`; silex `src/silex/{data,decoding}.py` (torch: kept). Test: `sigpipe/tests/objects/test_floats.py`.

**Interfaces:** Produces: `DispersionCurve`'s arrays, an image's and a beam's axes, `Stream.ts` float64; the values float32 as before.

- [ ] **Step 1: Write the failing tests** in `tests/objects/test_floats.py`:
  - `test_a_curve_holds_float64_whatever_it_is_given`: float32 frequencies, velocities and stds give float64 arrays, equal by value.
  - `test_an_image_holds_float32_energies_on_float64_axes`, `test_a_record_holds_float32_amplitudes_at_float64_times`, `test_a_beam_holds_float32_powers_on_float64_axes`.
  - `test_an_image_saved_with_float32_axes_loads_float64_axes`: an image file whose axes h5py wrote as float32 loads them float64, equal by value.
  - `test_sections_and_acquisitions_hold_float64`: a `VelocitySection`'s grid, a `PetroSection`'s, a pseudo-section's arrays, an acquisition's positions.
- [ ] **Step 2: Run them.** `cd sigpipe && .venv/bin/python -m pytest tests/objects/test_floats.py -q`. Expected: FAIL (float32).
- [ ] **Step 3: The annotations, then every cast.** `grep -rn "float32\|float64" src/sigpipe` and each other repo's src: a cast goes, unless it allocates float32 values (Decision 1) or a torch tensor. Tests asserting float32 on what is now float64 follow, along with the comments on float32's precision (`algorithms/quality/curve.py`).
- [ ] **Step 4: The rule holds.** The same grep lists only the `Float32Array` fields, the allocations of values and torch. Every suite: `$J/suites.sh sigpipe PAC PACo synthlines silex upgrade-runs`. Expected: all green, pyright 0.
- [ ] **Step 5: Commit** each repo: "The floats, each object's own: float32 for a record's amplitudes, an image's energies and a beam's powers; float64 for everything else, their axes too; no algorithm writes one (numpy's default), but to allocate such values".

### Task 2: sigpipe-core 0.3.0: dispersion named in full, in SI units; Love waves located; group velocities as surf96

**Files:** Create `sigpipe/tests/algorithms/disba_reference.py`, `disba_reference.json`; delete `surf96_reference.json`. Modify `core/src/{lib,surf96,thin_layers}.rs`, `core/sigpipe_core.pyi`, `core/{Cargo.toml,pyproject.toml}` (0.3.0), `sigpipe/pyproject.toml` (`sigpipe-core==0.3.0`), the core's Python callers (`algorithms/forward/{surf96,petro}.py`, `algorithms/inversion/seismic/data.py`, `algorithms/dispersion/phase_shift.py`), tests `tests/algorithms/test_{inversion_surf96,thin_layers,core_located,core_count}.py`.

**Interfaces:** Produces (sigpipe_core, m, m/s, kg/m³, periods in s; `Wave = Literal["rayleigh", "love"]`, `VelocityType = Literal["phase", "group"]`):
- `mode_curves(periods, thicknesses, compressional_velocities, shear_velocities, densities, max_mode, wave="rayleigh", velocity_type="phase", velocity_step=5.0, thread_count=1) -> (max_mode + 1, periods)`, NaN where a mode does not exist;
- `located_curves(periods, …, max_mode, wave="rayleigh", velocity_type="phase", velocity_step=5.0)`: the same shape, periods increasing;
- `thin_layer_curves(periods, …, max_mode, wave="rayleigh", velocity_type="phase", accuracy=1e-4)`;
- `period_equation(period, phase_velocity, thicknesses, …, wave="rayleigh") -> float`;
- `phase_dispersion` and `DispersionError` stay until Task 4, renamed alike.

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
- [ ] **Step 4: The core.** `Isolated` takes the wave: its count is `modes_below`, or for Love waves `love_propagation`'s half-turns. That count must be 0 below M0: a Rust test asserts it. Its period equation and refinement are the wave's. `located_curves` replaces `rayleigh_phase`'s Rayleigh-only one. `group_velocities(periods, phase)` holds the formula (Decision 3) for the count, the thin layers and the located search. The bindings follow Decision 2; units are converted at the binding.
- [ ] **Step 5: The callers.** surf96.py and petro.py call the renamed API in SI units with the same results (their public functions unchanged until Task 4); data.py calls `located_curves`; phase_shift.py the renamed phase shift. `$J/core.sh` builds and installs the core. Expected: every test green, the reference's numbers unchanged.
- [ ] **Step 6: Every suite**, then commit sigpipe: "sigpipe-core 0.3.0: dispersion in m, m/s and kg/m3, named in full; Love waves located as Rayleigh waves are; group velocities as surf96 computes them; disba's reference values".

### Task 3: sigpipe-core: each mode's eigenfunctions

**Files:** Create `core/src/eigen.rs`; modify `core/src/lib.rs`, `core/sigpipe_core.pyi`. Test: `sigpipe/tests/algorithms/test_core_eigenfunctions.py`, Rust tests in eigen.rs.

**Interfaces:** Produces `eigenfunctions(period, thicknesses, compressional_velocities, shear_velocities, densities, mode, wave="rayleigh", velocity_step=5.0) -> tuple[float, NDArray] | None`. It gives the phase velocity (m/s), and a row per layer at its top: Rayleigh waves' (horizontal displacement, vertical displacement, vertical stress, horizontal stress), Love waves' (displacement, stress); stresses in Pa. None where the mode does not exist.

- [ ] **Step 1: Write the failing tests.**
  - Rust: `a_poisson_half_space_has_its_known_ellipticity` (|ur/uz| at the surface 0.6812, rtol 1e-4); `love_eigenfunctions_of_a_layer_over_a_half_space_hold_no_stress_at_the_surface`.
  - Python: `test_eigenfunctions_are_disbas`: both waves, modes 0 and 1, the reference's three periods, each column within 1e-4 of its largest value; stresses against disba's × 10⁶.
  - Python: `test_a_fluid_layer_is_refused` (ValueError naming it).
- [ ] **Step 2: Run them.** Expected: FAIL (no `eigenfunctions`).
- [ ] **Step 3: Port disba's `_swegn96.py`** into eigen.rs (`evalg`, `varl`, `varsv`, `hskl`, `hska`, `dnka`, `shup`, `svup`, `svdown`, `shfunc`, `svfunc`), without its water-layer branches. The root comes from the count (`mode_curves`' at the period), and the module's head carries disba's and CPS's licence notice (as surf96.rs does).
- [ ] **Step 4: Run them**, `cargo clippy`, `$J/core.sh`. Expected: PASS.
- [ ] **Step 5: Commit**: "sigpipe-core: each mode's eigenfunctions as CPS computes them (disba's port), in Pa".

### Task 4: sigpipe's dispersion forward; a soil column through its elastic column

**Files:** Create `src/sigpipe/algorithms/forward/dispersion.py`. Modify:
- `objects/dispersion.py` (`Eigenfunctions`), `objects/velocity_model.py` (`from_shear_velocities`), `algorithms/forward/rock_physics.py` (`elastic`, `soil_dispersion`);
- the users: `algorithms/inversion/{registry,measuring}.py`, `algorithms/inversion/seismic/mcmc.py`, `transformers/forward.py`, `dataio/inversion/{forward,plotting}.py`, `dataio/petro_model/window.py`, `algorithms/inversion/petro/silex_catalog.py`;
- synthlines `src/synthlines/algorithms/modes.py`, silex `src/silex/generation.py`;
- the core: `phase_dispersion` and `DispersionError` removed.

Delete `algorithms/forward/{surf96,petro}.py`. Tests: create `tests/algorithms/test_forward_dispersion.py` and `test_forward_soil.py` (absorbing `test_model_modes.py` and `test_petro_forward.py`); update `tests/transformers/test_forward_transformer.py`, synthlines `tests/algorithms/test_modes.py`, silex's.

**Interfaces:** Consumes Tasks 2–3. Produces, in `forward/dispersion.py` (`Wave`, `Method = Literal["count", "thin_layers"]`, `PARAMETER_STEP = 0.025`; `KernelParameter = Literal["shear_velocities", "compressional_velocities", "densities", "thicknesses"]`):
- `mode_velocities(model: VelocityModel, frequencies, wave="rayleigh", velocity_type="phase", mode_count=1, method="count", thread_count=1) -> np.ndarray`: (mode_count, frequencies) m/s, NaN where a mode does not exist, frequencies in any order;
- `dispersion(…the same…) -> DispersionCurves | None`: each mode's curve where it exists, `Mode("R" or "L", n)`, its `velocity_type`, `UNKNOWN_ACQUISITION`; None where no mode exists;
- `ellipticities(model, frequencies, mode=0) -> np.ndarray`: H/V (ur/uz at the surface), NaN where the mode does not exist;
- `eigenfunctions(model, frequency, wave="rayleigh", mode=0) -> Eigenfunctions | None`;
- `sensitivity_kernels(model, frequencies, parameter: KernelParameter, wave="rayleigh", velocity_type="phase", mode=0) -> np.ndarray` (frequencies, layers), as Decision 8.

Also produced:
- `Eigenfunctions(Model)`: `frequency`, `mode: Mode`, `phase_velocity`, `depths`, `horizontal_displacements`, `horizontal_stresses`, `vertical_displacements | None`, `vertical_stresses | None` (None for Love waves).
- `VelocityModel.from_shear_velocities(thicknesses, shear_velocities, compressional_to_shear_ratio, *, shear_velocity_stds=None, position=…) -> VelocityModel`.
- `elastic(model: PetroModel, *, depth_step=0.01, constants=RockPhysics()) -> VelocityModel`: its rock physics' profile as layers over its substratum, as `_layer_arrays` paired them.
- `soil_dispersion(model: PetroModel, frequencies, *, depth_step, min_depth_step, constants) -> DispersionCurve`: M0's phase velocities with the column at `depth_step`, a tenth of it while M0 lacks a frequency, down to `min_depth_step`. It gives the frequencies found, ValueError where none.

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
- [ ] **Step 3: Write `dispersion.py`, `Eigenfunctions`, `from_shear_velocities`, `elastic`, `soil_dispersion`.** Move every user: each `fwd_seismic_phase` or `model_modes` call becomes `mode_velocities` or `dispersion`, an inversion's model forward-modelled on its own columns. `transformers.forward.Forward`'s parameters: `frequencies`, `mode`, `wave`, `velocity_type`, `method`, `depth_step`, `constants`. `FORWARD_METHODS` and `fwd_function` go, and so does `fwd_petro_all_modes`. Then the core's `phase_dispersion` and `DispersionError`, with every catch.
- [ ] **Step 4: Run them**, then every suite. Expected: all green; synthlines' records the same bits (its suite's pinned values).
- [ ] **Step 5: Commit** sigpipe, synthlines, silex: "One dispersion function for every curve (Rayleigh or Love, phase or group, every mode), with ellipticities, eigenfunctions and sensitivity kernels; a soil column's curves those of its elastic column; surf96.py and petro.py gone".

### Task 5: Every kind of curve inverted

**Files:** Modify:
- the core: `core/src/{data,lib,transdimensional,dream}.rs`, `core/sigpipe_core.pyi`;
- sigpipe: `algorithms/inversion/seismic/{data,transdimensional,dream,mcmc}.py`, `base/inversion.py`, `algorithms/inversion/measuring.py` (`mode_checks`), `dataio/inversion/{files,plotting,window}.py`;
- PAC `src/masw/io/quality/inversion.py`.

Tests: `tests/algorithms/test_inversion_kinds.py` (new), updated `test_inversion_mcmc.py`, `test_inversion_measuring.py`, PAC `tests/test_quality.py`.

**Interfaces:** Consumes Task 4's `mode_velocities`. Produces:
- core `Curve = tuple[Wave, VelocityType, int, periods, velocities, velocity_stds]`;
- `predicted_velocities(curves, thicknesses, shear_velocities, compressional_to_shear_ratio) -> list[NDArray] | None` (data.rs's forward, its group velocities from `located_curves` at the shifted periods);
- the samplers' parameters and keys in full (`min_shear_velocity`, `max_shear_velocity`, `min_depth`, `max_depth`, `max_layer_count`, `min_shear_velocity_ratio`, `compressional_to_shear_ratio`, `min_noise`, `max_noise`, `min_thickness`, `iteration_count`, `burn_in_count`, `temperature_count`, `max_temperature`, `chain_count`; keys `layer_counts`, `shear_velocities`, `noise_factors`, `exchanges`, `best_shear_velocities`…; the moves' labels kept, Decision 7);
- data.py's `Curve` with `wave` and `velocity_type`;
- `InversionResult.predicted_velocities: tuple[Array, ...]`, a row per inverted curve, in its order;
- `load_dispersion_spread(folder) -> dict[tuple[str, VelocityType], DispersionSpread]`.

- [ ] **Step 1: Write the failing tests.**
  - `test_each_curve_is_inverted_as_its_own_wave`: R and M Rayleigh's, L Love's, SH refused naming it.
  - `test_a_love_and_a_group_curve_recover_their_ground`: the "three layers" reference model's L0 phase and R0 group curves, the fixed layering's chains seeded and short; median shear velocities within 10 % of the model's in the depths the curves resolve.
  - `test_the_predicted_velocities_are_the_dispersion_functions`: core against `mode_velocities` for each kind, rtol 1e-5.
  - `test_rayleigh_phase_chains_are_the_same_bits`: a seeded chain on M0 phase curves equal to the one pinned before this task.
  - `test_mode_checks_predict_each_curve_as_its_kind`.
  - `test_a_phase_and_a_group_curve_of_one_mode_are_saved_apart`.
  - `test_a_spread_saved_before_reads_as_phase`.
  - PAC: a window's group curve shows its own spread.
- [ ] **Step 2: Run them.** Expected: FAIL (group curves refused, no kinds in the core).
- [ ] **Step 3: The core's curves of every kind, then sigpipe's samplers and results, then PAC.** Every unsaved name of these modules in full (`vs`, `vp_vs`, `thickness`, `d`, `a`, `b`, `r`, `fs`, `sigma`, `n_points`…).
- [ ] **Step 4: Every suite**, `$J/core.sh` first. Expected: all green; the pinned chains the same bits.
- [ ] **Step 5: Commit** sigpipe, PAC: "Every kind of curve inverted: each predicted as its own wave (R and the pickers' M Rayleigh's, L Love's) and velocity type, its spread saved by mode and velocity type; the samplers named in full".

### Task 6: The same numbers and times

- [ ] **Step 1:** `CODE= ~/tmp/p3/make.sh after-2a` detached (`setsid nohup`), with `df` checked first (14 GB).
- [ ] **Step 2:** `~/tmp/p3/compare.sh after-1bplus after-2a`, with `same_outputs.py`'s tolerance relative 1e-6 (`--rtol`, added if missing) for the floats now float64. Expected: every part equal at that tolerance. Each difference beyond it is named, with its cause (a near tie in a pick, an accept in a chain), in the ledger.
- [ ] **Step 3:** The times side by side. Expected: inversions, sections and lines within 5 %.
- [ ] **Step 4:** Your runs: PAC's API on `data/output` (`~/tmp/p3/api_dump.py`) answers as before. No file to convert (2a changes no format but the spread's new column, read either way); the script for people's suite green.

### Task 7: Records and review

- [ ] TASKS.md's 2a line; REPOS.md (sigpipe-core 0.3.0, your release before sigpipe's push); the ledger's rulings; the final self-review against this plan and the spec; the workspace deleted.
