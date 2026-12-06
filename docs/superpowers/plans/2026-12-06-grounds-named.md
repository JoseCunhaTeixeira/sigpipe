# Plan 1b+: the grounds named in full; the forward models and the inversions apart

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans (the user's standing choice: inline, no subagents). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every field of the ground objects, and every parameter and variable of the code that holds a ground, is named in full. The forward models leave the inversion's folder. The old files are converted by the script for people.
- The grounds: `Elastic`, `VelocityModel`, `VelocitySection`, `VelocityGrid`, `SoilProperties`, `Soil`, `PetroModel`, `PetroSection`, `PetroGrid`, `RockPhysicsProfile`, the line's seismic section and the inversion's spreads (Decision 1).
- The layout: `algorithms/forward/` (surf96, petro, rock_physics) and `algorithms/inversion/{seismic,petro}/` (Decision 2).
- The old files are converted in P2's baseline, in synthlines' truth folders and in the user's runs, in place after a copy.

**Architecture:**
- The modules move first, as they are (git mv), every repo's imports with them.
- Then sigpipe's two grounds are renamed: the seismic one, then the soil one and its rock physics.
- synthlines, PACo, silex and PAC follow in their own tasks.
- PAC's API answers with the objects' names (as plan 1b's did). One `FileUnreadable` says a window's file is from an earlier PAC.
- `code/upgrade-runs/upgrade_runs.py` renames the old files' keys and datasets, the values untouched.

**Tech Stack:** Python 3.14, pydantic 2, numpy, h5py, pytest; PAC's and synthlines' frontends in React and TypeScript.

**Spec:** `sigpipe/docs/superpowers/specs/2026-12-05-sigpipe-sdk-design.md`, its Order item 1b+ ("the grounds named in full (their fields, the parameters and variables of the code that holds them; their files converted), and the forward models (`algorithms/forward/`) and the inversions (`algorithms/inversion/`) apart"), its Layout, Objects and Names.

## Global Constraints

- From the spec:
  - The names rule: "every name in full, an array in the plural with its quantity, a single value in the singular, a spread `<quantity>_stds`, a bound `min_<quantity>` and `max_<quantity>`, a count `<thing>_count`. An acronym the field writes as one stays one (`snr`, `rms`, `ess`, `rhat`, `fk`); a quantity's abbreviation does not. Kept: `xmid` …; a coordinate's `x`, `y`, `z`; `i`, `j` and `_` as loop indices."
  - Its table for the grounds: "a ground's `vs`, `vp`, `rho`, `thickness`; `vs_std` → `shear_velocities`, `compressional_velocities`, `densities`, `thicknesses`; `shear_velocity_stds`"; "`Elastic`'s `vs`, `vp`, `rho` → `shear_velocity`, `compressional_velocity`, `density`"; "a soil's `n`, `frac`, `vg_alpha`, `vg_n`; a column's `soil` → `coordination_number(s)`, `non_slipping_fraction(s)`, `van_genuchten_alpha`, `van_genuchten_n`; `soils`"; "`dz`, `dx` → `depth_step`…"; "`fmin`… `vs_min`, `depth_max` → … `min_shear_velocity`, `max_depth`".
  - The user, 2026-12-06: "you still use vs in VelocityModel, do not forget to convert to shear_velocities. It is an example find and do the rest of variables that should be more explicit too."
  - The layout: "`forward/` a ground → its curves: surf96 (VelocityModel → DispersionCurve), rock_physics (PetroModel → VelocityModel) …; `inversion/` curves → a ground: seismic/ (parameters, priors, the samplers), petro/ (Silex)". "A forward model is not an inversion."
  - Anti-goals: "Any copy of a sigpipe object in a repo, any conversion between a repo's object and sigpipe's, any second form of an object"; "An adapter that keeps an old file form loading."
  - "Every result stays the same number." Checks: the P2 baseline made again, "curves, images, models, sections and soil models equal by value"; "PAC's old P2 runs converted once and loading"; every repo's suite green, pyright 0 and ruff clean; "Inversions, sections and lines within 5 % of their time today."
- Code conventions:
  - sigpipe imports no other repo and names no workflow.
  - Model is the one kind of data class; nothing invented on top of pydantic, its ValidationError as it is.
  - Digits are grouped by thousands (1_000).
  - `# pyright: ignore[rule]` where pyright misreads, never worse code.
- The suites, each where its repo changed:
  - sigpipe: `.venv/bin/python -m pytest -n auto`, pyright on `src` and `experiments`, ruff.
  - PAC: `UV_NO_SYNC=1 uv run --no-sync pytest`, pyright, ruff, `npm run lint` and `npm run build` in `frontend/`.
  - PACo: its one suite (`UV_NO_SYNC=1 uv run --no-sync pytest -n auto`), pyright, ruff.
  - synthlines: `UV_NO_SYNC=1 uv run --no-sync pytest -n auto`, pyright, ruff, `npm run lint`, `npm run build` and `npm test` in `web/`.
  - silex: `PYTHONPATH=src ../sigpipe/.venv/bin/python -m pytest tests` (plan 1b left it out: Decision 7), pyright on `src`, `scripts` and `tests`.
  - upgrade-runs: `../sigpipe/.venv/bin/python -m pytest test_upgrade_runs.py`.
- Commands:
  - `UV_NO_SYNC=1 uv run --no-sync`; PAC and PACo commit with `UV_NO_SYNC=1 SKIP=fast-tests git commit` after their suite ran.
  - pytest's `--basetemp` under `~/tmp`; temp files cleaned afterwards.
  - Commits are local, without a Co-Authored-By line.
- The user's runs:
  - `PAC/data/output` is written by Task 7's conversion alone, after its copy (`PAC/data/output-before-plan1bplus`).
  - No `measure_run` on them: Measure is the user's decision.

## Decisions (mine, within the spec; each a ruling in the ledger when taken)

1. **Names (binding).**

   The seismic ground (`objects/velocity_model.py`):

   | object | before | now |
   |---|---|---|
   | `Elastic` | `vs`, `vp`, `rho` | `shear_velocity`, `compressional_velocity`, `density` |
   | `VelocityModel` | `thickness`, `vs`, `vp`, `rho`, `vs_std` | `thicknesses`, `shear_velocities`, `compressional_velocities`, `densities`, `shear_velocity_stds` |
   | | `n_layers`; `sample_vs`, `sample_vp`, `sample_rho`, `sample_vs_std`; `smoothed(dz, depth_max)` | `layer_count`; `sample_shear_velocities`, `sample_compressional_velocities`, `sample_densities`, `sample_shear_velocity_stds`; `smoothed(depth_step, max_depth)` |
   | `VelocityGrid` | `vs`, `vs_std`, `vp`, `rho`, `ground`, `floor` | `shear_velocities`, `shear_velocity_stds`, `compressional_velocities`, `densities`, `ground_elevations`, `floor_elevations` |
   | `VelocitySection` | `xs`, `topography`, `to_grid(dz, dx)` | `positions`, `ground_elevations`, `to_grid(depth_step, position_step)` |

   The soil ground (`objects/petro_model.py`, `objects/rock_physics.py`):

   | object | before | now |
   |---|---|---|
   | `SoilProperties` | `sand`, `clay`, `silt`, `vg_alpha`, `vg_n`, `residual_water` | `sand_fraction`, `clay_fraction`, `silt_fraction`, `van_genuchten_alpha`, `van_genuchten_n`, `residual_water_content` (`porosity` kept) |
   | `Soil` | `n`, `frac` | `coordination_number`, `non_slipping_fraction` (`soil` kept: the soil it is) |
   | `PetroModel` | `thickness`, `soil`, `n`, `frac`, `water_table`, `under` | `thicknesses`, `soils`, `coordination_numbers`, `non_slipping_fractions`, `water_table_depth`, `substratum` |
   | | `n_layers`; `sample_soil`, `sample_n` | `layer_count`; `sample_soil_names`, `sample_coordination_numbers` |
   | `PetroGrid` | `soil`, `n`, `water_table` | `soil_names`, `coordination_numbers`, `water_table_elevations` |
   | `PetroSection` | as `VelocitySection` | as `VelocitySection` |
   | `RockPhysicsProfile` | `depth`, `pressure_head`, `saturation`, `effective_saturation`, `fluid_bulk_modulus`, `fluid_density`, `bulk_density`, `frame_bulk_modulus`, `frame_shear_modulus`, `vp`, `vs`, `grain_shear_modulus`, `grain_bulk_modulus`, `grain_density`, `grain_poisson_ratio` | `depths`, `pressure_heads`, `saturations`, `effective_saturations`, `fluid_bulk_moduli`, `fluid_densities`, `bulk_densities`, `frame_bulk_moduli`, `frame_shear_moduli`, `compressional_velocities`, `shear_velocities`, `grain_shear_moduli`, `grain_bulk_moduli`, `grain_densities`, `grain_poisson_ratios` |
   | `rock_physics` | `(model, dz, constants)` | `(model, depth_step, constants)` |
   | `SilexCard` | `under` | `substratum` (its other fields are plan 1d's) |
   | the soil sections' `Quantity` | `"vs"`; `field` `"vs"`, `"frame_shear_modulus"` | `"shear_velocity"`; `"shear_velocities"`, `"frame_shear_moduli"` |

   The line's seismic section and the inversion's spreads (`dataio/inversion/line.py`, `dataio/inversion/files.py`, `algorithms/inversion/measuring.py`):

   | object | before | now |
   |---|---|---|
   | `SectionWindow` | `x`, `top`, `depth`, `informed`, `interfaces`, `spread` | `position`, `ground_elevation`, `max_depth`, `informed_depth`, `interface_shares`, `shear_velocity_spread` |
   | `LineSection` | `levels`, `interfaces`, `uncertainty` | `informed_elevations`, `interface_shares`, `shear_velocity_uncertainties` (`grid`, `windows` kept) |
   | `VsSpread` | `(depths, low, middle, high)`; `vs_spread`, `VS_SPREAD_DZ`, `save_vs_spread`, `load_vs_spread`, `VS_SPREAD_FILE` | `ShearVelocitySpread(depths, low_shear_velocities, median_shear_velocities, high_shear_velocities)`; `shear_velocity_spread`, `SHEAR_VELOCITY_SPREAD_DEPTH_STEP`, `save_shear_velocity_spread`, `load_shear_velocity_spread`, `SHEAR_VELOCITY_SPREAD_FILE` |
   | `Spread` | `(fs, low, middle, high)`; `save_spread`, `load_spread`, `SPREAD_FILE` | `DispersionSpread(frequencies, low_velocities, median_velocities, high_velocities)`; `save_dispersion_spread`, `load_dispersion_spread`, `DISPERSION_SPREAD_FILE` |
   | `INTERFACE_DZ` | | `INTERFACE_DEPTH_STEP` |

   - The figures: `plot_velocity_models_section(quantity, depth_step, position_step)`, its quantity one of the grid's field names; `plot_petro_models_section(depth_step, position_step)`.
   - Everything else this plan touches follows the spec's table:
     - a ground's quantities: `vs` → `shear_velocities` (`shear_velocity` for one value), `vp` → `compressional_velocities`, `rho` → `densities`, `thickness` → `thicknesses`;
     - steps, counts and bounds: `dz` → `depth_step`, `dx` → `position_step`, `n_layers` → `layer_count`, `nz` → `elevation_count`, `nx` → `position_count`, `depth_max` → `max_depth`, `vs_max` → `max_shear_velocity`;
     - axes: `xs` → `positions`, `zs` → `elevations` (or `depths` when they are depths).
     - This applies to parameters and variables.

   synthlines (`grounds/`, `app/shapes.py`, `algorithms/drawing.py`; their web types the same):

   | object | before | now |
   |---|---|---|
   | `Layers` (a line file's `kind: layers`) | `thickness`, `vs`, `vp`, `rho` | `thicknesses`, `shear_velocities`, `compressional_velocities`, `densities` |
   | `Ground` | `slowest_vs` | `slowest_shear_velocity` |
   | `columns` | `column(thickness, vs, vp, rho, x)`; `WATER_VP` | `column(thicknesses, shear_velocities, compressional_velocities, densities, x)`; `WATER_COMPRESSIONAL_VELOCITY` |
   | `Variation` | `thickness`, `velocity` (a curve a layer) | `thickness_curves`, `velocity_curves` |
   | `WaterTable` (a drawing's) | `vp` | `min_compressional_velocity` |
   | the drawing families | `n_layers` | `layer_count` |

2. **Layout (the spec's).**

   ```
   algorithms/
     forward/      surf96.py        (was inversion/rayleigh/seismic/forward.py)
                   petro.py         (was inversion/rayleigh/petro/forward.py)
                   rock_physics.py  (was inversion/rayleigh/petro/rock_physics.py)
     inversion/    seismic/         data, dream, mcmc, parameters, transdimensional; priors (was inversion/priors.py)
                   petro/           silex, silex_catalog
                   measuring.py, registry.py   stay (plans 3 and 4 move them)
   ```

   - `rayleigh/` goes. Love waves come with plan 2a, and an inversion is named by the ground it gives (seismic, petro).
   - The modules move as they are (git mv), their functions under their names; the empty `__init__.py` files as the others.
   - Plan 2a replaces the forward functions with one `dispersion` and the rock physics' `elastic`, folding `petro.py` into them.
   - The tests keep their files.

3. **What waits for a later plan (each plan names its domain).**
   - **Plan 2a:** the forward functions' names and parameters (`fwd_seismic_phase(thickness_per_layer, Vs_per_layer, mode, fs, Vp_Vs_ratio)`, `fwd_model_phase`, `model_modes`, `group_velocities`, `fwd_seismic_all_modes`, `vp_rho_from_vs`, `fwd_petro_*`), which it replaces. This plan changes in them only what the objects' fields make it change.
   - **Plan 1d:** the seismic inversion's objects and parameters:
     - `InversionParameters`' `vs_layers`, `thickness_layers`, `n_layers`, `max_vs_drop`; `VsLayer`, `ThicknessLayer`; `InversionResult`;
     - `LayeredSamples(depths, vs, n_chains)`; the samples' `vs1`, `thick1`; `VP_VS_RATIO`;
     - Silex's objects (`SilexCard`'s other fields, `GenerationConfig`, silex's vocabulary);
     - their files: the spreads' two CSV, the samples' NPZ, the parameters' JSON.
   - **Plan 1e:** the measures' fields (`InversionMeasures`' `vs_at_depths`, `vs_layers`, `depth_max_m`, the chains' "vs@1.1m" keys; `PetroMeasures`' `water_table_m`).
   - **Their repo's settings plan:** names ending in a unit (synthlines' line file keys `water_table_m`, `spacing_m`…, `HALF_SPACE_M`). They are synthlines' convention, its keys people write.
   - **Their own plans:** PACo's `RidgeReading(fs, vs)` (a dispersion reading: PACo's workflow plan) and PAC's inversion settings (`vs_min`…: 1d).
   - **Kept as they are:** words on figures and pages ("Vs [m/s]", "N"), and `soil_name`'s legend ("own soil (sand 0.6, …, alpha 2, n 1.5, residual 0.05)"), which a grid's cells hold.
4. **Files.**
   - A ground's file holds its new names:
     - a model's and a soil column's JSON keys;
     - a grid's and a rock physics profile's HDF5 datasets;
     - the products' datasets (`plain/grid/shear_velocities`).
   - No reader reads the old names (the spec's anti-goal):
     - a product of old names reads as not saved, as any product that does not read;
     - a window's file of old names raises pydantic's ValidationError, which PAC answers as a file from an earlier PAC (Decision 5).
   - The script for people converts, in a run (its windows, and the folders their history set aside):
     - `SeismicInversion_Model_0000_<model>.json`;
     - `PetroInversion_Model_0000.json`, with its soils of their own properties and its substratum;
     - `PetroInversion_RockPhysics_0000.hdf5`.
     - The line is saved again where it was saved.
     - A soil column's report that was current is touched, current again (its content names no ground field).
   - In synthlines' truth folders it converts `columns.json`, `ground.hdf5`, and `line.yaml`'s `kind: layers` ground.
   - The values stay as they were, bit for bit: keys are renamed, arrays copied.
   - Not converted: a drawing's `shapes.yaml` and `grid.hdf5`. None exist: synthlines is unpublished, and its e2e tests draw theirs anew.
   - The repos' test data holding grounds are converted with the code that reads them.
5. **PAC's answers, named as the objects.**
   - `/inversion/velocity_section`: `positions`, `elevations`, `shear_velocities`, `shear_velocity_uncertainties`, `interface_shares`, `floor_elevations`, `windows` (`position`, `ground_elevation`, `max_depth`, `informed_depth`), `informed_elevations`.
   - `/petro_inversion/section`: `positions`, `elevations`, `soil_names`, `coordination_numbers`, `water_table_elevations`; `/petro_inversion/vs_section` becomes `/petro_inversion/shear_velocity_section`.
   - The inversion card's profile: `top_depths`, `shear_velocities`, `spread_depths`, `spread_low_shear_velocities`, `spread_high_shear_velocities`, `shear_velocity_uncertainties`, `interface_shares`, `interface_depth_step`, `max_depth`, `informed_depth`, `max_half_space_depth`.
   - `ImageUnreadable` becomes `FileUnreadable`: one class for a window's file sigpipe no longer reads, naming it and `upgrade_runs.py`.
     - It is raised where PAC reads a window's image, models or soil column.
     - It is also raised where the line is saved after a pick or a job and a window's file does not read; that message names the run, pydantic's naming the class.
     - Every route answers it with 409.
6. **The check.**
   - p3's `after-1b` is this plan's before. It was made at plan 1b's end, and its final fixes change no P2 output (no group image or curve there).
   - Its reflinked twin `after-1b-converted` is converted by the script and answered by PAC (`pac.py --answer`), then compared with `after-1bplus`, made by this plan's code.
7. **silex's suite is one of the suites.** Plan 1b left silex out: its generation read `curve.vs`. That was fixed before this plan, in silex 5805047 (`test_the_samples_are_santiludos` RED→GREEN).

## Review Focus

- A run from before this plan, opened in PAC unconverted: its inversion card, its soil card, its sections and a pick (which saves the line) answer 409 naming the file and `upgrade_runs.py`, never a 500 or pydantic's text as a 404. Task 6's `test_a_model_from_before_answers_409_naming_upgrade_runs` and `test_a_pick_on_a_run_from_before_answers_409`.
- A soil column from before holding a soil of its own properties (synthlines' handmade soils) converts: its properties under their new names, its values as they were. Task 7's `test_a_soil_column_of_its_own_soil_converts`.
- A line product saved before (HDF5 of old dataset names) reads as not saved and is saved again by Measure or the script, never a crash. Task 2's `test_a_section_of_old_names_reads_as_not_saved`.
- A run the script stopped in (some files converted, some not): run again, it converts the rest and keeps what is new. Task 7's `test_a_run_half_converted_converts_the_rest`.
- The values bit for bit: a converted model's arrays equal the old file's exactly, and a profile's datasets keep their dtype. Task 7's `test_a_run_of_plan_1b_converts_its_grounds_to_their_full_names` asserts `np.array_equal` and the dtypes.

---

### Task 1: the forward models and the inversions apart

**Files:**
- Move (`git mv`, Decision 2) in `sigpipe/src/sigpipe/algorithms/`. Create `forward/__init__.py`, `inversion/seismic/__init__.py` and `inversion/petro/__init__.py`, empty. Remove `inversion/rayleigh/`.
- Modify every import of the moved modules (grep `algorithms\.inversion\.(rayleigh|priors)`):
  - sigpipe's `src`, `tests`, `experiments` and README;
  - PAC's `src` and `tests`; PACo; synthlines; silex (`src`, `scripts`, `tests`, `experiments`);
  - `code/upgrade-runs/`; `PAC/REPOS.md`.
- Test: `sigpipe/tests/algorithms/test_layout.py`.

**Interfaces:**
- Produces:
  - `sigpipe.algorithms.forward.{surf96, petro, rock_physics}`;
  - `sigpipe.algorithms.inversion.seismic.{data, dream, mcmc, parameters, priors, transdimensional}`;
  - `sigpipe.algorithms.inversion.petro.{silex, silex_catalog}`.
  - Every function under its name as before.

- [ ] **Step 1: Write the failing tests** in `tests/algorithms/test_layout.py`:
  - `test_the_forward_models_are_no_inversion`: every `*.py` of `sigpipe/algorithms/forward/`, parsed with `ast`, imports no module starting `sigpipe.algorithms.inversion`.
  - `test_the_inversions_are_named_by_their_ground`: `importlib.util.find_spec("sigpipe.algorithms.inversion.rayleigh") is None`. `importlib.import_module` of `sigpipe.algorithms.inversion.seismic.mcmc`, `…seismic.priors` and `…petro.silex_catalog` succeeds (not `silex`: keras).
- [ ] **Step 2: Run them to see them fail.** Run: `.venv/bin/python -m pytest tests/algorithms/test_layout.py`. Expected: FAIL, `sigpipe.algorithms.forward` not found.
- [ ] **Step 3: Move the modules and rewrite the imports.** Use `git mv`, then rewrite the import paths with one sed per old path over each repo, its docstrings' module names included. `surf96`'s own import of nothing from inversion holds already. `petro.py` imports `by_period` from `forward.surf96`.
- [ ] **Step 4: Run every repo's suite** (Global Constraints). Expected: all pass, pyright 0, ruff clean.
- [ ] **Step 5: Commit** in sigpipe, PAC, PACo, synthlines and silex: "The forward models (algorithms/forward: surf96, petro, rock_physics) and the inversions (algorithms/inversion: seismic, petro) apart, as the SDK design lays them out: a forward model is not an inversion; rayleigh/ gone". In the other repos: "… imported from sigpipe's new layout".

### Task 2: the seismic ground named in full (sigpipe)

**Files:**
- Modify:
  - `src/sigpipe/objects/velocity_model.py` (Decision 1);
  - every sigpipe module reading them: `forward/surf96.py`, `forward/petro.py` (the substratum's fields), `dataio/velocity_model/{section,plotting}.py`, `dataio/inversion/{files,forward,line,measuring,plotting}.py`, `algorithms/inversion/measuring.py`, `algorithms/inversion/seismic/mcmc.py`, `algorithms/inversion/petro/silex_catalog.py` (`text_column`), `base/inversion.py`, and any other the grep finds (`\.vs\b`, `\.vp\b`, `\.rho\b`, `\.thickness\b`, `vs_std`, `VsSpread`, `Spread\b`);
  - `README.md`.
- Test: `tests/objects/test_velocity_model.py`, `tests/dataio/test_velocity_grid.py`, `tests/dataio/test_products.py`, and every test building these objects.

**Interfaces:**
- Consumes: Task 1's layout.
- Produces: Decision 1's seismic table, `LineSection`, `SectionWindow`, `ShearVelocitySpread`, `DispersionSpread`, `INTERFACE_DEPTH_STEP`. Their CSV files keep their form and names until 1d.

- [ ] **Step 1: Write the failing tests.**
  - `test_a_column_saves_its_layers_by_their_full_names`:
    - a two-layer `VelocityModel(thicknesses=[2.0, 0.0], shear_velocities=[200.0, 400.0], compressional_velocities=[400.0, 800.0], densities=[1_800.0, 2_000.0], shear_velocity_stds=[10.0, 20.0])`;
    - its JSON's keys are exactly `{"thicknesses", "shear_velocities", "compressional_velocities", "densities", "shear_velocity_stds", "position"}`, and `layer_count == 2`;
    - `VelocityModel.model_validate` of the old keys (`thickness`, `vs`, `vp`, `rho`) raises ValidationError.
  - `test_an_elastic_material_names_its_velocities_in_full`: `Elastic(shear_velocity=300.0, compressional_velocity=400.0, density=1_800.0)` raises ValidationError matching "compressional_velocity must be above shear_velocity".
  - `test_a_grid_saves_its_cells_by_their_full_names`:
    - a two-model section's `to_grid(depth_step=0.5, position_step=1.0)`, saved;
    - its HDF5 datasets are `{"positions", "elevations", "shear_velocities", "ground_elevations", "floor_elevations", "shear_velocity_stds", "compressional_velocities", "densities"}`;
    - the section's `positions` and `ground_elevations` are the models' x and z.
  - `test_a_smoothed_column_keeps_its_values`: `smoothed(depth_step=0.1, max_depth=20.0)` of a model equals, array by array, the old `smoothed(0.1, 20.0)`'s values, pinned as numbers taken at HEAD before the change.
  - `test_a_section_of_old_names_reads_as_not_saved`: an `InversionSection` HDF5 written with h5py with a `plain/grid/vs` dataset; `saved_product` gives None and `unsaved` lists it.
- [ ] **Step 2: Run them to see them fail.** Expected: FAIL, unknown fields.
- [ ] **Step 3: Rename.** Rename the fields, methods and spreads (Decision 1). Then rename the parameters and variables of the modules listed (the rule under the tables). Validator messages name the new fields ("shear_velocities must be above 0").
- [ ] **Step 4: Run sigpipe's suite, ruff and pyright.** Expected: all pass, clean, 0. The forward's and inversion's numbers are unchanged (their tests pin them).
- [ ] **Step 5: Commit (sigpipe):** "The seismic ground named in full: Elastic, VelocityModel, VelocitySection and VelocityGrid's fields (shear_velocities, compressional_velocities, densities, thicknesses, shear_velocity_stds, ground_elevations…), the line's section and the inversion's spreads, and the code that holds them".

### Task 3: the soil ground and its rock physics named in full (sigpipe)

**Files:**
- Modify:
  - `src/sigpipe/objects/petro_model.py`, `objects/rock_physics.py` (Decision 1);
  - `forward/rock_physics.py` (its functions' parameters and variables), `forward/petro.py`;
  - `dataio/petro_model/{files,line,section,plotting,window_plotting,window,measuring}.py` (the `Quantity` and its fields);
  - `algorithms/inversion/petro/{silex,silex_catalog}.py` (`predict`, `SilexCard.substratum`), `algorithms/quality/soil.py`;
  - any other the grep finds (`\.soil\b`, `\.frac\b`, `\.under\b`, `vg_`, `residual_water`, `water_table\b`, `sample_n`).
- Test: `tests/objects/test_petro_model.py`, `tests/algorithms/{test_rock_physics,test_petro_forward,test_silex_catalog,test_quality_model_soil}.py`, `tests/dataio/test_petro_*.py`, `tests/runs/test_petro.py`.

**Interfaces:**
- Consumes: Task 2's `VelocityModel`.
- Produces: Decision 1's soil table; `rock_physics(model, depth_step, constants) -> RockPhysicsProfile`; `QUANTITIES` keyed `"shear_modulus"` and `"shear_velocity"`.

- [ ] **Step 1: Write the failing tests.**
  - `test_a_soil_column_saves_by_full_names`:
    - a two-layer `PetroModel(thicknesses=[1.0, 2.0], soils=(SoilType.SAND, SoilProperties(sand_fraction=0.6, clay_fraction=0.1, porosity=0.4, van_genuchten_alpha=2.0, van_genuchten_n=1.5, residual_water_content=0.05)), coordination_numbers=[9.0, 9.0], non_slipping_fractions=[0.3, 0.3], water_table_depth=1.5, substratum=<a VelocityModel>)`;
    - its JSON's keys are `{"thicknesses", "soils", "coordination_numbers", "non_slipping_fractions", "water_table_depth", "substratum", "position"}`, its own soil's keys are the six new names, and `layer_count == 2`.
  - `test_a_soil_names_its_contacts_in_full`: `Soil(soil=SoilType.LOAM, coordination_number=8.0, non_slipping_fraction=0.2).properties.silt_fraction == pytest.approx(0.403)`.
  - `test_a_rock_physics_profile_saves_by_full_names`: `rock_physics(column, depth_step=0.1)` saved; its datasets are the fifteen new names.
  - `test_a_soil_grid_holds_names_numbers_and_water_table_elevations`: `PetroSection.to_grid(depth_step=0.5, position_step=1.0)` gives `soil_names` (text), `coordination_numbers` and `water_table_elevations`, the ground's z less each model's `water_table_depth`.
  - The rock physics' tests pinned to santiludo's numbers keep their values: a numbers change is a failure, not a test to update.
- [ ] **Step 2: Run them to see them fail.** Expected: FAIL, unknown fields.
- [ ] **Step 3: Rename** (Decision 1, then the rule for parameters and variables): `van_genuchten(pressure_heads, alphas, ns, residual_saturations)` and the others. The soil sections' `Quantity` becomes `"shear_velocity"`. The rest of `SilexCard` is untouched.
- [ ] **Step 4: Run sigpipe's suite, ruff and pyright.** Expected: all pass, clean, 0.
- [ ] **Step 5: Commit (sigpipe):** "The soil ground named in full: SoilProperties, Soil, PetroModel, PetroSection and PetroGrid's fields (soils, coordination_numbers, non_slipping_fractions, water_table_depth, substratum, van_genuchten_alpha…), the rock physics' profile and its code; the soil sections' shear_velocity".

### Task 4: synthlines on the grounds named in full

**Files:**
- Modify:
  - `src/synthlines/grounds/{kinds,columns,grid}.py`, `algorithms/{drawing,shots,mesh,specfem,modes,passive}.py`, `app/{shapes,server,folder,meshes}.py`, `config.py`, `lines.py`, `dataio/run.py` (Decision 1's synthlines table, and sigpipe's names wherever they are read);
  - `web/src/{model.ts,edit.ts,api.ts}`, `web/src/panels/Ground.tsx`, and any other the grep finds;
  - the tests and their data (`tests/data/references/specs.json` where it holds grounds by field).
- Test: `tests/test_config.py`, `tests/app/test_shapes.py`, `web/src/edit.test.ts`.

**Interfaces:**
- Consumes: Tasks 2 and 3's names.
- Produces: `Layers(thicknesses, shear_velocities, compressional_velocities, densities)`, `Ground.slowest_shear_velocity`, `columns.column(thicknesses, shear_velocities, compressional_velocities, densities, x)`, `WaterTable.min_compressional_velocity`. PACo's Task 5 uses them.

- [ ] **Step 1: Write the failing tests.**
  - `test_a_layers_ground_names_its_columns_in_full`:
    - a line file of `ground: {kind: layers, thicknesses: [2.0, 4.0], shear_velocities: [150.0, 300.0], compressional_velocities: [350.0, 700.0], densities: [1_700.0, 1_900.0]}` reads;
    - its column's `shear_velocities` are `[150.0, 300.0]`;
    - the same with `vs:` raises ConfigError naming `vs` (an unknown key).
  - `test_a_drawings_materials_name_their_velocities_in_full`: a drawing with an `Elastic(shear_velocity=…)` region, a `Soil(…, coordination_number=…, non_slipping_fraction=…)` region and a water table, written to `shapes.yaml` and read back; the YAML holds the new keys.
  - In `edit.test.ts`: a material's label reads `Vs 300 m/s` from `shear_velocity`.
- [ ] **Step 2: Run them to see them fail.** Run: `UV_NO_SYNC=1 uv run --no-sync pytest tests/test_config.py tests/app/test_shapes.py` and `npm test`. Expected: FAIL. The rest of synthlines' suite fails already since Task 2: that too is the red this task turns green.
- [ ] **Step 3: Rename** (Decision 1's synthlines table and sigpipe's). The server's answers and the web types carry the objects' names.
- [ ] **Step 4: Run synthlines' suite, ruff, pyright and the web's lint, build and tests.** Expected: all pass. Its records' and curves' numbers are unchanged (its references pin them).
- [ ] **Step 5: Commit (synthlines):** "synthlines on the grounds named in full: a layers ground's thicknesses, shear_velocities, compressional_velocities and densities, a drawing's materials and water table, the ground kinds' and the drawing's code, the web app's types".

### Task 5: PACo and silex on the grounds named in full

**Files:**
- Modify:
  - PACo: `src/paco/synthetic/scoring.py` (the true ground's fields), the tests building grounds (`tests/workflow/workflow_lines.py`, `test_workflow_windows.py`, `tests/synthetic/test_synthetic_scoring.py`), and any other the grep finds;
  - silex: `src/silex/generation.py` (the `PetroModel` it builds, its substratum `text_column`'s), `experiments/grand_est/invert_qc.py` (its `PetroModel` and the profile's fields), `tests/test_generation.py`.
- Test: their suites.

**Interfaces:**
- Consumes: Tasks 2–4's names.

- [ ] **Step 1: Run PACo's and silex's suites to see them fail.** Expected: FAIL with AttributeError and ValidationError on the old names (since Tasks 2–4): the failing tests of this task.
- [ ] **Step 2: Rename** (Decision 1's tables and the rule).
- [ ] **Step 3: Run both suites, ruff and pyright.** Expected: all pass. PACo's scores are unchanged (its tests pin them). silex's `test_the_samples_are_santiludos` holds its curves to santiludo's numbers.
- [ ] **Step 4: Commit** PACo: "PACo on the grounds named in full: the scoring's true ground, the tests' lines". silex: "silex on the grounds named in full: its soil columns' coordination_numbers, non_slipping_fractions, water_table_depth and substratum, the QC's profile".

### Task 6: PAC on the grounds named in full

**Files:**
- Modify:
  - `src/masw/api/routers/{inversion,petro_inversion}.py` (`VelocitySectionOut`, `PetroSectionOut`, the shear velocity section's route), `src/masw/io/quality/inversion.py` (the profile, Decision 5);
  - `src/masw/io/dispersion_images.py` (`ImageUnreadable` → `FileUnreadable`, moved where every reader takes it), the readers of a window's models and soil column, `src/masw/io/history.py` (the line saved after a pick), `src/masw/runners/{inversion,petro_inversion}.py`;
  - every route that answers 409 for it;
  - `frontend/src/components/{VelocitySectionCanvas,PetroSectionCanvas}.tsx`, `frontend/src/components/viz/{InversionPanel,PetroPanel,plots,types,format}.tsx`, and any other the grep finds;
  - the tests.
- Test: `tests/test_api_inversion.py`, `tests/test_api_petro.py`, `tests/test_dispersion_images.py` (or where each route's tests are).

**Interfaces:**
- Consumes: Tasks 2 and 3's names.
- Produces: Decision 5's answers; `FileUnreadable(what: str)` in `src/masw/io/paths.py`, a ValueError whose message is `f"{what} does not read: a run from an earlier PAC, which upgrade_runs.py converts"`. `what` is the file relative to the run (`xmid_12.00/SeismicInversion_Model_0000_median.json`), or the run's line when the line's save fails on a window's file.

- [ ] **Step 1: Write the failing tests.**
  - `test_the_velocity_section_answers_with_the_sections_names`: on a run with a saved section, the answer's keys are Decision 5's, a window's too.
  - `test_the_soil_section_answers_with_the_grids_names`.
  - `test_the_profile_names_its_shear_velocities`: the inversion card's profile keys are Decision 5's.
  - `test_a_model_from_before_answers_409_naming_upgrade_runs`: a window's `SeismicInversion_Model_0000_median.json` with the old keys. The inversion card's route answers 409, its detail naming the file and `upgrade_runs.py`.
  - `test_a_pick_on_a_run_from_before_answers_409`: the same run, a box pick. The answer is 409 naming `upgrade_runs.py`; the pick is saved.
- [ ] **Step 2: Run them to see them fail.** Expected: FAIL, the old keys and a 500.
- [ ] **Step 3: Rename and answer.** The answers and the frontend's types and readers take Decision 5's names. `FileUnreadable` is raised where PAC loads a window's file (a ValidationError from sigpipe's load) and around the line's save. The routes' error helper answers it with 409, as it answered `ImageUnreadable`.
- [ ] **Step 4: Run PAC's suite, ruff, pyright, lint and build.** Then check the views on a reflinked copy of a converted inverted P2 run (Task 7 converts; until then a run made by this code): Visualization's inversion card (the profile and its spread), the velocity section, and the soil section on a p3 run holding soil columns, by screenshots. Expected: all pass, and the views draw.
- [ ] **Step 5: Commit (PAC):** "PAC on the grounds named in full: the velocity and soil sections and the profile answer with the objects' names (shear_velocities, soil_names, water_table_elevations…); FileUnreadable, one class, says a window's file is from an earlier PAC (409)".

### Task 7: the old files converted, the same numbers

**Files:**
- Modify:
  - `code/upgrade-runs/upgrade_runs.py`:
    - its 1a and 1b readers build the objects under their new names;
    - the 1b+ conversion (Decision 4): one table of old names by kind, and one function renaming a JSON's keys (the nested substratum, soils and models) or an HDF5's datasets;
    - its docstring.
  - `code/upgrade-runs/test_upgrade_runs.py`, `code/upgrade-runs/README.md`.
  - `PAC/TASKS.md`, `PAC/REPOS.md` (the layout, the names; both git-excluded).
- Test: `code/upgrade-runs/test_upgrade_runs.py`, on `UPGRADE_RUNS_OLD`'s folders plus `~/tmp/p3/after-1b` (output and sl).

**Interfaces:**
- Consumes: every task's names.

- [ ] **Step 1: Write the failing tests.**
  - `test_a_run_of_plan_1b_converts_its_grounds_to_their_full_names`, on a copy of an after-1b run with inversions and soil columns:
    - every model and soil column reads under the new names, its arrays `np.array_equal` to the old file's;
    - its rock physics profile's datasets are renamed, with their dtypes;
    - its line's products are saved again where they were;
    - a soil column's report that was current is current still.
  - `test_a_soil_column_of_its_own_soil_converts`: a `PetroModel_0000.json` from before holding a soil of its own properties and an `under`. It converts to `soils` holding `sand_fraction`… and a `substratum`.
  - `test_a_truth_folder_converts_its_columns_grid_and_layers`: after-1b's `sl/layers/truth`. Its `columns.json`, `ground.hdf5` and `line.yaml`'s ground read under the new names.
  - `test_a_run_half_converted_converts_the_rest`: one model in the new form, the others old. All end new; the new one is kept, byte for byte.
  - `test_a_ground_file_that_does_not_convert_leaves_the_run_as_it_was`: a model with a key of neither form. The run is left as it was and the file named.
  - The tests that run the script twice cover 1b+ too.
- [ ] **Step 2: Run them to see them fail.** Run: `../sigpipe/.venv/bin/python -m pytest test_upgrade_runs.py`. Expected: FAIL, the files from before unconverted.
- [ ] **Step 3: Write the conversion** (Decision 4), its README section, and the docstring's step 3.
- [ ] **Step 4: Run the script's suite.** Expected: all pass.
- [ ] **Step 5: Convert the user's runs.**
  - Copy them: `cp -a --reflink=always PAC/data/output PAC/data/output-before-plan1bplus`, excluded from PAC's git as the earlier copies are.
  - Run the script on `PAC/data/output` with `--no-measure`.
  - Expected:
    - `load_runs` answers as before (`{}` of failures);
    - each run's units without a report, and products not saved, are as before;
    - the passive P2 run's inversion card and section draw (a reflinked copy, by screenshots).
- [ ] **Step 6: The same numbers.**
  - `make.sh after-1bplus` with this plan's code.
  - Make the reflinked twin `after-1b-converted` of `after-1b`, convert its output and sl with the script, and answer it with `pac.py --answer`.
  - Run `compare.sh after-1b-converted after-1bplus`. Expected: every difference named and none a number, as plan 1b's:
    - made_of times;
    - tracebacks' paths;
    - sl's `line.yaml` path;
    - PACo's timings.
  - Expected times: within 5 %.
- [ ] **Step 7: Records.**
  - `PAC/TASKS.md`'s 1b+ line; `PAC/REPOS.md`'s sigpipe layout.
  - The ledger's rulings.
  - Clean `~/tmp` of the tests' basetemps.
  - The records are git-excluded: nothing to commit.
