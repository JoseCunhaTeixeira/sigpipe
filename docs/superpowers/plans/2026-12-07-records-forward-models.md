# Plan 2b: the records' forward models into sigpipe, and SPECFEM2D's install

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans (inline; since 2026-12-07 Sonnet helpers do the follow-ups in synthlines and PACo, the user's choice). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** synthlines' generators move into sigpipe, named in full:
- the modal and SPECFEM2D shots, the passive records and the noises;
- its grounds and wavelets.

SPECFEM2D installs by one sigpipe command. A modal shot's modes take their amplitudes from their eigenfunctions, times the line's factors. synthlines keeps its line files, its line, its run, its CLI and its app. PACo's library keeps its ground families.

**Architecture:**
- sigpipe's objects:
  - `objects/wavelet.py`: `SampledWavelet`, `BandWavelet`, `Ricker`, `Ormsby`, `Klauder`, `AnyWavelet`.
  - `objects/ground.py`: the `Ground` protocol (a column under any position, the span it changes in, its slowest Vs); `LineGround`, `Variation`, `LateralChange`. `VelocityModel` (one column everywhere), `VelocitySection` and `VelocityGrid` give their columns themselves; synthlines' `Layers`, `GridGround` and `SectionGround` go (no copy of a column).
  - `objects/modeling.py`: `ShotContent` (with `ModeExcitation`), `ShotTruth`, `PassiveField` (was `NoiseField`), `Specfem2D`. The spec's table calls the modal settings `Modal`; `ShotContent` stays, since SPECFEM2D's shots take it too (their Q, their truth).
- sigpipe's algorithms:
  - `forward/paths.py`: a mode's slowness along a path (synthlines' `modes.py`);
  - `forward/modal.py`: synthlines' `shots.py`;
  - `forward/passive.py`;
  - `forward/specfem2d/`: `mesh.py`, `runs.py`, `shots.py` (synthlines' `fullwave.py`), `programs.py` (the finder and the check), `installing.py`, `build.sh`, `Dockerfile`;
  - `processing/noises.py`: synthlines' `noise.py`.
- sigpipe's transformers: `transformers/modeling.py` (`ModalShots`, `SpecfemShots`, `PassiveRecords`), `transformers/perturbing.py`, `transformers/seeds.py`.
- `sigpipe/specfem2d.py` is the command: `python -m sigpipe.specfem2d install [--docker] [--cuda]` and `check`.
- synthlines keeps `config`, `lines`, `dataio`, `cli`, `app` and `compute`.
- PACo gets `paco/synthetic/families.py` (synthlines' `drawing.py`). Its library writes each line's drawn ground (`LineGround`) into the line file, so the file's `drawn` kind (a family and a seed) goes.

**Tech Stack:** Python 3.14, pydantic 2, numpy, scipy, h5py, sigpipe-core 0.3.0 (eigenfunctions), SPECFEM2D v8.1.0 (gfortran), Docker; synthlines' web app (React, TypeScript).

**Spec:** `sigpipe/docs/superpowers/specs/2026-12-05-sigpipe-sdk-design.md`. This plan covers:
- "SPECFEM2D's programs";
- Order 2b;
- the objects table's modeling, signals (`Wavelet`) and seismic ground rows;
- "Around sigpipe" for synthlines;
- Names and Checks.

## Global Constraints

- From the spec:
  - "Its generators, grounds, wavelets, noises, meshes and SPECFEM2D runs move to sigpipe. The ground families of the evaluation library go to PACo."
  - SPECFEM2D's programs:
    - only v8.1.0 (dc4b653), written once, never the latest;
    - two ways behind one command, a local build and an image built locally, "the Dockerfile runs the script";
    - the local build installs no system package;
    - NVIDIA CUDA alone;
    - found in sigpipe alone, in this order: SIGPIPE_SPECFEM2D, the script's folder, the PATH, the image; else an error saying how to install;
    - another version warned as untested;
    - tests skip without it.
  - The modes' amplitudes: from their eigenfunctions, "times a factor per mode the line may set, 1 by default".
  - Names: every name in full; SI units unnamed, other units named (`_db`, `_degrees`); counts `<thing>_count`; bounds `min_`/`max_`.
  - "Any copy of a sigpipe object in a repo" is an anti-goal; so is "an adapter that keeps an old file form loading".
  - Checks (2026-12-07): 2b's records checked against synthlines' by value; the lines within 5 % of their time; every suite after each task.
- The user's choices (2026-12-07):
  - Sonnet helpers follow sigpipe's change in synthlines and PACo, once that change is committed and green, while no sigpipe API changes;
  - every repo's suites run side by side.
- Code: sigpipe imports no other repo and names no workflow, library or agent (its text test); `Model` is the one data class; digits grouped (`1_000`); float32 for amplitudes only.

## Review Focus

1. An old line file (`kind: drawn`, or a key renamed here) is refused, naming the key; synthlines' own line files and examples are converted by this plan.
2. SPECFEM2D found nowhere: the error says `python -m sigpipe.specfem2d install`. A build of another version at SIGPIPE_SPECFEM2D runs, warned as untested (the version read from its `setup/version.fh`).
3. The image found while Docker does not answer: an error naming Docker, never a hang.
4. A mode near its cut-off, whose eigenfunctions or energy integral do not converge: amplitude 0 there, never NaN in a record.
5. `install --cuda` without `nvcc`: says how to get NVIDIA's CUDA toolkit, builds nothing; `check` on a CUDA build says GPU.

---

### Task 1: The baseline; the grounds, the wavelets and the modal generator into sigpipe

**Files:**
- Create in sigpipe: `objects/{wavelet,ground,modeling}.py`, `algorithms/forward/{paths,modal}.py`, `transformers/{modeling,seeds}.py`; the tests moved from synthlines' `tests/{algorithms,grounds,transformers}`, named in full.
- Modify: `objects/velocity_model.py` (`VelocityGrid.column`, `VelocitySection.column`, their `span`, their `slowest_shear_velocity`, from `GridGround` and `SectionGround`).
- Delete in synthlines (helper): `algorithms/{wavelets,modes,shots}.py`, `grounds/*`, `transformers/{modelling,seeds}.py`.

**Interfaces:**
- Produces:
  - `Ground` (`column(position: float) -> VelocityModel`, `span`, `slowest_shear_velocity`);
  - `modal_shot(ground, source_position, receiver_positions, sampling_frequency, duration, wavelet, content, shot_time, reach, path_step, quantity) -> tuple[np.ndarray, ShotTruth]` (synthlines' `synthesize_shot`);
  - `ModalShots(ground, sampling_frequency, duration, wavelet, content, shot_times, reach, path_step, quantity)`.
- Names (fields; internal names in full as read):
  - wavelets: `rate_hz`, `samples`, `lead_s`, `duration_s` → `sampling_frequency`, `amplitudes`, `lead_time`, `duration`; `fmin`, `fmax`, `bottom_hz`, `top_hz` → `min_frequency`, `max_frequency`, `lowest_frequency`, `highest_frequency`; `f0` → `peak_frequency`; Ormsby's `f1`–`f4` → `low_cut_frequency`, `low_pass_frequency`, `high_pass_frequency`, `high_cut_frequency`; Klauder's `f_start`, `f_end`, `sweep_s`, `taper_s` → `start_frequency`, `end_frequency`, `sweep_duration`, `taper_duration`; `length_s` → `length`;
  - `ShotContent`: `excitation` → `mode_excitations`, each a `ModeExcitation(mode, strength, min_frequency, max_frequency)`; `direct_p` → `direct_p_wave`; `q` → `quality_factor`;
  - grounds: `span_m` → `span`; `water_table_m` → `water_table_depth`; `Lateral` → `LateralChange`; `LineGround.kind` → `change`; `x0`, `x1` → `change_start`, `change_end`; `HALF_SPACE_M` → `HALF_SPACE_THICKNESS`; a line file's one column a `VelocityModel` (synthlines tags it: `{"kind": "column", "column": …}`);
  - modellers: `sampling_hz`, `duration_s`, `shot_times_s`, `reach_m`, `step_m` → `sampling_frequency`, `duration`, `shot_times`, `reach`, `path_step`.

- [ ] **Step 1: The baseline.** From today's code, `$J/p2b-baseline.py` writes each line's records and truth to `~/tmp/p2b/before` (HDF5). The lines:
  - synthlines' test and example lines;
  - 12 of PACo's library (4 active, 4 passive-active, 4 passive);
  - one small SPECFEM2D line.

  `$J/p2b-compare.py` compares two folders by value (`rtol=1e-9`) and times each line. Expected: written; the compare of the baseline against itself passes.
- [ ] **Step 2: Move the files and the tests**, named in full, with the column's methods on `VelocityGrid` and `VelocitySection`. Run sigpipe's moved tests. Expected: PASS.
- [ ] **Step 3: Helpers.** Commit sigpipe. Then two Sonnet helpers work in parallel, each told: no sigpipe edits, names as sigpipe's, run your suite, pyright, ruff:
  - synthlines: imports from sigpipe, its moved files deleted, renamed keys in `config`, `lines`, `app` and `web/`, its line files and examples converted;
  - PACo: imports and renamed fields.
- [ ] **Step 4: Records equal.** Make the baseline's modal lines again and compare. Expected: equal by value, each within 5 % of its time.
- [ ] **Step 5: Commit each repo; then `task-done` with the six suites.**

### Task 2: The passive records and the noises into sigpipe

**Files:** sigpipe: `algorithms/forward/passive.py`, `algorithms/processing/noises.py`, `transformers/perturbing.py` and their tests; synthlines deletes `algorithms/{passive,noise}.py` and `transformers/perturbing.py` (helper).

**Names:**
- `PassiveField`: `sources` → `source_count`; `distance_m` → `min_distance`, `max_distance`; `azimuth_spread_deg`, `azimuth_deg` → `azimuth_spread_degrees`, `azimuth_degrees`; `band` → `min_frequency`, `max_frequency`.
- Perturbations: `band_hz` → `min_frequency`, `max_frequency`; `count` → `burst_count`; `length` → `burst_sample_count`; `heard` → `heard_records`; `q` → `quality_factor`; `step_m` → `path_step`; `Defect.receiver` → `receiver_index`; `hz` → `frequency`.

- [ ] Steps as Task 1's 2 to 5: move and test; helpers on synthlines and PACo; the baseline's passive and passive-active lines equal by value, within 5 % of their time; commit; `task-done`.

### Task 3: SPECFEM2D into sigpipe: its runs, its install command, its check and its finder

**Files:** sigpipe: `algorithms/forward/specfem2d/{mesh,runs,shots,programs,installing}.py`, `build.sh`, `Dockerfile`, `sigpipe/specfem2d.py`, their tests. synthlines (helper) deletes `algorithms/{mesh,specfem,fullwave}.py` and its finder (`SYNTHLINES_SPECFEM2D`). Its README, `docs/specfem2d.md` and its page say how to install SPECFEM2D with sigpipe's command; modal lines need none.

**Interfaces:**
- `SPECFEM2D_VERSION = "v8.1.0"` and `SPECFEM2D_COMMIT = "dc4b65367c46b957b3a82609944ef10159f58f93"`, once, in `programs.py`.
- `INSTALL_FOLDER = ~/.local/share/sigpipe/specfem2d/8.1.0`.
- `IMAGE = "sigpipe-specfem2d:8.1.0"`, and `"…-cuda"` with CUDA.
- `Programs(source: Literal["variable", "installed", "path", "image"], folder: Path | None, version: str | None, commit: str | None, cuda: bool)`.
- `find_programs() -> Programs`. It raises `ProgramsMissing`, whose message holds `python -m sigpipe.specfem2d install`. It warns when the version is not SPECFEM2D_VERSION.
- `install(docker: bool, cuda: bool) -> Programs`.
- `check() -> str`: where, version, CPU or GPU.
- The runs execute the mesher and the solver in the found folder, or in the image: `docker run --rm -v <run>:/run -w /run [--gpus all] IMAGE <program>`.
- `build.sh`:
  - clones the tag at its commit (checked) and configures with gfortran (`--with-cuda` with `--cuda`), builds and installs into its folder, writing `setup/version.fh`'s version and commit with `cuda` into `sigpipe-specfem2d.json`;
  - without gfortran (or nvcc), prints how to get it (apt, dnf, pacman, Homebrew, WSL) and exits 2;
  - installs no system package.
- The Dockerfile runs `build.sh` (CPU from `debian:stable-slim`; CUDA from NVIDIA's `cuda:*-devel` base, by a build argument).

- [ ] **Step 1: Write the failing tests** (`tests/algorithms/forward/specfem2d/test_programs.py`):
  - `test_programs_are_found_in_their_order` (SIGPIPE_SPECFEM2D over the folder over the PATH over the image: fake programs in `tmp_path`, the image by a stubbed `docker image inspect`);
  - `test_nothing_found_says_how_to_install`;
  - `test_another_version_is_warned_as_untested` (a `setup/version.fh` saying v8.0.0);
  - `test_check_says_where_which_version_and_gpu`;
  - `test_docker_not_answering_is_an_error_naming_it`;
  - `test_build_script_says_how_to_get_a_compiler` (PATH without gfortran: exit 2, its text names `gfortran`; with `--cuda` and no nvcc, names the CUDA toolkit).

  Run: FAIL (no module).
- [ ] **Step 2: Implement; move the runs, the mesh and the shots.** Rename `mode` → `geometry`, `absorbing` → `absorbing_boundary`, `q_kappa` → `bulk_quality_factor`, `n_sls` → `standard_linear_solid_count`, `time_step_s` → `time_step`, `pml_elements` → `pml_element_count`, `source` → `source_type`, `k_max_pml` → `max_pml_stretching`, `par_file` → `par_file_entries`; `Run`'s `stations`, `samples` → `station_count`, `sample_count`. The moved tests skip without SPECFEM2D. Run: PASS.
- [ ] **Step 3: Built for real, detached:**
  - `python -m sigpipe.specfem2d install` into its folder (about 10 min), then `check`;
  - `install --docker` (CPU), then `check` with the folder hidden.

  The CUDA image cannot run here (no NVIDIA GPU): its Dockerfile is built only as far as its CPU twin, and the ledger says so.
- [ ] **Step 4: Helpers on synthlines (and PACo's SPECFEM2D lines, if any).** Then the baseline's SPECFEM2D line made again with the installed build and with the image. Compare against the baseline (made on `~/opt/specfem2d`): equal by value at `rtol=1e-6` (another build may differ in the last bits); its time within 5 %.
- [ ] **Step 5: Commit; `task-done`.**

### Task 4: The library's families into PACo; the line file holds its drawn ground

**Files:** PACo (helper): `paco/synthetic/families.py` (synthlines' `drawing.py`: `Family`, `draw_ground`, `draw_variation`, `draw_line_ground`), the library writing each line's `LineGround` (drawn from the same stream, `generator(seed, (Draw.GROUND,))`). synthlines: `DrawnGround` and its seed go from `config`; `lines.line_ground` reads a `LineGround` as it is; the app's note on drawn grounds goes.

- [ ] **Step 1: Failing test** in PACo: `test_a_library_line_holds_its_drawn_ground` (the line file's ground is a `LineGround`, equal to the one the family draws from the line's seed). Run: FAIL.
- [ ] **Step 2: The move (helper on PACo, I do synthlines' config and lines).** Run both suites: PASS.
- [ ] **Step 3: Records equal:** every line of the baseline compared. Expected: equal by value.
- [ ] **Step 4: Commit; `task-done`.**

### Task 5: Each mode's amplitude from its eigenfunctions, times the line's factor

**Files:** sigpipe: `algorithms/forward/modal.py` (`mode_excitations`), `algorithms/forward/dispersion.py` (`energy_integrals`), their tests.

**Interfaces:**
- `energy_integrals(model, frequency, wave_type, mode) -> EnergyIntegrals`. `EnergyIntegrals` holds I0 to I3, the Aki and Richards (2002, §7.4) integrals, over the eigenfunctions sampled on sub-layers of at most a tenth of a wavelength, the half-space to where they fall below 1e-6.
- `mode_excitation(model, frequencies, mode) -> np.ndarray`: the vertical displacement a vertical force at the surface gives mode `mode` at each frequency, per unit force: r₂(0)² / (8 c U I0), with CPS's r₂(0) = 1. It is 0 where the mode is missing or does not converge.
- Shots and passive records: each mode's spectrum times its excitation, times its `ModeExcitation.strength` over its band (1 by default: the physics alone). The arrivals' strengths stay relative to mode 0's peak.

- [ ] **Step 1: Failing tests:**
  - `test_the_energy_integrals_give_the_group_velocity`: U = (I1 + I2 / 2k) / (c I0) within 0.5 % of sigpipe's group velocity, modes 0 to 2 of three grounds of `drawn_grounds.json`;
  - `test_a_half_space_excites_its_rayleigh_wave_as_lambs_problem`: a Poisson half-space's mode 0 excitation equals the closed form within 1 %;
  - `test_a_mode_is_not_excited_where_it_does_not_exist`: 0, not NaN;
  - `test_the_lines_factor_scales_its_mode`.

  Run: FAIL.
- [ ] **Step 2: Implement.** Run: PASS. The baseline's modal and passive lines are made again: they differ by design. A figure (`$J/p2b-modes.png`) shows a library line's gather and each mode's energy before and after, and the ledger says what changed. Timing against the move's: the eigenfunctions are cached by column and frequency, and their added time is reported.
- [ ] **Step 3: One check against the full wave.** A layered ground's modal shot against its SPECFEM2D shot (Task 3's build): their modes' energy ratios by frequency (f-k) within a factor 1.5 where both hold the mode. Reported, never tuned to.
- [ ] **Step 4: Commit; `task-done`.**

### Task 6: Records and final review

- [ ] Update sigpipe's README (objects, algorithms, the SPECFEM2D command), synthlines' README and docs (what it keeps, how to install SPECFEM2D), PACo's docs, `PAC/REPOS.md` and `TASKS.md`.
- [ ] The final self-review against the package (`review-package`), checking the Review Focus one item at a time; each fix RED→GREEN.
- [ ] Commit; `task-done`; the final message lists every ruling and deferred minor.
