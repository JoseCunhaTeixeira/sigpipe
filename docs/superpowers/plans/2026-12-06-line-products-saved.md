# Line Products Saved Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans (inline, the user's standing choice: no subagents). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The line's products (each mode's pseudo-section, the velocity section, the picked curves against the modelled ones, the soil and rock-physics sections, the Silex model's coverage of each window) and a window's chains are saved by the sigpipe function that changes what they are made of; PAC's views read them and build nothing.

**Architecture:** A line product is a sigpipe `Model` saved at the run's root as JSON, recording the window files it was made of with their times (`made_of`). `load_product` reads it only while the windows hold those same files, as `load_report` reads a report only while it is as new as its unit. `save_line` makes again every product not current; `save_line_figures` draws a product's figures and export files from the saved product. Whoever changes a window's picks or results calls them: PAC's pick path, its inversion and petrophysical jobs, the Measure job, PACo's `run_line`. A window's chains (traces and marginals) are saved with its inversion's report.

**Tech Stack:** Python 3.14, sigpipe's pydantic `Model`, numpy, matplotlib, pytest; PAC's FastAPI and React.

**Spec:** `sigpipe/docs/superpowers/specs/2026-12-05-sigpipe-sdk-design.md`, "Saved, never computed on view" (plan 0c of its order).

## Global Constraints

- sigpipe imports no other repo; its layers' order holds (base, algorithms, dataio, transformers, runs).
- One class per concept, nothing built twice: a figure is drawn from the product the view reads. PAC's line builders and wrappers go (the building in `get_pseudo_section`, `get_velocity_section`, both `get_pseudo_section_comparison`, `get_petro_section`, `_rock_physics`, `range_gaps` on view, `inversion_chains`; `save_velocity_section_plot`, `save_velocity_xzv`, `save_pseudo_section_comparison_plot`, `save_line_summary_plot`), and sigpipe's `save_line_sections`.
- The same values: each route answers from a run's saved products what it built before from the same files.
- Products are JSON, like reports (a P2 line's section reads back in 5 to 10 ms against 60 to 100 ms to build); plan 1's `save`/`load` decides every object's file form.
- `UV_NO_SYNC=1` and `--no-sync`; tests' `--basetemp` under `~/tmp`, PAC's run with `TMPDIR=~/tmp`; every repo's hooks green, pyright 0; digit groups `1_000`.
- PAC's `data/output` is never written by a test or a check: reflink copies.
- Commits local, no Co-Authored-By line.

## Review Focus

1. Two picks in one run at once (two pages): the product saved last is made of the newest picks, or reads as not saved; never an older line shown as current.
2. A window's inversion or soil column set aside by a pick, or restored with its old file times: the products made of it read as not saved until saved again.
3. A petrophysical run where every window fails: its comparison still says how each window's M0 falls outside the model's range.
4. A run from before (picks, inversions and soil columns, no product): each line view says not saved, the run card counts them, Measure saves them, and the views answer as before.
5. A stage with fewer than two windows: its product saved with that part empty, the view saying it needs two windows, not "not saved".

---

### Task 1: Line products and their files

**Files:**
- Create: `src/sigpipe/dataio/run/products.py`
- Modify: `docs/superpowers/specs/2026-12-05-sigpipe-sdk-design.md` ("Saved, never computed on view": a product made of other files than the windows hold now is no product)
- Test: `tests/dataio/test_products.py`

**Interfaces (produced):**
- `class LineProduct(Model)`: class constants `FILE: ClassVar[str]` (its file at the run's root), `STAGE: ClassVar[Stage]` (the stage whose window files give it something to hold), `INPUTS: ClassVar[tuple[Stage, ...]]` (the stages whose window files it is made of); field `made_of: dict[str, int] = {}` (`"<unit>/<file name>"` → `st_mtime_ns`). Every subclass's fields have defaults: `Kind()` is the empty product.
- `product_inputs(run_folder: Path, kind: type[LineProduct]) -> dict[str, int]`: each file of the run's windows (`window_folders`) matching `STAGE_FILES` of `kind.INPUTS`, each window listed once (`os.scandir`).
- `save_product(run_folder: Path, product: LineProduct) -> Path`: written whole or not at all (`write_atomic`).
- `load_product[P: LineProduct](run_folder: Path, kind: type[P]) -> P | None`: the saved product while its `made_of` equals `product_inputs` now; `kind()` when none is saved and no window holds a file of `kind.STAGE`; None otherwise (not saved since they changed).

- [ ] **Step 1: Capture the answers before the plan** (Task 8 compares against them): a script in the job's tmp folder makes a reflink copy of `PAC/data/output/passive_p2/20261130-211032-319f` (74 windows inverted), runs PAC's API on it as today, and saves each line route's JSON and time (`dispersion_image_labels`, `dispersion_pseudo_section/M0`, `inversion/velocity_section` unsmoothed and smoothed, `inversion/pseudo_section_comparison/M0`, `quality/inversion/chains` of three windows), then times a box pick on an inverted window and on one without an inversion, each on a fresh copy.
- [ ] **Step 2: Write the failing tests** in `tests/dataio/test_products.py`, using a toy product (`FILE = "Toy_Line_0000.json"`, `STAGE = "inversion"`, `INPUTS = ("picking", "inversion")`, `values: Array | None = None`) on a run of two windows:
  - saved and loaded equal, NaN kept;
  - a pick rewritten, removed, or replaced by a file carrying an older time (`os.utime`) → None;
  - a new window holding inversion files → None;
  - nothing saved and only picks → `Toy()`; nothing saved with an inversion file → None;
  - a report written beside a pick changes `made_of`.
- [ ] **Step 3: Run them**: `uv run --no-sync pytest tests/dataio/test_products.py` fails on the missing module.
- [ ] **Step 4: Implement** `products.py`; the design's bullet on line products says what `made_of` does.
- [ ] **Step 5: Run** `tests/dataio`: green. **Commit** (the plan and the design with it).

### Task 2: The picks' and the seismic inversions' products

**Files:**
- Modify: `src/sigpipe/dataio/dispersion/picks.py`, `src/sigpipe/dataio/inversion/line.py`
- Modify (callers of the changed signatures, until Task 6 calls `save_line`): PAC `src/masw/io/history.py` (`redraw_picks`), `src/masw/io/inversion.py` and `src/masw/runners/inversion.py` (the job's line saves): each saves the product (`save_product`) and draws from it
- Test: `tests/runs/test_line.py` (new; a module fixture: `shots` processed, M0 picked in three windows with `pick_modes` and `save_pick`, two inverted as `test_the_shots_wave_is_picked_and_inverted_into_a_section` does, both with `invert_window_petro` and the bundled model), `tests/dataio/test_dispersion_section.py` and `tests/runs/test_runs.py` (callers)

**Interfaces (produced):**
- `class PseudoSections(LineProduct)`: `FILE = "DispersionPicking_PseudoSections_0000.json"`, `STAGE = "picking"`, `INPUTS = ("picking",)`; `sections: dict[str, PseudoSection] = {}` by mode label: each mode picked in two windows or more, `pseudo_section` over every window as PAC's view built it. Built by `pseudo_sections(run_folder: Path) -> PseudoSections`.
- `class InversionSection(LineProduct)`: `FILE = "SeismicInversion_Section_0000.json"`, `STAGE = "inversion"`, `INPUTS = ("inversion",)`; `plain: VelocitySection | None = None`, `smoothed: VelocitySection | None = None`: DEFAULT_MODEL's `line_section` over every window, unsmoothed and smoothed over `window_length(run_folder)`. Built by `inversion_section(run_folder: Path) -> InversionSection`.
- `class InversionComparisons(LineProduct)`: `FILE = "SeismicInversion_Comparisons_0000.json"`, `STAGE = "inversion"`, `INPUTS = ("picking", "inversion")`; `comparisons: dict[str, ComparisonGrids] = {}` by mode label: each mode picked and modelled in two windows or more (`comparison_grids`, DEFAULT_MODEL). Built by `inversion_comparisons(run_folder: Path) -> InversionComparisons`.
- Each builder takes `product_inputs` before it reads a file.
- Figures and files are drawn from a saved product; each function first removes the files it would draw:
  - `save_picks_figures(run_folder: Path, product: PseudoSections) -> tuple[Path, ...]`: PICKS_FIGURE_STEM's figures.
  - `save_section(run_folder: Path, product: InversionSection) -> None`: SECTION_FIGURE and its smoothed figure (`section_figure`); SECTION_FILE (`save_sections_file`); the line's summary (`save_line_summary` at `ModelLimits()`' `max_misfit` and `max_rhat`).
  - `save_comparisons(run_folder: Path, product: InversionComparisons) -> None`: each mode's figures (`save_comparison_figures`).
- Gone: `save_comparison`, and the figure savers' own building.

- [ ] **Step 1: Write the failing tests** in `tests/runs/test_line.py`:
  - each product equals its builder's output on the same files (`pseudo_section`, `line_section`, `comparison_grids`, arrays compared with NaN equal), and is saved and loaded equal;
  - a mode picked in one window has no section;
  - Review Focus 5: with one window's inversion moved away, `InversionSection().plain is None`, and `save_section` leaves no section figure;
  - the figures are drawn from the product: the files exist, and a mode no longer in it loses its figures.
- [ ] **Step 2: Run them**: they fail on the missing names.
- [ ] **Step 3: Implement**; the callers adapt (`tests/dataio/test_dispersion_section.py`, `tests/runs/test_runs.py`).
- [ ] **Step 4: Run** `tests/runs/test_line.py tests/runs/test_runs.py tests/dataio`, and PAC's `tests/test_api.py tests/test_quality.py`: green. **Commit** sigpipe, then PAC.

### Task 3: The soil columns' products and the Silex model's coverage

**Files:**
- Modify: `src/sigpipe/dataio/petro_model/line.py`, `src/sigpipe/base/petro_model.py` (`PetroGrid` reads its `soil_grid` back as `SoilType`s), `src/sigpipe/runs/petro.py` (`save_line_sections` gone)
- Modify (its caller, until Task 6): PAC `src/masw/runners/petro_inversion.py` saves both products and draws from them
- Test: `tests/runs/test_line.py`, `tests/runs/test_petro.py`, `tests/dataio/test_petro_plotting.py`

**Interfaces (produced):**
- `class PetroSections(LineProduct)`: `FILE = "PetroInversion_Sections_0000.json"`, `STAGE = "petro_inversion"`, `INPUTS = ("petro_inversion",)`. Its fields:
  - `soils: PetroGrid | None = None`, `soils_smoothed: PetroGrid | None = None`;
  - `rock_physics: dict[Quantity, RockPhysicsGrid] = {}`, `rock_physics_smoothed: dict[Quantity, RockPhysicsGrid] = {}` (each quantity of QUANTITIES that two windows hold).
  - Built by `petro_sections(run_folder: Path) -> PetroSections`, over `window_length(run_folder)`.
- `class PetroComparison(LineProduct)`: `FILE = "PetroInversion_Comparison_0000.json"`, `STAGE = "petro_inversion"`, `INPUTS = ("picking", "petro_inversion")`. Its fields:
  - `silex_model: str | None = None`, `card: SilexCard | None = None`;
  - `coverage: dict[str, tuple[RangeGap, ...]] = {}`: each window with an M0, by folder, and how its M0 falls outside `card`'s range (`range_gaps`; empty when covered);
  - `comparison: ComparisonGrids | None = None`.
  - Built by `petro_comparison(run_folder: Path, silex_model: str) -> PetroComparison`, its card `load_silex_card(bundled_silex_model_dir(silex_model))`.
- `save_petro_figures(run_folder: Path, product: PetroSections) -> None`: the soils' and rock physics' figures, unsmoothed and smoothed; the soils' HDF5 (`save_petro_sections_file`); each quantity's HDF5, written from `product.rock_physics`.
- `save_petro_comparison(run_folder: Path, product: PetroComparison) -> None`: its figures (`save_comparison_figures`).
- Both remove first what they draw, as in Task 2.

- [ ] **Step 1: Write the failing tests** in `tests/runs/test_line.py`:
  - each product equals its builder's output on the same files (`petro_grid`, `rock_physics_grid`, `comparison_grids`, `range_gaps`);
  - a `PetroGrid` round-trips its JSON with its soils as `SoilType`s;
  - Review Focus 3: on a copy of the fixture's run without soil columns (as after every window failed), `petro_comparison(run, model)` holds each M0 window's coverage and no comparison; once saved, it loads although no window holds a soil column;
  - the figures are drawn from the products.
- [ ] **Step 2: Run them**: they fail.
- [ ] **Step 3: Implement**; `tests/runs/test_petro.py`'s line test reads the products.
- [ ] **Step 4: Run** `tests/runs tests/dataio`, and PAC's `tests/test_api.py tests/test_quality.py`: green. **Commit** sigpipe, then PAC.

### Task 4: The line saved

**Files:**
- Create: `src/sigpipe/runs/line.py`
- Modify: `src/sigpipe/runs/measuring.py`
- Test: `tests/runs/test_line.py`, `tests/runs/test_measuring.py`

**Interfaces (produced):**
- `PRODUCTS = (PseudoSections, InversionSection, InversionComparisons, PetroSections, PetroComparison)`.
- `save_line(run_folder: Path, silex_model: str | None = None) -> tuple[type[LineProduct], ...]`: makes again and saves each product `load_product` reads as None; returns the kinds saved. For `PetroComparison`:
  - it uses `silex_model`, else the saved comparison's model (read whether current or not), and is not saved without either;
  - a `silex_model` other than the saved one's makes it again even when current.
- `save_line_figures(run_folder: Path, kinds: Iterable[type[LineProduct]]) -> None`: each kind's figures and files, drawn from its saved product (Tasks 2 and 3); one that fails is logged and left out.
- `unsaved(run_folder: Path) -> tuple[type[LineProduct], ...]`: the products `load_product` reads as None.
- `measure_run(run_folder, workspace, silex_model)` ends with `save_line_figures(run_folder, save_line(run_folder, silex_model))`.

- [ ] **Step 1: Write the failing tests**:
  - `save_line` on the fixture's run saves the five, and called again saves none;
  - after a pick rewritten in a window without an inversion, it saves `PseudoSections`, `InversionComparisons` and `PetroComparison` only;
  - Review Focus 2: a soil column set aside with sigpipe's `forget`, then its old files put back with their times → `PetroSections` and `PetroComparison` in `unsaved` both times, saved again by `save_line`;
  - another model given → `PetroComparison` saved again;
  - Review Focus 4: a run with its products removed → `unsaved` lists the five, and `measure_run` saves them equal to before.
- [ ] **Step 2: Run them**: they fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `tests/runs`: green. **Commit.**

### Task 5: A window's chains saved with its inversion

**Files:**
- Modify: `src/sigpipe/dataio/inversion/window.py`, `src/sigpipe/runs/measuring.py`
- Test: `tests/runs/test_line.py`, `tests/runs/test_measuring.py`

**Interfaces (produced):**
- `ChainTraces(Model)` (`parameter: str`, `step: int`, `chains: tuple[tuple[float, ...], ...]`), `Marginal(Model)` (`parameter: str`, `low: float`, `high: float`, `counts: tuple[tuple[int, ...], ...]`), `Chains(Model)` (`traces`, `marginals`): PAC's, moved.
- `CHAINS_FILE = "SeismicInversion_Chains_0000.json"`, `TRACE_POINTS = 400`, `BINS = 40`.
- `window_chains(folder: Path) -> Chains`:
  - the series as the chains figure draws them (`chain_series` with `watched_series(folder, parameters.bottom)`);
  - each chain's trace every `step`-th sample, at most TRACE_POINTS, rounded to 3 decimals;
  - each series' marginal per chain in BINS bins between `series_priors`, a series whose bounds do not span left out;
  - sorted by `series_order`.
- `save_chains(folder: Path, output_folder: Path | None = None) -> None`, called by `finish_window` after `save_model_report`, and by `measure_run`.
- `load_chains(folder: Path) -> Chains | None`: None without it, or when it is older than SAMPLES_FILE.
- `unmeasured` counts an inversion whose chains `load_chains` reads as None.

- [ ] **Step 1: Write the failing tests**:
  - a fixture window's chains equal what PAC's `inversion_chains` answered on the same files (its `_series`, `_traces` and `_marginals`, called in the test as PAC calls them);
  - `load_chains` is None once the samples are rewritten;
  - a window inverted before them is counted by `unmeasured`, and `measure_run` saves its chains.
- [ ] **Step 2: Run them**: they fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `tests/runs`; sigpipe's whole suite detached: green. **Commit.**

### Task 6: The line saved by whoever changes it

**Files:**
- Modify (PAC): `src/masw/io/history.py`, `src/masw/runners/inversion.py`, `src/masw/runners/petro_inversion.py`, `src/masw/io/inversion.py`
- Modify (PACo): `src/paco/workflow/run.py`
- Test: PAC `tests/test_quality.py`; PACo `tests/workflow/test_workflow_run.py`

**Interfaces (consumed):** `save_line`, `save_line_figures`, `load_product`.

- PAC's `curve_changed` replaces `redraw_picks`:
  - `save_line(run_folder)` runs in the request, under a module lock (`_LINE`, one save of a line at a time in PAC), so the answer's next read is current;
  - `save_line_figures(run_folder, saved)` runs in a thread, under `writing(run_folder)`, as the picks' figures were drawn.
- The inversion job ends with one `save_line_figures(run_folder, save_line(run_folder))`, logged on failure; it replaces its four saves.
- The petrophysical job ends with `save_line_figures(out_dir, save_line(out_dir, config.model_name))`.
- PACo's `_run` ends with `save_line_figures(run_folder, save_line(run_folder))` after `pick_m0`.

- [ ] **Step 1: Write the failing tests**:
  - PAC, on a copy of the `run` fixture: a box pick's answer → `load_product(run, PseudoSections)` current and holding the pick;
  - PAC, Review Focus 1: two box picks in two windows posted from two threads → current afterwards, made of both;
  - PAC: the fixture's jobs leave the five products current, `PetroComparison.silex_model` the job's model;
  - PACo: after `run_line`, `PseudoSections` is current and its M0 equals `pseudo_section` over the windows' picks.
- [ ] **Step 2: Run them**: they fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** PAC's suite and PACo's suite (detached): green. **Commit** PAC, then PACo.

### Task 7: PAC's views read the products and build nothing

**Files:**
- Modify (routers): `src/masw/api/routers/dispersion_images.py`, `inversion.py`, `petro_inversion.py`, `quality.py`
- Modify (io): `src/masw/io/dispersion_images.py`, `inversion.py`, `petro_inversion.py`, `quality/petro.py`, `quality/inversion.py`, `quality/runs.py`
- Modify (frontend): `frontend/src/components/viz/DispersionPanel.tsx`, `InversionPanel.tsx`, `PetroPanel.tsx`, `RunSummary.tsx`, `types.ts`
- Test: `tests/test_quality.py`, `tests/test_api.py`

- The line routes read their product:
  - `dispersion_pseudo_section/{folder}/{label}` reads `PseudoSections`;
  - `inversion/velocity_section/{folder}?lateral_smoothing=` reads `InversionSection` (its `model` parameter gone: the page shows DEFAULT_MODEL only);
  - `inversion/pseudo_section_comparison/{folder}/{label}` reads `InversionComparisons` (no `model`);
  - `petro_inversion/section`, `shear_modulus_section`, `vs_section` and `pseudo_section_comparison` read `PetroSections` and `PetroComparison`.
  - A product not saved answers 404 `NOT_SAVED = "Not saved: Measure the run on its card, above."`; a missing part answers 404 with its sentence of today (two windows needed).
  - `dispersion_image_labels` and `dispersion_picks_by_position` keep reading the windows' picks: they list, they do not build, and the Picking and Inversion pages need them on a run not yet measured.
- `quality/petro/overview` and `card` take the model, its card and each window's coverage from `PetroComparison`: no `range_gaps`, no bundled lookup.
- `quality/inversion/chains` reads `load_chains`; None answers 404 with the cards' UNMEASURED sentence.
- `quality/run`: `RunCard.unsaved: tuple[str, ...]`, the products not saved in words, in PRODUCTS' order: `pseudo-sections`, `velocity section`, `picked against modelled curves`, `soil sections`, `soil columns' fit`.
- Gone, read by no page: `inversion/curves`, `petro_inversion/curves`, `inversion/status`, `petro_inversion/status`, with their io functions. Their tests read the products or the overviews.
- Frontend:
  - a line view's or the chains' 404 shows the server's sentence (`<Empty>{x.error}</Empty>`);
  - the line views fetch again once the run is measured (`measured` as their version);
  - the Measure callout shows when `unmeasured > 0` or `unsaved` is not empty. Its title is `"{n} units saved without their report"`, `"The line's {names} not saved"` (names joined with ", " and a final " and "), or both joined by `", "`, with the second starting "the line's".

- [ ] **Step 1: Write the failing tests** (`tests/test_quality.py`):
  - `_measuring_raises` becomes `_computing_raises`. Its list adds `pseudo_section`, `line_section`, `velocity_grid`, `comparison_grids`, `grids_of`, `petro_models`, `petro_grid`, `rock_physics_grid`, `range_gaps`, `chain_series`, `window_chains` and the five product builders.
  - The views' test adds every line route and the chains.
  - Review Focus 4: a copy of `run` with its products removed → each line route answers 404 NOT_SAVED and the card's `unsaved` lists five; after the Measure job, every route answers what it did before the removal.
  - Review Focus 5: a copy with one window's inversion set aside and the line saved → the section answers its two-windows sentence, not NOT_SAVED.
- [ ] **Step 2: Run them**: they fail.
- [ ] **Step 3: Implement** the routes, io, run card and frontend.
- [ ] **Step 4: Run** PAC's suite, `npm run lint`, `npm run build`: green. **Commit.**

### Task 8: The same answers, fast, recorded

**Files:**
- Modify (git-excluded records): `PAC/TASKS.md`, `PAC/REPOS.md`, `PAC/GATES.md`

- [ ] **Step 1: The same answers.** On a fresh reflink copy of the run Task 1 captured, Measure it, then fetch each route again: each answer equals its capture from before the plan. The velocity section and comparison are now fetched without `model=`.
- [ ] **Step 2: Fast.**
  - Each line route's time (warm and cold), against Task 1's.
  - A box pick's answer, in an inverted window and in one without an inversion, against Task 1's. It may be at most 0.3 s slower in the first, 0.1 s in the second; otherwise a ruling.
  - The Measure job's time.
  - Visualization's Playwright pass (`viz-measure.mjs`): no placeholder left after Measure.
- [ ] **Step 3: Records.**
  - TASKS.md: plan 0c done.
  - REPOS.md: sigpipe's products, `runs.line`.
  - GATES.md: the line's products saved; PAC reads them.
- [ ] **Step 4: Final self-review** of the plan's range in every repo; the ledger's rulings go in the report. Clean the job's copies and `~/tmp`; check `df`.
