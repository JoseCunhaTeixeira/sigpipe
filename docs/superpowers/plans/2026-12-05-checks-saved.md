# Checks saved Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans (inline, the user's standing choice: no subagents). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every unit a run holds gets one report, written by the sigpipe function that writes the unit; PAC's Visualization and PACo's workflow read the reports and measure nothing.

**Architecture:** sigpipe's reports (`Report` and its kinds) are saved beside their units by one pair of functions (`save_report`, `load_report`). The writers (`preprocess_records`, the window worker, `save_curves`, `finish_window`, `invert_window_petro`) measure their unit as they write it; `measure_run` measures a run from before. PAC's quality views and PACo read the reports; PAC's own measuring and PACo's own SNR and reach go.

**Tech Stack:** Python 3.14, sigpipe's pydantic `Model`, numpy, pytest; PAC's FastAPI and React.

**Spec:** `sigpipe/docs/superpowers/specs/2026-12-05-sigpipe-sdk-design.md`, "Saved, never computed on view" (plan 0b of its order).

## Global Constraints

- sigpipe imports no other repo; its layers' order holds (base, algorithms, dataio, transformers, runs).
- One class per concept: PAC's `SignalMeasures` and the three old measures files (`SignalMeasures_0000.json`, `SeismicInversion_Measures_0000.json`, `PetroInversion_Measures_0000.json`) go; nothing reads the old names (a run from before is measured again).
- The same values: each report's measures equal what PAC computed before on the same files (the tests compare against the measure functions called as PAC called them).
- `UV_NO_SYNC=1` and `--no-sync`; tests' `--basetemp` under `~/tmp`; every repo's hooks green, pyright 0; digit groups `1_000`.
- PAC's `data/output` is never written by a test or a check: reflink copies.
- Commits local, no Co-Authored-By line.

## Review Focus

1. A unit rewritten without its report (an old code path, a file copied in): its older report reads as none, never as the new unit's.
2. A staged inversion or soil column committed or undone (sigpipe.runs.stopping): the report moves with its files and is set aside with them.
3. Curves edited down to no M0: the curves' report removed, the card saying not measured.
4. A passive line (no shot): records' reports without reach or SNRs by distance; PACo's run on it as before.
5. A run from before: every view answers (not measured), the Measure job fills it, with the values a fresh run gets.

---

### Task 1: Reports and their files

**Files:**
- Modify: `src/sigpipe/algorithms/quality/measures.py`, `image.py`, `curve.py`, `model.py`, `soil.py`
- Move: `PetroMeasures` from `src/sigpipe/dataio/petro_model/measuring.py` to `src/sigpipe/algorithms/quality/soil.py` (`measure_petro` stays, importing it)
- Create: `src/sigpipe/dataio/run/reports.py`
- Modify: `src/sigpipe/dataio/run/history.py` (`STAGE_FILES`)
- Modify (callers of the changed signatures): PAC `src/masw/io/quality/petro.py`, `inversion.py`
- Test: `tests/dataio/test_reports.py`

**Interfaces (produced):**
- `class Report(Model)`: `measures: tuple[Measure, ...]`; `SignalReport`, `ImageReport`, `CurveReport`, `ModelReport`, `SoilReport` derive from it.
- `SignalReport` adds `snrs: tuple[Array, Array] | None = None` (each trace's distance from its shot and its SNR in dB, before its muting) and `reach_m: float | None = None` (the line's reach it was measured within).
- `ModelReport` adds `inversion: InversionMeasures`; `measure_model(measures, limits, depth, free)` sets it.
- `class SoilReport(Report)`: `petro: PetroMeasures`; `measure_soil(petro: PetroMeasures, limits: SoilLimits) -> SoilReport`.
- `report_path(unit: Path) -> Path`: `<Kind>_Report_<index>.json` beside `unit`, the kind its name's first part, the index its last.
- `save_report(unit: Path, report: Report) -> None` (written whole or not at all).
- `load_report[R: Report](unit: Path, kind: type[R]) -> R | None`: None without either file, or when the report is older than the unit (`st_mtime_ns`).

- [ ] **Step 1: Write the failing tests** in `tests/dataio/test_reports.py`: the names (`Stream_0000.hdf5` → `Stream_Report_0000.json`, `DispersionImage_0000.hdf5` → `DispersionImage_Report_0000.json`, `DispersionCurves_0000.csv` → `DispersionCurves_Report_0000.json`, `SeismicInversion_Samples_0000.npz` → `SeismicInversion_Report_0000.json`, `PetroInversion_Model_0000.csv` → `PetroInversion_Report_0000.json`); each kind saved and loaded equal (a `SignalReport` with arrays and SNRs, a `CurveReport` whose `trend` is NaN, a `ModelReport`, a `SoilReport`); a report older than its unit, or without one, loads as None.
- [ ] **Step 2: Run them**: `uv run --no-sync pytest tests/dataio/test_reports.py` fails on the missing module.
- [ ] **Step 3: Implement** the base, the moves and `reports.py`; `STAGE_FILES`: `phase_shift` adds `DispersionImage_Report_0000.json` and `Stream_Report_0000.json`, `picking` holds `DispersionCurves_*` (its old `quality.json` goes if nothing writes it). PAC's two callers adapt (`measure_soil(measures, limits).measures`).
- [ ] **Step 4: Run** sigpipe's quality and dataio tests, PAC's `tests/test_quality.py`: green.
- [ ] **Step 5: Commit** sigpipe, then PAC.

### Task 2: The records' reports, written with the records

**Files:**
- Create: `src/sigpipe/runs/measuring.py`
- Modify: `src/sigpipe/runs/processing.py` (`preprocess_records` ends measuring), `src/sigpipe/algorithms/quality/measures.py` (`line_reach`), `src/sigpipe/dataio/run/reports.py` (`record_reports`)
- Modify: PACo `src/paco/workflow/run.py`, `src/paco/workflow/windows.py` (their `record_snrs` and `line_reach` go)
- Test: `tests/runs/test_measuring.py`; PACo `tests/workflow/test_workflow_windows.py`

**Interfaces:**
- Produces `measure_records(run_folder: Path, preset: Preset, profile: Profile, records: Sequence[RecordOutcome]) -> None`: each succeeded record's report beside its preprocessed file and its spectra (sigpipe's `save_spectra`); on an active line first the traces' SNRs before muting and the line's reach, each record then measured within it. PAC's `measure_records`, `before_muting`, `shot_context`, `image_band`, `signal_metrics` move here as they are.
- Produces `line_reach(snrs: Sequence[tuple[np.ndarray, np.ndarray]], limits: SignalLimits, span_m: float) -> float | None` (on the traces' SNRs, one definition).
- Produces `record_reports(run_folder: Path, records: Sequence[RecordOutcome]) -> dict[str, SignalReport]` (those saved, by record name).

- [ ] **Step 1: Write the failing tests**: a line's records preprocessed hold reports equal to `measure_signal` on each record with PAC's context (its shot, its muting, the image band); an active line's carry the reach and each trace's SNR, a passive line's neither; `record_reports` gives them by name. PACo: the run's reach and shot ranges read from the reports, equal to before on its test line.
- [ ] **Step 2: Run them**: they fail (no `measure_records` in sigpipe).
- [ ] **Step 3: Implement**; PACo's `run.py` reads the reach and the SNRs from `record_reports`.
- [ ] **Step 4: Run** sigpipe's runs tests and PACo's suite: green.
- [ ] **Step 5: Commit** sigpipe, then PACo.

### Task 3: The windows' reports: images, correlations, curves

**Files:**
- Modify: `src/sigpipe/runs/measuring.py` (`measure_window`), `src/sigpipe/runs/processing.py` (`_process_window` measures after imaging), `src/sigpipe/dataio/dispersion/picks.py` (`save_curves`)
- Test: `tests/runs/test_measuring.py`, `tests/dataio/test_picks.py` (or where `save_curves` is tested)

**Interfaces:**
- Produces `measure_window(preset: Preset, window: MASWWindow, records_folder: Path, folder: Path) -> None`: the image's report (`measure_image` at `ImageLimits()`, with the band every record of the window keeps usable, from their reports); on a passive or passive-active line its stacked correlations' report (`measure_signal` from the virtual source, its fk selection's measures among them, a muted passive-active line's noise on its correlations made again before the muting). PAC's `measure_windows`, `records_band` and `_correlations_before_muting` move here.
- `save_curves` writes the curves' report: M0's `measure_curve(image, pick_of(m0, image), CurveLimits(), nearest_offset(window))`; no M0, no report (removed).

- [ ] **Step 1: Write the failing tests**: processed windows' image reports equal `measure_image` with the records' band; a passive window's correlations report holds the selection's measures; `save_curves` with an M0 writes its report equal to `measure_curve`, and without one removes it.
- [ ] **Step 2: Run them**: they fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** sigpipe's suite and PACo's: green.
- [ ] **Step 5: Commit.**

### Task 4: The inversions' and soil columns' reports; a run measured again

**Files:**
- Modify: `src/sigpipe/dataio/inversion/window.py` (`finish_window`), `src/sigpipe/dataio/petro_model/window.py` (`invert_window_petro`), `src/sigpipe/runs/measuring.py` (`measure_run`)
- Test: `tests/dataio/test_inversion_window.py` (or its home), `tests/runs/test_measuring.py`

**Interfaces:**
- `finish_window` writes the inversion's `ModelReport` (`measure_inversion`, then `measure_model` at `ModelLimits()`) beside its samples; a window that cannot be measured (no M0) keeps its inversion without a report, logged.
- `invert_window_petro` writes the soil column's `SoilReport` beside its model.
- Produces `measure_run(run_folder: Path, workspace: Workspace, silex_model: str | None = None) -> None`: every unit of a run measured again from its files and its report saved: records, windows, curves, inversions, soil columns (those of `silex_model`; none without it).

- [ ] **Step 1: Write the failing tests**: `finish_window`'s report equals `measure_model(measure_inversion(...))`; `invert_window_petro`'s equals `measure_soil(measure_petro(...))` (skipped without Silex's extra, as its tests are); a run's reports removed, `measure_run` writes them back equal.
- [ ] **Step 2: Run them**: they fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** sigpipe's suite: green.
- [ ] **Step 5: Commit.**

### Task 5: PAC reads the reports and measures nothing

**Files:**
- Modify: PAC `src/masw/io/quality/{records,dispersion,inversion,petro,runs}.py`, `src/masw/io/inversion.py`, `src/masw/runners/{computing,inversion,petro_inversion}.py`, `src/masw/io/changes.py`, the quality router and a job for measuring a run; the frontend's run card (its Measure action)
- Test: PAC `tests/test_quality.py`

**Interfaces:**
- Consumes `load_report`, `record_reports`, `measure_run` (Tasks 1 to 4).
- The cards' numbers come from the reports: the image's coherent band (`ImageReport.band`), the curve's points, band, wavelengths and uncertainty (`CurveReport`), the depth informed (`ModelReport.useful`), the soil column (`SoilReport.petro`).
- `POST /quality/measure/{folder}`: a job measuring the run (`measure_run`, the Silex model of PAC's petro configuration); the run card offers it where a stage holds units without reports.

- [ ] **Step 1: Write the failing tests**: on a run made by PAC's jobs every view answers with sigpipe's measure functions made to raise (patched where sigpipe defines them); the reports removed, the views say not measured and the Measure job writes them back; records' spectra missing say so (no spectra drawn on view).
- [ ] **Step 2: Run them**: they fail.
- [ ] **Step 3: Implement**: PAC's measuring code goes (records, windows, positions, soil columns, the spectra fallback), the views read the reports.
- [ ] **Step 4: Run** PAC's suite: green; ruff, pyright, eslint, the build.
- [ ] **Step 5: Commit.**

### Task 6: The display reactive

**Files:**
- Modify: PAC's Visualization in `frontend/src` where a tab or a card blanks while it loads
- Test: the timing script on reflink copies of active_p2 and passive_p2, measured once by the Measure job

- [ ] **Step 1: Time** every tab and the card's arrows on both runs (before).
- [ ] **Step 2: Fix** each view that empties while the next answer loads: what was shown stays, dimmed, until the answer replaces it.
- [ ] **Step 3: Time again**: each view's answers read files only; the overview under 0.3 s on both runs.
- [ ] **Step 4: Commit.**

### Task 7: Records and review

- [ ] `PAC/TASKS.md`, `REPOS.md`, `GATES.md`; the final self-review of the range; the ledger's rulings in the report.
