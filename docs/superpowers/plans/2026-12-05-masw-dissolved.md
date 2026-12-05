# masw Dissolved Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** sigpipe's `masw` package dissolved into sigpipe's layers: transformers and pipelines are models, configs and presets are files, MASW's pipelines are composites, the runs are a layer of their own, and no workflow is left in sigpipe; PAC and PACo follow the moves.

**Architecture:** The mechanisms first (transformers as models, configs, presets as files, composites), then the moves, then the workflow out, then one class per concept. The layers, lowest first: `base` < `algorithms` < `dataio` < `transformers` < `runs` (new). A module imports only its own layer and those below. Every task ends with every suite green.

**Tech Stack:** Python 3.14, pydantic 2.13 (`sigpipe.base.Model`), PyYAML, pytest, pyright (strict), ruff, uv (`--no-sync`).

**Spec:** `sigpipe/docs/superpowers/specs/2026-12-04-homogeneous-sigpipe-design.md` (plan 2).

## Global Constraints

- Results unchanged: every file a run writes stays the same. `active_p2` and `passive_p2` (never P1 nor the test profiles) are processed against `~/tmp/homogeneous-baseline` with `PACo/scripts/same_outputs.py`.
- Old runs load: PAC's `data/output` and `~/tmp/p2check`.
- Nothing PAC's UI or PACo's agent can see changes: preset names, stage names, method and parameter names, the override format, the presets' JSON Schemas.
- No shims: no `sigpipe.masw` import anywhere at the end, one base class.
- sigpipe imports no repo built on it and names no workflow (no assistant, agent, QC, gate, workflow, PAC or PACo).
- PAC and PACo only follow the moves: imports, and calls where an API changes. Nothing is spent on the old workflow and agent; PACo's slow tests are not run (the user, 2026-12-05).
- `uv run --no-sync` in sigpipe, `UV_NO_SYNC=1` in PAC and PACo. Commits local, no Co-Authored-By; PAC and PACo with `SKIP=fast-tests` after their suites ran by hand.
- pyright 0 errors (sigpipe, PAC, PACo src and tests), ruff clean, numbers grouped by thousands.
- `--basetemp` under `~/tmp`, removed after; long runs detached.

## Review Focus

1. **A pickled preset or model:** run workers receive presets pickled, and generated models are found by module and name. A generated model moved to another module still unpickles in a worker.
2. **A value checked and changed:** a transformer's parameters checked when built must reach the algorithm as given (an int stays an int), or a file's numbers change.
3. **An old run's record:** `run.json` files written before the moves (an older preset's stages, removed stages) still load.
4. **An import cycle between layers:** a module moved below something it imports. The layer test catches it.
5. **A string path:** `monkeypatch.setattr("sigpipe.masw....")` or a module path written in a file. Rewritten with the imports, and none written in run files.

---

### Task 1: Transformers are models

**Files:** `src/sigpipe/base/transformer.py`, `src/sigpipe/base/methods.py` (new: from `masw/presets/generation.py`, generic), every module of `src/sigpipe/transformers/`, `tests/base/test_transformer.py`.

- [ ] **Step 1: Tests.** `Filter(method="iir", fmin=5.0, fmax=50.0)` builds; `Filter(method="iir", fmin="x")` and `Filter(method="iir", nope=1)` raise `ValidationError` naming the parameter; `Filter(method="nope")` raises naming the methods available; `Filter(method="iir", fmin=5).params["fmin"]` is the int 5 (kept as given); a transformer equals another built alike, and `replace` works; pickle round trip. Run: fail.
- [ ] **Step 2:** `Transformer` derives from `Model` (its type parameters kept for pyright). A transformer with methods declares its registry as a `ClassVar`; `method` and `params` are its fields; a `before` validator gathers the keywords that are not fields into `params`; an `after` validator checks `params` against `method_model(...)` (the method's parameters, from its signature, every one but the data; `**params` methods accept any key). A transformer without a method has its settings as fields. Positional calls become keyword calls (pyright finds them).
- [ ] **Step 3:** `masw/presets/generation.py` keeps only the preset-specific part (stages, bounds, units) and builds on `base/methods.py`.
- [ ] **Step 4:** sigpipe's suite, PAC's, PACo's fast suite, pyright, ruff. Expected: green.
- [ ] **Step 5: Commit** in sigpipe (and PAC, PACo if a call changed): "Transformers are models: a method and its parameters, checked against the method's signature when built, kept as given".

### Task 2: Pipelines are models; configs are files

**Files:** `src/sigpipe/base/pipeline.py`, `src/sigpipe/base/explaining.py` (new: from `masw/presets/explaining.py`, generic), `src/sigpipe/transformers/registry.py` (new: every transformer by name), `src/sigpipe/transformers/config.py` (new), `pyproject.toml` (PyYAML), `tests/transformers/test_config.py`.

- [ ] **Step 1: Tests.** A pipeline written as YAML and read back equals it; an unknown transformer name, an unknown key and a wrong value each raise one line saying what to fix; `>>` composes as today; `Pipeline.run` as today.
- [ ] **Step 2:** `Pipeline` derives from `Model` (`steps: list[Transformer]`, each step written with its transformer's name). `write_config(pipeline, path)` and `read_config(path) -> Pipeline` in `transformers/config.py`; the explanations of `masw/presets/explaining.py` move to `base/explaining.py`, generic, and the presets use them.
- [ ] **Step 3:** Suites, pyright, ruff. Commit: "Pipelines are models, and a config file is a pipeline: YAML, its transformers by name, its mistakes explained one per line".

### Task 3: Presets are files; MASW's pipelines are composites

**Files:** `src/sigpipe/algorithms/presets/` (new: `active.yaml`, `passive.yaml`, `passive_active.yaml`, the models generated from them, making, resolving, schemas), `src/sigpipe/transformers/composites/` (MASW's image and preprocessing pipelines), `masw/presets/` and `masw/pipelines/` removed, PAC and PACo imports.

- [ ] **Step 1: Tests.** Before any change, each preset's JSON Schema and `model_json_schema()` of every generated model are written to `~/tmp/plan2/schemas-before.json`. After: equal. Every preset, its pipelines written as configs and read back, equal. `make_preset` and `apply_overrides` refuse and explain as today (their existing tests).
- [ ] **Step 2:** `stages.py`'s definitions become the three YAML files (each stage: its registry, the methods offered, defaults, bounds, units, null meanings, fixed parameters); the preset models are generated from them on `base/methods.py`, registered under their module for pickle. Overrides stay partial configs checked by the same models.
- [ ] **Step 3:** `build_active_pipeline`, `build_passive_pipeline`, `build_passive_active_pipeline` and `build_preprocessing_pipeline` become composite transformers built from a preset (with the window and folders as fields); `build_image_pipeline` and `image_of` keep their behaviour.
- [ ] **Step 4:** Suites, pyright, ruff. Commit in sigpipe, PAC and PACo: "Presets are files and MASW's pipelines composites: …".

### Task 4: The moves, and the runs a layer

**Files:** every module left in `src/sigpipe/masw/`; the new `src/sigpipe/runs/`; `tests/` alike; PAC's and PACo's imports (`~/tmp/plan2/move_imports.py`, by name, strings included).

Destinations (the spec's table, with the layer rule; a module that uses a transformer only to draw, save or load calls the function that transformer calls):

| masw today | after |
|---|---|
| `profiles/models.py` | `base/profile.py` |
| `profiles/loading.py`, `summary.py` | `dataio/profile/` |
| `windows/models.py` | `base/window.py` |
| `windows/building.py` | `algorithms/windowing/` |
| `quality/*` | `algorithms/quality/` (`spectra.py`: `dataio/stream/`) |
| `picks.py`, `modes.py` | `dataio/dispersion/` |
| `inversion/priors.py`, `measuring.py` | `algorithms/inversion/` (reading its files: `dataio/inversion/`) |
| `inversion/window.py`, `petro/window.py` | `transformers/` (a window's inversion) |
| `inversion/section.py`, `summary.py`, `petro/section.py`, `measuring.py` | `dataio/velocity_model/`, `dataio/inversion/`, `dataio/petro_model/` |
| `runs/models.py`, `history.py`, `origin.py`, `locking.py`, `writing.py` | `dataio/run/` |
| `runs/processing.py`, `scheduling.py`, `caching.py`, `stopping.py`, `finding.py`, `workspace.py`, `petro/line.py` | `runs/` |

- [ ] **Step 1: Test.** `tests/test_homogeneity.py` gains: no layer imports a layer above it; no `masw` package. Run: fail.
- [ ] **Step 2:** `git mv` each module; its names re-exported where today's package re-exports them; imports rewritten by name in sigpipe, PAC and PACo.
- [ ] **Step 3:** Suites, pyright, ruff; `active_p2` and `passive_p2` processed and compared with the baseline; old runs load. Expected: no difference.
- [ ] **Step 4: Commit** in the three repos: "masw dissolved into sigpipe's layers: …".

### Task 5: No workflow in sigpipe

**Files:** `dataio/run/history.py`, `dataio/run/origin.py` and the modules naming the workflow; `PACo/src/paco/qc/` (the QC log, the QC process's checks, the roles); PAC's readers.

- [ ] **Step 1: Test.** `tests/test_homogeneity.py` gains: no word of the workflow (assistant, agent, QC, gate, workflow, PAC, PACo) in sigpipe's code, names, docstrings or messages. Run: fail.
- [ ] **Step 2:** The QC log (`qc_log.jsonl`, its lock, events and readers), `checks_current` and the roles' names move to PACo; PAC reads them through PACo. sigpipe keeps, in neutral words: each window's results and attempts, a change log whose actor is any string, locks whose owner is any string, and the time of the last automatic pick (its key in files unchanged). Docstrings say what a thing is, not who shows it.
- [ ] **Step 3:** Suites, pyright, ruff; the files a run writes unchanged (P2). Commit in the three repos: "No workflow in sigpipe: …".

### Task 6: One class per concept

**Files:** `base/velocity_model.py`, `base/petro_model.py`, the sections' modules.

- [ ] **Step 1: Tests.** `VelocityModelsSection.to_grid` returns `VelocityGrid` (vs, vs_std, ground, floor, positions, elevations; vp and rho optional); `PetroModelsSection.to_grid` returns `PetroGrid`; their values as today's arrays.
- [ ] **Step 2:** One `VelocityGrid` and one `PetroGrid` in `base`; the bare arrays and masw's copies gone; any other pair found for one concept merged and listed in the ledger.
- [ ] **Step 3:** Suites, pyright, ruff. Commit: "One class per concept: …".

### Task 7: The checks

- [ ] **Step 1:** P2 processed and compared with the baseline (same files but times and run IDs), old runs load, processing time within 5 % of the baseline's.
- [ ] **Step 2:** The homogeneity test whole; pyright and ruff on the three repos.
- [ ] **Step 3:** `PAC/TASKS.md` (plan 2 done) and `PAC/REPOS.md` (sigpipe's layers) updated; `~/tmp/homogeneous-baseline` removed once compared.
