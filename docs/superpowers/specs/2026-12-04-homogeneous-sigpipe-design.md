# Homogeneous sigpipe: one kind of data class, and masw dissolved into sigpipe's layers

2026-12-04. Design, approved by the user the same day; two plans follow it.

Done, and superseded: the SDK design (2026-12-05) and the architecture (2026-12-08) say what sigpipe is now. Kept as the record of its day: synthlines, named below, was folded into PAC's Modeling page on 2026-12-09.

## Why

The user wants every repo built on sigpipe, the SDK, and their code "simple and homogeneous across all repos". They asked for two things:
- "if you could homogenize the base models we did in PAC or anywhere else with the base dataclasses of sigpipe, maybe we would not need both";
- "make sure the masw from sigpipe follows the same logic as the rest of sigpipe, with its pipelines etc., so it does not look like a side folder".

Today, sigpipe, PAC and PACo hold about 240 pydantic models and 180 dataclasses, some of them copies of each other. sigpipe itself uses both kinds. Its `masw` package (10,100 lines) is bigger than its base, algorithms and transformers together (9,600 lines). masw chains sigpipe's transformers, but around them it runs machinery of its own: presets, runs, quality, windows, modes, picks, and the inversion and petro runs.

## Goals

- One kind of data class, pydantic models, all on one base class in `sigpipe.base`. This covers every sigpipe class: 71 dataclasses, 36 pydantic models and the NamedTuple `Mode`.
- `masw` dissolved into sigpipe's layers (`base`, `algorithms`, `transformers`, `dataio`), plus one new layer that runs a pipeline over many items into folders. MASW's own parts sit in those layers like any other part: its presets, its pipelines, its quality measures, and its inversion and petro runs.
- One class per concept inside sigpipe.
- No workflow in sigpipe: none of its words, and its parts in PACo.
- PAC and PACo behave exactly as before, with their uses of sigpipe adapted.

## Non-goals

- PAC's and PACo's own classes moved onto the base, including PAC's copies of sigpipe objects for its API (`Acquisition`, `DispersionCurveOut`, `DispersionImageOut`…). That is the next step, after synthlines.
- The other repos. santiludo and synthetics import `sigpipe_core`, not sigpipe, and the rest import neither.

## Anti-goals

- Different results: every number and file a run writes stays the same.
- Old runs that no longer load: PAC's `data/output`, and `~/tmp/p2check` (step 1's P2 runs, kept for step 10).
- A change PAC's UI or PACo's agent can see: preset names, stage names, method and parameter names, and the override format stay as they are.
- Shims left behind: no `sigpipe.masw` imports at the end, and no second base class.

## Constraints

- sigpipe is not changed while the SPECFEM2D agent runs, since its runs use sigpipe's working tree.
- Commits stay local. `UV_NO_SYNC=1` / `--no-sync` throughout.
- sigpipe holds no workflow, names none of it, and imports no repo built on it.
- The SPECFEM2D branch's code moves into synthlines as built, and is adapted there to the new base.
- The unstaged change in `algorithms/inversion/rayleigh/seismic/forward.py` (`1000` written `1_000`) is left alone; only the user decides on it.

## Approaches

- **Data classes.** The user chose (1) pydantic models everywhere. They are already the majority, FastAPI and the agent's tools need them, and they validate and serialize data by themselves. The alternative was (2) dataclasses everywhere, with pydantic only at the edges, which would have meant rewriting the 240 models and losing their validators.
- **masw.** The user chose (1) dissolving it into the layers, with configs and runs made general. The alternative was (2) rebuilding it in place, which would have kept it a folder apart.

## Design

### The base class

`sigpipe.base.Model` is a pydantic `BaseModel`.

- **Config:** `frozen=True`, `extra="forbid"` (a misspelled key is an error), `arbitrary_types_allowed=True`.
- **Arrays:** an `Array` field type accepts a numpy array, or a list it converts with `np.asarray`, keeping its dtype.
- **Copies:** `replace(**changes)` returns a validated copy. It replaces `dataclasses.replace`.
- **Construction:** by keyword. Positional calls such as `Mode("M", 0)` become keyword calls; pyright's strict mode finds them all.
- **Checks:** today's `__post_init__` checks become `model_validator(mode="after")`. Inputs a class normalizes (sorted, converted) are handled with `mode="before"`.
- **Equality and hashing:** as the frozen dataclasses give them today. `Mode` still hashes and sorts as its tuple did.
- **Files keep their form**, as the anti-goals require. Wherever a model's own JSON would differ from what is written today (a mode written as a pair, NaN), the writer keeps today's form.
- **Old files:** the models that read files older runs wrote (the run's record, histories, profile summaries) declare `extra="ignore"`. These are the only exceptions to the base config; the plan lists them.
- **`StrictModel`:** becomes `Model`.

### Transformers are models; configs are pipelines

- **Transformers:** a transformer is built from a method and its parameters, e.g. `Filter(method="iir", **params)`, and looks the method up in an algorithms registry (`FILTERING_METHODS`…). `Transformer` derives from `Model`, with that method and those parameters as its fields. The parameters are checked against the method's own model, generated from the function's signature. `masw/presets/generation.py` already does this; it moves to `base` and works for every registry. A transformer with no method (`Load`, `Plot`…) has its settings as plain fields. Either way, a transformer is checked when it is built, not when it runs.
- **Pipelines:** `>>` composes transformers as today. `Pipeline` is a model too, so a pipeline written out is its config, and a config read back is the pipeline.
- **Config files:** YAML. They name each stage's transformer, from a registry of transformers like the algorithms' registries, with its method and parameters. Unknown names and keys are refused, each with a one-line explanation, as `presets/explaining.py` gives today.
- **MASW's pipelines:** today they are built by code (`build_active_pipeline`, `build_passive_active_pipeline`…). They become composite transformers, beside those sigpipe already keeps in `transformers/composites`, each built from its preset.
- **Presets:** active, passive and passive-active become preset files. A preset is data: the methods each stage offers, its defaults, bounds and units, and the parameters a pipeline sets itself (today `presets/stages.py`).
  - The preset models, generated from those files, keep the fields and JSON Schemas PAC's UI and PACo's agent use today.
  - An override is a partial config, checked by the same models (today `make_preset`, `apply_overrides`).
  - Fitting a preset to a profile, i.e. the values derived from its acquisition (`presets/resolving.py`), stays as functions run when a run starts.

### Runs

- **The new layer:** it runs a pipeline over many items into a folder. Its pieces are today's `masw/runs`, made general:
  - one folder per item, named as the application asks (MASW's `xmid_<x>`, as PAC's UI expects);
  - the run's record (`run.json`), each item's history, locks and atomic writes;
  - the image cache, the workers and stopping.
- **The record's format doesn't change**, so old runs load.
- **No workflow in sigpipe** (the user, 2026-12-04): sigpipe mentions no assistant, agent, QC process, gate or workflow, nor PAC or PACo, in its code, names, docstrings or messages. Today it does about 110 times in 36 files, mostly in `masw`.
  - What PAC and PACo share for their run folders and is generic stays in sigpipe, in neutral words: each window's results and earlier attempts; a change log whose actor is any string (today `Literal["agent", "gate", "user"]`); locks whose owner is any string; and which curves a person picked, from the time of the last automatic pick (today `assistant_at`).
  - What is the workflow's moves to PACo: the QC log (`qc_log.jsonl`, its events and readers), the QC process's checks (`checks_current`), and the roles' names. PAC reads them through PACo, as its chat already imports PACo.
  - PAC and PACo write the same values as today, so the files don't change.
- **synthlines:** its line file is read by the same config machinery. Its settings are models, and its errors are explained the same way.

### Where each part of masw goes

| masw today | after |
|---|---|
| `profiles` | `base` (Profile, Record, ProcessingMode) and `dataio` (loading a profile, its summary) |
| `windows` | `base` (the window and its parameters) and `algorithms` (building the windows) |
| `presets` | `base` (method models, configs, overrides, schemas, explanations); the three preset files; `algorithms` (fitting a preset to a profile) |
| `pipelines` | `transformers` (the composites) |
| `runs`, `workspace.py` | the new layer (running, cache, scheduling, stopping, finding runs, the workspace), `dataio` (the record, histories, curves' origin, locks, atomic writes), `base` (the record's models) and PACo (the QC log, the QC process's checks) |
| `quality` | `algorithms` (each measure with its limits) |
| `modes.py`, `picks.py` | `algorithms` (labelling a line's modes) and `dataio` (picks files) |
| `inversion`, `petro` | `algorithms` (priors, measures, sections), `transformers` (a window's inversion), `dataio` (section files and figures) and `base` (the grids) |

The builder names the modules, following what each layer already holds.

### One class per concept

- **The velocity grid:** `VelocityModelsSection.to_grid` returns six bare arrays, and masw's `VelocityGrid` (positions, elevations, vs, vs_std, ground, floor) holds the same section. They become one `VelocityGrid` in `base`, with optional vp and rho added.
  - synthlines uses it for its 2D grounds, since it also reads the sections PAC inverts. This is my call, and it revises the synthlines design, which gave synthlines a grid of its own: sigpipe already has one.
- **The petro grid:** `PetroGrid` and `PetroModelsSection.to_grid` become one in the same way.
- **The model base:** `StrictModel` becomes `Model`, and every generated model derives from it.
- **Any other duplicates:** every other pair of classes the builder finds for one concept is merged the same way and listed in the plan.

### PAC and PACo

- Their imports of `sigpipe.masw` move to the new places.
- Their code is adapted wherever it builds, copies or unpacks sigpipe's objects: keyword construction, `replace`, `model_dump`.
- Their own classes stay as they are until the next step.

## Checks

- **Results unchanged:** PAC's `active_p2` and `passive_p2` (never P1 nor the test profiles, the user), processed before and after, give the same run folders, with every file equal except times and run IDs. PACo's slow suite is not rerun (the user: too long): PACo's one fast suite, built after plan 1, tests the result.
- **Old runs load:** PAC's `data/output` and `~/tmp/p2check`.
- **Suites green:** sigpipe, PACo's fast and slow suites, and PAC.
- **Speed:** processing `active_p2` and `passive_p2` takes within 5 % of today's time.
- **Round trip:** every preset, written as a config and read back, gives the same pipeline, and the presets' JSON Schemas are the same before and after.
- **Homogeneity, by a test:** sigpipe holds no dataclass, no NamedTuple, no model base but `Model`, no `masw` package, and none of the workflow's words.

## Plans

1. **The one base class:** every sigpipe data class moves onto `Model` in place, masw included, with PAC and PACo adapted.
2. **masw dissolved:**
   - transformers as models, and configs;
   - the presets as files, and MASW's pipelines as composites;
   - the runs made general, and the workflow's parts moved to PACo;
   - the moves, and one class per concept;
   - PAC's and PACo's imports moved.

Both start once the SPECFEM2D agent is done. synthlines follows them.

## Left to the builder

- names: the modules, the new layer, `Model`, `Array`;
- the config file's exact layout;
- the order of the moves;
- the list of models that keep reading old files with extra keys ignored;
- the duplicates found beyond the grids;
- hot loops where checking costs time: there, objects are built from inputs already checked, without checking them again.
