# Everything on sigpipe: two grounds, conversions to the elastic column, one forward, no copies

2026-12-05. Design, from the user's direction the same day; my calls are marked. Two plans follow it.

## Why

The user, 2026-12-05:
- "Unify (if not already done) the concepts of layers, soil models etc. I just thought about it thinking about the under layers we can add to the petro physical model. [...] it would be nice that every thing about forward an inversion were unified and simple in sigpipe and then the other repos that use sigpipe."
- "i would prefer to keep petro and seismic separated, but with soil columns needing a conversion to elastic columns or something like that. is someday i add something else"
- "I need everything to follow sigpipe in a unified way. No remake of objects that serve the same purpose. And not only for soils etc, for everything"

Today one layered elastic ground has five forms:
- sigpipe's `VelocityModel`, with the inversion's spread inside it;
- `UnderLayer`;
- the GPDC text silex's cards hold;
- the seismic forward's bare lists with a Vp/Vs ratio;
- synthlines' `columns.column` and its `Layers`.

A soil column has three forms:
- sigpipe's `PetroModel`: its N sits beside its soils, and its non-slipping share, grains, fluids, g, pressure model and step are seven keywords passed beside it;
- synthlines' app's `Soil`;
- silex's `GenerationConfig` and `RockPhysicsConstants`.

The forward is nine functions: `fwd_seismic_phase`, `fwd_model_phase`, `fwd_seismic_all_modes`, `model_modes`, `fwd_function`, `fwd_petro_phase`, `fwd_petro_all_modes`, `FORWARD_METHODS` and `forward_model_all`.

Beyond the grounds, the repos copy sigpipe's objects:
- PAC's API remakes sigpipe's sections and curves: `PetroSectionOut` is `PetroGrid` field for field, `PseudoSectionOut` is `PseudoSection`, `ContinuousSectionOut` is `RockPhysicsGrid`. It holds two `PseudoSectionComparisonOut` beside sigpipe's `ComparisonGrids`, and four copies of a window's observed and predicted curves.
- silex's checkpoint remakes sigpipe's Silex card and vocabulary: both read the same two files.
- Data classes: PAC, PACo and silex hold 111 dataclasses and 3 NamedTuples beside sigpipe's models, and 197 pydantic models of their own base.

## Goals

- Two ground models, as the user wants them:
  - seismic: `VelocityModel`, the elastic column;
  - petro: `PetroModel`, the soil column on its under layers.
- Every other way to describe a ground converts to a VelocityModel:
  - the rock physics converts a PetroModel;
  - Vp and density from Vs at a ratio convert the seismic inversion's Vs.
  - A new way (a gradient, another rock physics) adds its conversion and nothing else.
- One forward, on a VelocityModel.
- Both inversions give these models.
- No object in any repo serves the purpose of one in sigpipe. The repos use sigpipe's, and sigpipe holds the concepts two repos share.
- One kind of data class in every repo: sigpipe's `Model`.

## Non-goals

- A mixed column of soil and elastic layers (the user).
- New equations: the rock physics, the forward's root finding and the samplers stay as they are.
- The old workflow and agent:
  - in PACo: `qc`, `autonomous`, `agent`, `evaluation`, `inversion`, `choices`, `server`, about 35,000 lines and 200 classes;
  - in PAC: `io/quality` and its router, about 9,000 lines, plus its chat (`agent.py`, `assistant.py`). PAC's processing, picking and inversions read its measures and its picks' origin until the switch.
  - The new workflow replaces them, then the agent decision (the user: "we are replacing the workflow and agent so many things will go away anyway"). They follow sigpipe's moves only.
  - Their copies go with them at the switch: PAC's QC log models of PACo's, PACo's `Metric` of sigpipe's `Measure`, PAC's `SavedSpectra` of `TraceSpectra`, PAC's `SoilColumn` of `PetroModel`, PACo's job manager beside PAC's, and PAC's LLM settings beside PACo's.

## Anti-goals

- **Different numbers.** Every curve, profile, section, line and file stays the same. Where two of today's paths compute one thing differently, each keeps its own numerics. The forward's Vp from Vs is float32 and the samplers' is float64.
- **Things that no longer load:** old runs, PACo's library, synthlines' line files and drawings, Silex cards and datasets.
- **Slower code:** the inversion, sections, lines and the app stay within 5 % of today's time.
- **Old names kept as aliases.**

## Constraints

- sigpipe imports no repo and holds no workflow.
- Commits stay local, run with `UV_NO_SYNC=1`, and carry no co-author line.
- Silex's network stays the optional `silex` extra; the rock physics and the forward need none.
- Files keep their form. Where a model's own JSON differs from a file, the writer keeps the file's.

## Approaches

**Grounds.**
1. One mixed column, every layer elastic or a soil: my first proposal. Refused by the user. It is also slow: the inversion's smooth models have 2,000 one-centimetre layers. As layer objects, one takes 4.8 ms to build; as today's tuples, 0.2 ms. Sections load one per window. And the rock physics only holds soils from the surface down.
2. Two models, and conversions to the elastic column: the user's. Chosen.

**The repos' copies.**
1. Each repo keeps its wire and file copies of sigpipe's objects.
2. The repos use sigpipe's objects, their JSON the wire form, and sigpipe holds the concepts two repos share.

The user chose (2): "no remake".

## Design

### Two kinds of ground, the same shape

The user, 2026-12-05, when I had kept `Elastic` in synthlines and moved `Soil` to sigpipe: "why not both", "i would like symmetry between seismic/elastic and petro/soils" (typos corrected). Each kind has a layer's material and a column, both in sigpipe, the two columns built alike: each layer's values side by side, the top layer first. Objects per layer would make the inversion's 2,000-layer models several times slower to load (4.8 ms a model against 0.2 ms).

| | seismic | petro |
|---|---|---|
| a layer's material | `Elastic`: vs, vp, rho | `Soil`: a type or its own properties, its N, its share of contacts that do not slip |
| a column | `VelocityModel`: each layer's thickness, vs, vp, rho | `PetroModel`: each layer's thickness, soil, n, frac |
| its own | the inversion's Vs spread | the water table, the under layers (a VelocityModel) |

A soil column converts to an elastic one (`elastic`), and the forward takes elastic columns. The materials are what a drawing's regions hold (synthlines), each tagged by its kind, their checks moved with them.

### The elastic column: VelocityModel

- **Fields.**
  - Each layer's `thickness`, `vs`, `vp` and `rho`, top down. The last is the half-space: its thickness is how deep it is drawn, 0 allowed, and the forward takes it as infinite.
  - `vs_std`: each layer's Vs spread; zeros when not given, an exact model's (a true ground, a conversion's), as every such model holds today.
  - `position`: its z is the ground's elevation; unknown when not given (a card's substratum, a forward's input).
  - Its five columns of one length (today three are checked).
  - The field names are VelocityGrid's (my call): `thicknesses`, `vs_s`, `vs_p`, `rhos` and `vs_s_std` read badly beside every other model. No file holds those names: the CSVs name their own columns.
- **Kept:** its sampling, smoothing, sections and CSV. A half-space without thickness is reached at its top when smoothed.
- **Replaces:**
  - `UnderLayer`.
  - The GPDC text: read into a VelocityModel, and written back as GPDC where a file holds it (silex's cards), by one annotated field type.
  - synthlines' `Layers`: a line file's `layers` is a VelocityModel tagged by its kind, its YAML unchanged. synthlines keeps `column()`, which already builds a VelocityModel, checked as a column a person writes must be (two layers at least, Vp above Vs·√2), and its water table.
  - The bare lists.
- **`VelocityModel.from_vs(thickness, vs, vp_vs, position)`:** the conversion of a Vs-only model: Vp is Vs at the ratio, density by Gardner from Vp (the inversion's models are built so).

### The soil column: PetroModel

- **Fields,** side by side as VelocityModel's:
  - each layer's `thickness`, `soil` (a SoilType or its own SoilProperties), `n` (its grains' coordination number) and `frac` (its share of contacts that do not slip; 0.3 each when not given), from the surface down;
  - `water_table_depth`: 0 allowed, a saturated ground (my call: synthlines' drawings allow it, and the rock physics computes it);
  - `under`: its under layers, a VelocityModel. None means its deepest sample is the half-space, as today;
  - `position`: unknown when not given.
- **`RockPhysics`:** the rock physics' constants as one model: the grains' and fluids' moduli and densities, the pressure model and g, by the names and with the values of silex's cards (`GrainProperties` and `FluidProperties` merge into it).
- **`rock_physics(model, settings, *, dz=0.01)`:** the profile, as today, its fields named for what they hold (depth, saturation, frame_shear, vs...), not silex's abbreviations (my call). One function: `soil_rock_physics` merges into it.
- **`elastic(model, settings, *, dz=0.01) -> VelocityModel`:** the conversion: the profile every dz over the under layers, exactly as the forward builds it today.
- **Its file keeps its form:** the soils, thicknesses, N and water table. The under layers are its Silex model's, on its card. The writer refuses a model its form cannot hold: a soil of its own properties, or another share.

### One forward

- **`dispersion(model, fs, mode=0, *, method="count") -> DispersionCurve`:** one Rayleigh mode's phase velocities, NaN where it does not exist.
- **`model_modes(model, fs, modes, *, threads=1) -> ndarray`:** modes 0 to `modes` − 1 in one array, NaN at or above the half-space's Vs (synthlines' modal generator).
- **`group_velocities(c, fs)`**, as today.
- No all-modes function, Love waves nor group curves: no caller asks for them (the two all-modes functions are only tested).
- **Where:** `sigpipe.algorithms.forward`, with the rock physics beside it in `sigpipe.algorithms.rock_physics` (my call: neither is an inversion's, and synthlines and silex use both).
- **The `Forward` transformer** takes VelocityModels. Its fs, mode, wave and method are its fields.
- **Gone:**
  - `fwd_seismic_phase`, `fwd_model_phase`, `fwd_seismic_all_modes`, `by_period` made the forward's own;
  - `fwd_petro_phase`, `fwd_petro_all_modes`;
  - `fwd_function`, which nothing calls;
  - `FORWARD_METHODS`, `vp_rho_from_vs`, `parse_under_layers` and `UnderLayer`.
- **The samplers' own forward** (`data.py`, and sigpipe-core's chains) stays theirs: it follows each root from the period before, as the chains do.

### The inversions

- **Seismic:** its models are VelocityModels, as today.
- **Silex:**
  - `SilexCard` is the whole `silex_params.json`, and its folder's name. Its generation config, the prior of the training columns, is sigpipe's `GenerationConfig` (silex's fields): its under layers a VelocityModel written as GPDC text, its rock physics a RockPhysics. santiludo's four keys of older cards are dropped, as silex drops them.
  - `predict` gives a PetroModel on the card's under layers.
  - The vocabulary is one model, `Vocab`, read by sigpipe and written by silex.
  - A Silex window's modelled curve keeps today's settings, numbers unchanged: sigpipe's default rock physics at a 1 cm step, while the training curves used the card's constants at 10 cm. That is for the user to decide, not changed here.
- **The inverted models' curves** (their files, figures and measures) are computed today from their Vs rounded to float32, not from their own Vp and density: an accident of an array's type. It is kept through plan 3, whose files must stay identical, then removed by its last task alone, a change of about 1e-7 checked as such (my call).

### Every repo on sigpipe's objects

**The rule.** Every class of a repo is either a concept sigpipe does not have, built on sigpipe's `Model`, or it is replaced by sigpipe's. sigpipe gains the concepts two repos share. The plan lists each class with its fate. Known now:

- **synthlines:**
  - `Layers`, `Elastic` and `Soil` (above);
  - its soils' rock physics through sigpipe's PetroModel;
  - its app's `Gather`, a record, becomes sigpipe's `Stream`.
- **silex:**
  - its 11 dataclasses become models;
  - `CheckpointParams` becomes `SilexCard`, `VocabData` becomes `Vocab`;
  - `RockPhysicsConstants` becomes `RockPhysics`;
  - `GenerationConfig` becomes the card's generation config;
  - `GeneratedSample` becomes a PetroModel and its curve, its dataset's text files unchanged.
- **PAC (what stays):**
  - the sections: `PetroSectionOut` → `PetroGrid`, `ContinuousSectionOut` → `RockPhysicsGrid`, `PseudoSectionOut` → `PseudoSection`, both `PseudoSectionComparisonOut` → `ComparisonGrids`, `VelocitySectionOut` and `SectionWindowOut` → `VelocitySection` and `SectionWindow`;
  - the curves: the four `PositionCurves` become one, of sigpipe's curves; `DispersionCurveOut` and `DispersionImageOut` become `DispersionCurve` and `DispersionImage`;
  - the records: `GatherResponse` and `SpectrumResponse` → `Stream` and `TraceSpectra`;
  - the rest: `Acquisition` → `Profile`, `WindowError` → `WindowOutcome`, its other classes onto `Model`.
  - The routers answer with sigpipe's objects (their arrays already written as lists, NaN as null), rounded where PAC rounds today.
  - The frontend reads their JSON. Its types are generated from the OpenAPI schema (my call: hand-written ones would remake the objects in TypeScript).
- **PACo (what stays):** the workflow, the synthetic library, scoring and yardstick, and the `qc` pieces the workflow reads (images, readings, windows, segments). Their dataclasses and NamedTuples become models, and their grounds are used as above.
- **Settings read from the environment** stay pydantic-settings' `BaseSettings`.

### The old workflow and the agent

- They are not migrated. They follow sigpipe's moves (imports, names) so they keep importing and running.
- Their copies go with them at the switch, when the new workflow and then the agent decision replace them (PAC's TASKS: the adaptive workflow).

## Checks

- **Numbers.** PAC's `active_p2` and `passive_p2` are processed and inverted (seismic and Silex) before and after: the run folders are the same, every file equal but times and run IDs.
  - synthlines: its suite's pins, plus a line of each ground kind and a drawing with soils, generated before and after.
  - silex: its generation pin.
- **Loading:** PAC's `data/output`, `~/tmp/p2check`, PACo's library, synthlines' line files and drawings, and the bundled Silex card.
- **Speed:** within 5 %, for an inversion, a section and a line.
- **Suites green:**
  - sigpipe;
  - synthlines (vitest, Playwright, pytest);
  - silex;
  - PACo's fast suite;
  - PAC (pytest, and its frontend's build).
- **Homogeneity,** by a test in each repo, as sigpipe's and `paco.workflow`'s: no dataclass, NamedTuple or pydantic BaseModel but sigpipe's `Model`, with `BaseSettings` allowed. PACo's and PAC's tests leave out the old workflow's packages, by name, until the switch.

## Plans

1. **Plan 3:** the grounds, the conversions, one forward and the inversions, in sigpipe, then every repo's uses of them.
2. **Plan 4:** every repo on sigpipe's objects: silex, synthlines, PACo's, and PAC's backend and frontend.

## Left to the builder

- names beyond those above, and the modules sigpipe's new shared concepts go to;
- each class's fate in the plans' lists, by the rule;
- the annotated GPDC field's form;
- where checking costs time in hot loops: objects built from inputs already checked, without checking them again.
