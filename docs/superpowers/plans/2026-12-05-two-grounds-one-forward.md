# Two grounds and one forward (plan 3) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** sigpipe's two kinds of ground, seismic and petro, each a layer's material and a column of one shape; the soil column converted to the elastic one; one forward on elastic columns; the Silex card whole; every repo on them; every result unchanged.

**Architecture:** In place on each repo's `agent/workflow` branch, no worktree (the user's standing choice). Each task changes sigpipe, then its users (synthlines, silex, PACo, PAC); the old workflow and agent follow sigpipe's moves only. The P2 lines, synthlines' lines and PACo's scores made before (Task 1) are made again after (Task 6) and compared file by file; Task 7 then changes one thing alone.

**Tech Stack:** Python 3.14, pydantic 2.13 (sigpipe's `Model`), numpy, scipy, sigpipe-core (surf96's count), pytest, pyright, ruff.

**Spec:** `sigpipe/docs/superpowers/specs/2026-12-05-everything-on-sigpipe-design.md`

## Global Constraints

- sigpipe imports no repo and holds no workflow.
- Commits stay local, run with `UV_NO_SYNC=1` (`SKIP=fast-tests` in PACo), and carry no co-author line.
- Silex's network stays the optional `silex` extra; the rock physics and the forward need none.
- Files keep their form. Where a model's own JSON differs from a file, the writer keeps the file's.
- Every curve, profile, section, line and file stays the same through Task 6; nothing that loads today stops loading; an inversion, a section and a line stay within 5 % of today's time; no old name kept as an alias.
- P2 profiles only (`active_p2`, `passive_p2`), never P1 nor the test profiles.
- pyright 0 errors and ruff clean in every repo touched; numbers grouped by thousands with `_`.
- The old workflow (PACo's `qc`, `autonomous`, `agent`, `evaluation`, `inversion`, `choices`, `server`; PAC's `io/quality`, its router and the chat) follows sigpipe's moves only.
- `--basetemp` under `~/tmp`; temp cleaned after.

## Review Focus

1. A column whose half-space has no thickness (GPDC's `0`, a line file's `layers` as the README writes them) where thicknesses are summed: sampling, smoothing, sections, synthlines' modes and meshes. Expected: the half-space ignored, as today's 1_000 m one is. Tests: Task 2.
2. Files written before: velocity and soil models' CSVs, the bundled card with santiludo's keys, synthlines' drawings and line files. Expected: they load unchanged. Tests: Tasks 4, 5 and 6.
3. A soil column its file cannot hold (a soil of its own properties, a share other than 0.3). Expected: saving refuses it, saying why, and writes nothing. Test: Task 4.
4. A saturated column (water table at 0) and one whose table lies at its bottom. Expected: the profile today's `soil_rock_physics` gives. Test: Task 4.
5. A section of soil columns holding a soil of its own properties. Expected: its grid refuses it, saying a section's grid holds soil types. Test: Task 4.

## The checks (outside the repos, in `~/tmp/p3`)

- `make.sh PHASE` (detached, about 16 min): PAC's P2 runs (`active_p2/20261201-123632-f14a`, `passive_p2/20261130-211032-319f`) on reflink copies, inverted by PAC's own runners (seismic seeded 11, 20_000 iterations; then Silex), and its API's answers dumped (`pac.py`); synthlines' lines of each ground kind and a drawing's grid with soils (`sl.py`); PACo's scores on library lines 0 and 5; the old runs loaded (`PACo/scripts/load_runs.py`).
- `compare.sh A B`: each part's differences (`same_outputs.py`, `same_api.py`), a line a part, then the times side by side.
- `suites.sh`: the five repos' fast suites, a line each.
- `pins.txt`: today's numbers (rock physics, soil and seismic curves, `model_modes`), pinned in Tasks 3 and 4's tests.

---

### Task 1: The baseline, before any change

**Files:** `~/tmp/p3/{pac.py, sl.py, make.sh, compare.sh, same_api.py, suites.sh, pins.txt}`

- [x] **Step 1:** `~/tmp/p3/make.sh before`, detached. Expected: `~/tmp/p3/before/done`, every line of `steps.txt` `exit=0`.
- [x] **Step 2:** The PAC part run twice on two windows a line. Expected: equal but times.
- [x] **Step 3:** Today's numbers into `pins.txt`.

Test: `test -f ~/tmp/p3/before/done && ! grep -v "exit=0" ~/tmp/p3/before/steps.txt`

---

### Task 2: The elastic column

**Files:**
- Modify: `sigpipe/src/sigpipe/base/velocity_model.py`
- Modify (fields renamed): sigpipe `algorithms/inversion/rayleigh/seismic/{mcmc,forward}.py`, `algorithms/inversion/{measuring,registry}.py`, `dataio/velocity_model/*.py`, `dataio/inversion/{forward,plotting,line,measuring}.py`, `transformers/forward.py` and their tests
- Modify: synthlines `grounds/{columns,kinds}.py`, `app/shapes.py`, `algorithms/{drawing,mesh,shots,fullwave,modes}.py` and their tests
- Modify: PACo `synthetic/scoring.py`, `scripts/synthetic_sheet.py`, `autonomous/atlas.py`, `tests/synthetic/test_synthetic_scoring.py`; PAC `io/quality/inversion.py`
- Test: `sigpipe/tests/base/test_velocity_model.py` (new), `synthlines/tests/grounds/test_kinds.py`

**Interfaces:**
- Produces: `VelocityModel(thickness, vs, vp, rho, vs_std=<zeros>, position=UNKNOWN_COORDINATE)`, each column a `tuple[float, ...]`, the top layer first; `VelocityModel.from_vs(thickness, vs, vp_vs, position=UNKNOWN_COORDINATE) -> VelocityModel` (float64: vp = vs·vp_vs, rho = 0.32·vp + 770); `Elastic(kind="elastic", vs, vp, rho)` (moved from synthlines with its checks); `from_gpdc(text) -> VelocityModel`, `to_gpdc(model) -> str`, `type GPDC = Annotated[VelocityModel, ...]` (text in, text out in JSON); synthlines' `Layers(VelocityModel)` tagged `kind: Literal["layers"]`.

- [ ] **Step 1: The failing tests** in `tests/base/test_velocity_model.py`:

```python
ROCK = {"vp": (500.0, 900.0), "rho": (1_800.0, 2_000.0)}

def test_its_five_columns_are_of_one_length():
    with pytest.raises(ValidationError, match="same length"):
        VelocityModel(thickness=(2.0, 3.0), vs=(200.0, 400.0), vp=(500.0,), rho=(1_800.0, 2_000.0))

def test_only_the_half_space_may_have_no_thickness():
    VelocityModel(thickness=(2.0, 0.0), vs=(200.0, 400.0), **ROCK)
    with pytest.raises(ValidationError, match="thickness"):
        VelocityModel(thickness=(0.0, 3.0), vs=(200.0, 400.0), **ROCK)

def test_an_exact_model_has_no_spread_and_stands_nowhere_unless_placed():
    model = VelocityModel(thickness=(2.0, 3.0), vs=(200.0, 400.0), **ROCK)
    assert model.vs_std == (0.0, 0.0) and math.isnan(model.position.x)

def test_from_vs_is_the_inversion_s_gardner():
    model = VelocityModel.from_vs((2.0, 3.0), (200.0, 400.0), 1.77)
    assert model.vp == (354.0, 708.0) and model.rho == (0.32 * 354.0 + 770.0, 0.32 * 708.0 + 770.0)

def test_a_half_space_without_thickness_is_reached_at_its_top():
    smooth = VelocityModel(thickness=(2.0, 0.0), vs=(200.0, 400.0), **ROCK).smoothed(0.1, 4.0)
    assert smooth.vs[0] == pytest.approx(200.0) and np.allclose(smooth.vs[20:], 400.0)

def test_gpdc_text_reads_and_writes_back():
    text = "5 2000 1000 2000\n0 4000 2000 2500\n"
    model = from_gpdc(text)
    assert (model.thickness, model.vp, model.vs, model.rho) == (
        (5.0, 0.0), (2_000.0, 4_000.0), (1_000.0, 2_000.0), (2_000.0, 2_500.0))
    assert to_gpdc(model) == text

def test_a_gpdc_field_takes_and_gives_the_text():
    class Card(Model):
        under: GPDC
    card = Card.model_validate({"under": "5 2000 1000 2000\n0 4000 2000 2500\n"})
    assert json.loads(card.model_dump_json())["under"] == "5 2000 1000 2000\n0 4000 2000 2500\n"

def test_an_elastic_material_has_a_positive_poisson_ratio():
    Elastic(vs=200.0, vp=400.0, rho=1_800.0)
    with pytest.raises(ValidationError, match="sqrt"):
        Elastic(vs=200.0, vp=250.0, rho=1_800.0)
```

And in synthlines' `tests/grounds/test_kinds.py`: `test_a_layers_half_space_thickness_is_ignored`: a `layers` ground with the half-space 0 m thick gives `phase_velocities` (modes 0 and 1, 5 to 60 Hz) equal to the same ground's with 10 m; and its `model_dump(mode="json")` holds exactly `kind, thickness, vs, vp, rho`.

- [ ] **Step 2:** `uv run --no-sync pytest tests/base/test_velocity_model.py -q -p no:cacheprovider --no-cov`. Expected: FAIL (no field `thickness`).
- [ ] **Step 3: Implement** in `velocity_model.py`: the fields in that order, `vs_std` defaulting by `Field(default_factory=lambda data: (0.0,) * len(data.get("vs", ())))`; one validator: the five lengths equal, every thickness > 0 but the last's, which is ≥ 0; `smoothed`: above a half-space without thickness, its top's point takes its value (no boundary average, no center); `from_vs`; `Elastic` moved as is; `from_gpdc`/`to_gpdc` (`f"{value:.15g}"`, a line a layer, the half-space's thickness 0 kept) and `GPDC` (a `BeforeValidator` reading a str, a `PlainSerializer(to_gpdc, when_used="json")`).
- [ ] **Step 4: Every use renamed**, pyright listing them in each repo. synthlines: `Layers(VelocityModel)` with `kind`, its validator `columns.check(self)`, `vs_std` and `position` excluded from its dumps (a line file's `layers` are written as today); `columns.column()` stays, checking through `check()`: two layers at least, every value positive, every thickness but the half-space's positive, Vp above Vs·√2; `app/shapes.py` imports sigpipe's `Elastic`.
- [ ] **Step 5:** `~/tmp/p3/suites.sh`, and pyright and ruff in the five repos. Expected: every line `exit=0`; 0 errors.
- [ ] **Step 6: Commit** in each repo touched: "The elastic column: thickness, vs, vp, rho, its spread and position; Elastic; GPDC text".

Test: `~/tmp/p3/suites.sh`

---

### Task 3: One forward

**Files:**
- Create: `sigpipe/src/sigpipe/algorithms/forward.py` (from `algorithms/inversion/rayleigh/seismic/forward.py`, deleted)
- Modify: sigpipe `algorithms/inversion/rayleigh/petro/forward.py`, `algorithms/inversion/{registry,measuring}.py`, `algorithms/inversion/rayleigh/seismic/{mcmc,data}.py`, `transformers/forward.py`, `dataio/inversion/{forward,plotting}.py`, `dataio/petro_model/window.py`
- Modify: synthlines `algorithms/modes.py`; silex `src/silex/generation.py`, `experiments/grand_est/invert_qc.py`; PACo `autonomous/atlas.py`
- Test: `sigpipe/tests/algorithms/test_forward.py` (new; `test_inversion_surf96.py`'s and `test_model_modes.py`'s tests moved into it), `tests/transformers/test_forward_transformer.py`

**Interfaces:**
- Consumes: Task 2's `VelocityModel`, `from_vs`, `from_gpdc`.
- Produces: in `sigpipe.algorithms.forward`: `type Method = Literal["count", "thin_layers"]`; `dispersion(model: VelocityModel, fs: np.ndarray, mode: int = 0, *, method: Method = "count") -> DispersionCurve` (DispersionError where the fundamental mode is missing, ValueError for another method); `model_modes(model, fs, modes, *, threads=1) -> np.ndarray`; `group_velocities(c, fs) -> np.ndarray`; `float32_vs(model, vp_vs) -> VelocityModel` (the inverted models' curves' numerics: their Vs rounded to float32, Vp and density from it in float32; Task 7 removes it). `Forward(fs, mode=0, method="count")` on VelocityModels. `fwd_petro_phase(petro_model, mode, fs, *, under: VelocityModel | None = None, ...)` until Task 4.

- [ ] **Step 1: The failing tests**, pinned on today's functions (`pins.txt`), `FS = np.array([5.0, 10.0, 20.0, 40.0])`:

```python
def test_a_vs_only_model_s_curve_is_today_s():
    model = float32_vs(VelocityModel.from_vs((2.0, 4.0, 1_000.0), (150.0, 280.0, 500.0), 1.77), 1.77)
    np.testing.assert_array_equal(dispersion(model, FS, 0).vs, [430.1274108886719, 388.35577392578125, 255.12435913085938, 153.19708251953125])
    np.testing.assert_array_equal(dispersion(model, FS, 1).vs, [np.nan, np.nan, 376.8265380859375, 251.57003784179688])

def test_a_model_s_curve_with_its_own_vp_and_density_is_today_s():
    np.testing.assert_array_equal(dispersion(OWN, FS).vs, [453.0176696777344, 430.6097412109375, 328.7825012207031, 161.9166259765625])
    # OWN: thickness (2, 4, 10), vs (150, 280, 500), vp (350, 700, 1500), rho (1700, 1850, 2000)

def test_model_modes_are_today_s():
    np.testing.assert_array_equal(model_modes(OWN, FS, 3), PINNED_MODES)  # pins.txt's "modes"

def test_the_forward_transformer_takes_elastic_columns():
    assert Forward(fs=FS).transform([OWN])[0].vs.tolist() == dispersion(OWN, FS).vs.tolist()
    with pytest.raises(TypeError):
        Forward(fs=FS).transform([SOIL_COLUMN])
```

- [ ] **Step 2:** `uv run --no-sync pytest tests/algorithms/test_forward.py -q -p no:cacheprovider --no-cov`. Expected: FAIL (no module `sigpipe.algorithms.forward`).
- [ ] **Step 3: Implement** `forward.py`: `dispersion` and `model_modes` on the model's own layers (km, km/s, g/cm³, float64), the count or the thin-layer method as today's `_phase`, `by_period` private; `group_velocities` as is; `float32_vs`. Gone: `fwd_seismic_phase`, `fwd_model_phase`, `fwd_seismic_all_modes`, `fwd_petro_all_modes`, `fwd_function`, `vp_rho_from_vs` (mcmc builds its models by `from_vs`), `FORWARD_METHODS`, `_fwd_rayleigh`, `parse_under_layers`, `UnderLayer` (the soil forward takes its under layers as a VelocityModel, `from_gpdc` of the card's text, and models through `dispersion`).
- [ ] **Step 4: Its users:** the inverted models' curves (`forward_model_all`, the window's figure, `mode_checks(model, curves, vp_vs, modes=3)` taking the median model) through `float32_vs`; synthlines' modes, silex's generation, PACo's atlas on the new names.
- [ ] **Step 5:** `~/tmp/p3/suites.sh`; pyright and ruff. Expected: every line `exit=0`; 0 errors.
- [ ] **Step 6: Commit** in each repo touched: "One forward: dispersion, model_modes and group_velocities of an elastic column".

Test: `~/tmp/p3/suites.sh`

---

### Task 4: The soil column and its conversion

**Files:**
- Modify: `sigpipe/src/sigpipe/base/petro_model.py` (`Soil`, `PetroModel`; `GrainProperties` and `FluidProperties` gone; the profile's fields named)
- Create: `sigpipe/src/sigpipe/algorithms/rock_physics.py` (from `algorithms/inversion/rayleigh/petro/rock_physics.py`, deleted; `petro/forward.py` deleted)
- Modify: sigpipe `algorithms/inversion/rayleigh/petro/silex.py`, `dataio/petro_model/*.py`, `runs/petro.py` and their tests; synthlines `app/shapes.py`, `app/server.py`, `tests/app/test_shapes.py`; silex `src/silex/generation.py`, `experiments/grand_est/invert_qc.py`; PACo and PAC where pyright finds them
- Test: `sigpipe/tests/base/test_petro_model.py` (new), `tests/algorithms/test_rock_physics.py`, `tests/dataio/test_petro_files.py` (new)

**Interfaces:**
- Consumes: Task 2's `VelocityModel`, `from_gpdc`; Task 3's `dispersion`.
- Produces: `Soil(kind="soil", soil: SoilType | SoilProperties, n: int = 9 (≥ 1), frac: float = 0.3 (0 to 1))` with `.properties`; `PetroModel(thickness, soil, n, frac=<0.3 each>, water_table_depth, under: VelocityModel | None = None, position=UNKNOWN_COORDINATE)`, the columns side by side as VelocityModel's, with `.properties -> tuple[SoilProperties, ...]`; in `sigpipe.algorithms.rock_physics`: `RockPhysics` (silex's card's names and today's values: `rho_water=1_000.0, rho_air=1.0, k_water=2.3e9, k_air=1.01e5, gravity=9.82, mu_clay=6.8, mu_silt=45.0, mu_sand=45.0, k_clay=25.0, k_silt=37.0, k_sand=37.0, rho_clay=2_580.0, rho_silt=2_600.0, rho_sand=2_600.0, pressure_model: Literal[1, 2, 3] = 3`), `rock_physics(model, settings=RockPhysics(), *, dz=0.01) -> RockPhysicsResult`, `elastic(model, settings=RockPhysics(), *, dz=0.01) -> VelocityModel`; `RockPhysicsResult` fields `dz, depth, thickness, head, saturation, effective_saturation, grain_shear, grain_bulk, grain_density, grain_poisson, fluid_bulk, fluid_density, density, frame_bulk, frame_shear, vp, vs` (today's `dz, -zs, thks, hs, Sws, Swes, mus, ks, rhos, nus, kfs, rhofs, rhobs, KHMs, muHMs, VPs, VSs`).

- [ ] **Step 1: The failing tests.** `COLUMN = PetroModel(thickness=(2.0, 3.0), soil=(SoilType.CLAY, SoilType.SAND), n=(7, 9), frac=(0.3, 0.4), water_table_depth=1.5)`:

```python
def test_the_profile_is_today_s():
    found = rock_physics(COLUMN)
    assert found.vs.size == 500 and found.thickness.size == 499
    assert [found.vs[i] for i in (0, 99, 150, 499)] == [198.395315021914, 216.85428947064148, 223.4889534196444, 389.3065237581728]
    # vp, density and frame_shear likewise, pins.txt's VPs, rhobs and muHMs

def test_a_saturated_column_and_one_dry_to_its_bottom_are_today_s():
    ...  # water_table_depth 0.0 and 5.0 against pins.txt's (soil_rock_physics, before the change)

def test_elastic_is_the_profile_over_the_under_layers():
    profile = rock_physics(COLUMN)
    column = elastic(COLUMN.replace(under=from_gpdc("5 2000 1000 2000\n0 4000 2000 2500\n")))
    assert column.thickness == (*profile.thickness.tolist(), 5.0, 0.0)
    assert column.vs == (*profile.vs[:-1].tolist(), 1_000.0, 2_000.0)
    assert elastic(COLUMN).vs == tuple(profile.vs[:-1].tolist())  # its deepest sample the half-space

def test_a_soil_column_s_curve_is_today_s():
    under = from_gpdc("5 2000 1000 2000\n0 4000 2000 2500\n")
    curve = dispersion(elastic(COLUMN.replace(frac=(0.3, 0.3), under=under)), np.array([10.0, 20.0, 40.0]))
    np.testing.assert_array_equal(curve.vs, [1757.0849609375, 701.6251220703125, 268.8564147949219])

def test_a_soil_column_holds_its_layers_and_water_table():
    saturated = PetroModel(thickness=(2.0,), soil=(SoilType.SAND,), n=(9,), water_table_depth=0.0)
    assert saturated.frac == (0.3,) and saturated.under is None
    with pytest.raises(ValidationError, match="water table"):
        saturated.replace(water_table_depth=2.5)  # validated, deeper than its soils
    with pytest.raises(ValidationError, match="same length"):
        PetroModel(thickness=(2.0,), soil=(SoilType.SAND,), n=(9, 7), water_table_depth=1.0)

def test_a_soil_material_is_a_type_or_its_own_properties():
    assert Soil(soil="sand").properties == SOILS[SoilType.SAND]
    with pytest.raises(ValidationError):
        Soil(soil="")
```

In `tests/dataio/test_petro_files.py`: a column of types at share 0.3 written and read back equal (no under layers); one with a soil of its own properties, and one at share 0.4, refused (ValueError naming why) and no file written; today's file text (position, water table, `soil,thickness_m,N` rows) read as a column. In `tests/base/test_section_grids.py`: a section holding a soil of its own properties refused by `to_grid` ("soil types").

- [ ] **Step 2:** the new tests. Expected: FAIL (no `soil` field, no module `sigpipe.algorithms.rock_physics`).
- [ ] **Step 3: Implement**: `Soil` and `PetroModel` in `petro_model.py`, the per-value checks the material's (types, n ≥ 1, frac 0 to 1), the water table from 0 to the soils' depth; `rock_physics` (`soil_rock_physics` merged in, each layer's properties, n and frac from the model; `hill_average`, `effective_fluid` and `hertz_mindlin` take `RockPhysics`); `elastic` (the profile's thickness with the first `len(thickness)` samples, then the under layers); the soil forward replaced by `dispersion(elastic(...))`; the file's writer refusing what its form cannot hold; `PetroModels.to_grid` refusing own-property soils.
- [ ] **Step 4: Its users:** the Silex window (`dispersion(elastic(result.replace(under=from_gpdc(card.under_layers))), observed.fs)` until Task 5; its profiles' `frame_shear` and `vs`); `predict` building the side-by-side columns; synthlines' `Soil` from sigpipe, `_profile` through `PetroModel` and `rock_physics`; silex's `forward_model` through `PetroModel`, `RockPhysics(**asdict(config.rock_physics))` and `elastic`; its experiment's names.
- [ ] **Step 5:** `~/tmp/p3/suites.sh`; pyright and ruff. Expected: every line `exit=0`; 0 errors.
- [ ] **Step 6: Commit** in each repo touched: "The soil column: thickness, soil, n and frac side by side, its water table and under layers; RockPhysics; elastic".

Test: `~/tmp/p3/suites.sh`

---

### Task 5: The Silex card

**Files:**
- Modify: `sigpipe/src/sigpipe/algorithms/inversion/rayleigh/petro/{silex_catalog,silex}.py`, `dataio/petro_model/window.py`
- Modify: PACo `qc/petro.py` (the card's fields), PAC `io/quality/petro.py` if pyright finds it
- Test: `sigpipe/tests/algorithms/test_silex_catalog.py`

**Interfaces:**
- Consumes: Task 2's `GPDC`; Task 4's `RockPhysics`, `PetroModel`, `elastic`.
- Produces: `GenerationConfig` (silex's fields and defaults: `n_models`, `soils`, `max_n_layers`, `layer_weights`, `min_thickness`, `d_thickness`, `max_depth`, `min_water_table`, `max_water_table`, `d_water_table`, `n_values`, `frac`, `dz`, `min_dz`, `under_layers: GPDC`, `d_freq`, `min_freq`, `max_freq`, `rock_physics: RockPhysics`; santiludo's `backend`, `wave`, `frequency_domain` and `n_modes` dropped, one naming other than silex's said in the log, as silex does); `SilexCard(name, min_freq, max_freq, d_freq, n_freqs, min_vel, max_vel, output_seq_length, generation_config, generation_config_provenance=None)`, `load_silex_card(model_dir)` its file and its folder's name; `Vocab(word_to_index, index_to_word, forbidden_tokens)`, `load_vocab(model_dir)`; `SilexModel(keras_model, card, vocab)`; `predict` giving a column on the card's under layers.

- [ ] **Step 1: The failing tests:**

```python
def test_the_bundled_card_is_its_whole_file():
    card = load_silex_card(bundled_silex_model_dir("grand_est_15-50hz_193-415mps"))
    assert card.name == "grand_est_15-50hz_193-415mps" and card.n_freqs == 36
    assert card.generation_config.under_layers == from_gpdc("5 2000 1000 2000\n0 4000 2000 2500\n")
    assert card.generation_config.rock_physics == RockPhysics() and card.generation_config.dz == 0.1
    assert SilexCard.model_validate_json(card.model_dump_json()) == card

def test_a_card_naming_another_wave_is_read_and_said(caplog):
    config = GenerationConfig.model_validate({**BUNDLED_CONFIG, "wave": "love"})
    assert "wave" in caplog.text and config == GenerationConfig.model_validate(BUNDLED_CONFIG)

def test_the_vocab_is_read_without_keras():
    vocab = load_vocab(bundled_silex_model_dir("grand_est_15-50hz_193-415mps"))
    assert vocab.index_to_word[vocab.word_to_index["[END]"]] == "[END]"
```

- [ ] **Step 2:** `uv run --no-sync pytest tests/algorithms/test_silex_catalog.py -q -p no:cacheprovider --no-cov`. Expected: FAIL (no `generation_config`).
- [ ] **Step 3: Implement** the three models and their loaders; `SilexModel` on `Vocab`; `predict`'s column with `under=card.generation_config.under_layers` and today's share; the window's curve `dispersion(elastic(result), observed.fs)`, its rock physics sigpipe's defaults at 1 cm, as today.
- [ ] **Step 4: Its users:** PACo's old `qc/petro.py` reads `card.generation_config`'s soils, layers, depth and water tables.
- [ ] **Step 5:** `~/tmp/p3/suites.sh`; pyright and ruff. Expected: every line `exit=0`; 0 errors.
- [ ] **Step 6: Commit** in each repo touched: "The Silex card, its whole file: the generation config and the vocabulary sigpipe's; a prediction on its under layers".

Test: `~/tmp/p3/suites.sh`

---

### Task 6: The same results

- [ ] **Step 1:** `~/tmp/p3/make.sh after`, detached; then `~/tmp/p3/compare.sh before after`. Expected: every part `exit=0` (no difference but times and run IDs); the old runs' loads the same (`{}`); each time within 5 % (the inversions, the sections, synthlines' lines together).
- [ ] **Step 2:** synthlines' app: `npm run build`, `npx vitest run`, `npx playwright test` in `synthlines/web`. Expected: all pass (the drawings' materials are sigpipe's now).
- [ ] **Step 3:** A difference is a bug of Tasks 2 to 5: found (systematic debugging), fixed in the task's spirit, Steps 1 and 2 again.

Test: `~/tmp/p3/compare.sh before after`

---

### Task 7: The inverted models' curves from their own Vp and density

**Files:** sigpipe `algorithms/forward.py` (`float32_vs` gone), `algorithms/inversion/measuring.py` (`mode_checks(model, curves, modes=3)`), `dataio/inversion/{forward,plotting,measuring}.py`; PACo `autonomous/atlas.py` (`from_vs`)

- [ ] **Step 1: The failing test:** `test_an_inverted_model_s_curves_are_its_own`: for a model from `from_vs`, `forward_model_all`'s curve equals `dispersion(model, fs, mode)` exactly. Run. Expected: FAIL (they differ in the last float32 bits, `float32_vs`).
- [ ] **Step 2: Implement:** the callers pass the models themselves; `float32_vs` deleted.
- [ ] **Step 3:** `~/tmp/p3/suites.sh`; pyright and ruff. Expected: every line `exit=0`; 0 errors.
- [ ] **Step 4:** `~/tmp/p3/make.sh after7`, detached; `compare.sh after after7`. Expected: differences only in the inverted models' curves, their measures (misfits, mode checks), the figures drawn from them and the API's answers holding them; every number within 1e-6 of Task 6's (`same_api.py ... --close 1e-6`; the CSVs and JSONs likewise).
- [ ] **Step 5: Commit** in sigpipe and PACo: "The inverted models' curves from their own Vp and density, not their Vs in float32".

Test: `~/tmp/p3/suites.sh`

---

### Task 8: The record

- [ ] **Step 1:** `PAC/REPOS.md` (sigpipe's two kinds of ground, the conversion, one forward, the card) and `PAC/TASKS.md` (plan 3 done, plan 4 next) current; every mention of the old names in the repos' docs and docstrings follows (`git grep` of the gone names: none).
- [ ] **Step 2:** The final review of the five repos' ranges (`review-package` and code-reviewer.md, a self-review: no subagents); its fixes, each RED then GREEN, the suites again.
- [ ] **Step 3:** `~/tmp/p3`'s phases kept for plan 4's check (its API answers compared by value); the suites' temp gone; `df`.

Test: `~/tmp/p3/suites.sh && ! git -C /home/josty/Documents/Work/code/sigpipe grep -q -E "fwd_seismic_phase|fwd_petro_phase|UnderLayer|vs_s_std|parse_under_layers" -- src`
