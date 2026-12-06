# Plan 1b: dispersion, its objects and its files

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans (the user's standing choice: inline, no subagents). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The dispersion objects become sigpipe's objects in `sigpipe.objects`, each with one way to save and load it, and every repo uses them. The line's products are saved as HDF5. The old files are converted by the script for people.
- The dispersion objects: `DispersionImage`, `GroupDispersionImage`, `Mode`, `DispersionCurve`, `DispersionCurves`, `DispersionSection`, `PseudoSection`, each field named in full (Decision 1).
- The acquisitions they hold move with them: `Acquisition`, `PlanarAcquisition`, `LinearAcquisition`.
- The old files are converted in P2's baseline and in the user's runs, in place after a copy.

**Architecture:**
- `Model`'s HDF5 learns to hold objects within objects, which is what the products need: their arrays become datasets at any depth.
- `objects/acquisition.py` and `objects/dispersion.py` replace their `base` modules.
- The image holds no curves. The pickers give the curves they pick, and a window's picks are their own file.
- File forms: a curve file is its JSON, an image its HDF5, and no CSV is left.
- The functions that take the dispersion objects move onto them; the inversions' and the picking's own objects wait for their plans.
- synthlines, PACo and PAC move in the same plan. PAC's API answers with the objects' field names.
- `code/upgrade-runs/upgrade_runs.py` converts the old files.

**Tech Stack:** Python 3.14, pydantic 2, numpy, h5py, pytest; PAC's frontend in React and TypeScript.

**Spec:** `sigpipe/docs/superpowers/specs/2026-12-05-sigpipe-sdk-design.md`. This plan covers its Order item 1, second domain ("Objects and files, by domain: grounds; dispersion; …"), and the products' files ("Objects of large arrays … are written as HDF5").

## Global Constraints

- From the spec:
  - "Each object is clear: plainly named fields in SI units (s, Hz, m, m/s, kg/m³, Pa), numbers in read-only numpy arrays, and one way to save and load it."
  - "Objects of large arrays (`Stream`, `DispersionImage`, grids, `InversionResult`) are written as HDF5: the arrays as datasets, the rest as the object's JSON." "No CSV, GPDC or other text form of an object."
  - The objects table (its two dispersion rows updated with the user's names, 2026-12-06): `DispersionImage`, `GroupDispersionImage` "energies by frequency and phase velocity (FTAN's: by group velocity), acquisition", replacing "`fv_map`, `fs`, `vs`, its velocity type; its curves field". `DispersionCurve` "frequencies, phase velocities and their spread, mode, acquisition", replacing "`fs`, `vs`, `vs_err`, its velocity type". `DispersionCurves` "a window's modes", replacing `DispersionCurvesImage`. `DispersionSection`, `PseudoSection` "a mode's curves along a line; on grids by frequency and by wavelength", replacing `DispersionCurvesSection`.
  - The user's names (2026-12-06, added to the spec): "frequencies", "wavelengths", "phase_velocities for phase velocity in dispersion curves and dispersion images", "shear_velocities for shear velocity", "group_velocities", "Etc for everything, So things become clear and explicit"; the image's values `energies`; a spread `<quantity>_stds`.
  - Anti-goals: "Any copy of a sigpipe object in a repo, any conversion between a repo's object and sigpipe's, any second form of an object"; "An adapter that keeps an old file form loading."
  - "Every result stays the same number." Checks: the P2 baseline made again, "curves, images, models, sections and soil models equal by value"; "PAC's old P2 runs converted once and loading"; every repo's suite green, pyright 0 and ruff clean; "Inversions, sections and lines within 5 % of their time today."
- Code conventions:
  - sigpipe imports no other repo and names no workflow.
  - Model is the one kind of data class; nothing invented on top of pydantic.
  - Digits are grouped by thousands (1_000).
  - `# pyright: ignore[rule]` where pyright misreads, never worse code.
- Commands:
  - `UV_NO_SYNC=1 uv run --no-sync`.
  - pytest's `--basetemp` under `~/tmp`; temp files cleaned afterwards.
  - Commits are local, without a Co-Authored-By line.
- The user's runs:
  - `PAC/data/output` is written by Task 7's conversion alone, after its copy (`PAC/data/output-before-plan1b`).
  - No `measure_run` on them: Measure is the user's decision.

## Decisions (mine, within the spec; each a ruling in the ledger when taken)

1. **Names: in full, an array plural with its quantity (the user's).**
   - `DispersionImage(energies, frequencies, phase_velocities, acquisition)`; FTAN's image of group velocities is its own object, `GroupDispersionImage(energies, frequencies, group_velocities, acquisition)`. The class says the velocity: `VelocityType` goes.
   - `DispersionCurve(frequencies, phase_velocities, phase_velocity_stds, mode, acquisition)`, a curve of phase velocities (every picker picks a `DispersionImage`; none picks a group image).
   - `DispersionCurves(curves)` and `DispersionSection(curves)`, the section's `positions` in place of `xs`.
   - `PseudoSection(positions, frequencies, phase_velocities_by_frequency, wavelengths, phase_velocities_by_wavelength)`.
   - The products' `ComparisonGrids(positions, frequencies, wavelengths, observed_phase_velocities_by_frequency, predicted_phase_velocities_by_frequency, phase_velocity_residuals_by_frequency, observed_phase_velocities_by_wavelength, predicted_phase_velocities_by_wavelength, phase_velocity_residuals_by_wavelength)`.
   - The grounds plan 1a moved (`VelocityModel.vs`, `thickness`, `rho`, `PetroModel.n`, `frac`, …) are named in full in their own plan, right after this one; 1c–1e name their objects as they move them.
2. **Acquisitions.**
   - `objects/acquisition.py` holds the three classes, each with a `kind`: "any", "planar" or "linear", as Elastic's "elastic". `AnyAcquisition` is their union by kind, the type of the dispersion objects' `acquisition`. A curve or an image read back is of its acquisition's class.
   - `Stream`, `Beam` and `MASWWindow` keep their acquisitions' types until plan 1c.
   - The streams' and beams' files keep naming an acquisition by its class (`acquisition_kind`, `acquisition_from_kind`, moved to `dataio/_h5.py`, used by those files alone) until 1c converts them.
3. **Objects within an HDF5 object.**
   - A field that is an array is a dataset of its name, as in plan 1a's files, which read as they are.
   - Every other field is its JSON in an attribute of its name. A field holding arrays deeper (a model, a dict or a sequence of models) has `null` in its JSON where each array is. The arrays are datasets at their path under a group of the field's name: `plain/grid/vs`, `windows/3/spread/low`, a dict's key or a sequence's index a step each.
   - `load` reads the attributes, then puts each dataset back at its path.
   - Text arrays are UTF-8, and dtypes and NaN are kept.
   - A dict key that holds arrays and contains "/" is refused (ValueError naming it): it would split the path.
4. **The image holds no curves** (the spec: "its curves field").
   - The pickers give what they pick:
     - `pick_curves` gives `DispersionCurves | None`;
     - `pick_lasso` gives a `DispersionCurve`;
     - `pick_tracking` gives `DispersionCurves | None`.
   - A window's picks are their file, read with `load_curves` and replaced mode by mode with `save_pick`, which replaces the mode's curve and keeps the others.
   - `Pick` on images gives each image's picked curves (an image where none is picked gives none, as `GetDispersionCurves` did; "none" gives none; a lasso's one curve as a `DispersionCurves` of it). `GetDispersionCurves` goes.
5. **The line's products are HDF5.**
   - `LineProduct.HDF5 = True`, so `save_product` is the product's `save` and `saved_product` its `load`.
   - A file that does not read is logged and read as not saved, as now.
   - Their names: `DispersionPicking_PseudoSections_0000.hdf5`, `SeismicInversion_Section_0000.hdf5`, `SeismicInversion_Comparisons_0000.hdf5`, `PetroInversion_Sections_0000.hdf5`, `PetroInversion_Comparison_0000.hdf5`.
6. **The files.**
   - A window's image: `DispersionImage_0000.hdf5`, the same name in the new form.
   - Its picks: `DispersionCurves_0000.json`.
   - Its modelled curves: `SeismicInversion_DispersionCurves_0000_<model>.json` and `PetroInversion_DispersionCurves_0000.json`.
   - The registry's Save writes an image and curves with `save_object`, and Load reads them with `Kind.load`.
   - `dataio/dispersion/saving.py` and `loading.py` go: the CSV writers, the CSV and `.txt` readers, and `save_dispersion_image` with its extra datasets, which nothing passes.
7. **synthlines' truth curves.** `truth/curves_<label>.json` holds one `DispersionSection` per mode (M0, M1, M2 where they are). That is what `LineTruth.curves(mode)` gives, in place of one CSV of every mode's curves.
8. **What waits for its plan.**
   - The inversion's `Curve` and the inversion's spreads' CSVs (`SeismicInversion_DispersionSpread_0000.csv`, `SeismicInversion_VsSpread_0000.csv`) wait for 1d.
   - `PickingParameters`, `PickedMode` and `LineRules` wait for plan 3.
   - Typed steps (one Pick per kind) wait for plan 4.
   - The moved objects drop their custom `__repr__`, as 1a's objects hold none (numpy summarizes long arrays). `base/_repr.py` stays for `Stream`, `Beam` and `InversionResult`.
9. **PAC's answers name a dispersion object's arrays as the object does:**
   - the image (energies, frequencies, phase_velocities);
   - a curve (frequencies, phase_velocities, phase_velocity_stds);
   - a pseudo-section (its fields);
   - a comparison (its fields);
   - a window's fit card's two curves (`observed_frequencies`, `observed_phase_velocities`, `predicted_frequencies`, `predicted_phase_velocities`).

   As in 1a (PetroSectionOut), PAC's other answers stay its own.
10. **A conversion keeps what was measured as it was.**
    - A unit converted (an image, a window's picks) whose report was current gets that report saved again as it was, after the unit: the values are the same, so its measures still hold, and nothing is measured.
    - Where a product of the line was saved, the line is saved again (`save_line`, with its figures), as in 1a.

## Review Focus

1. **A run from before opened by PAC.** It holds old images, CSV picks and JSON products.
   - Expected: its windows read as not picked and its products as not saved.
   - An old image's route answers an error naming its file, not a server error.
   - Tested in Tasks 3, 4 and 6.
2. **An HDF5 object of objects saved and loaded.** It keeps NaN, None, text arrays, dtypes, empty arrays, enum keys and sequences of models holding arrays. A key with "/" is refused, and 1a's flat files read as they are. Tested in Task 1.
3. **An acquisition's class across files.** It is kept through a curves file, an image file and a window's file from before (no kind). Tested in Tasks 2 to 4.
4. **A mode picked again replaces its curve and keeps the window's other modes.** This holds by hand (PAC's box and lasso) and with the automatic picker, which never replaces a person's (`save_modes`). Tested in Tasks 3 and 6.
5. **A converted run.**
   - Every report current before is current after, with the same content.
   - Its set-aside picks load.
   - A run being written is left as it was.
   - Upgrading again writes nothing.
   - Tested in Task 7.

---

### Task 1: objects within an HDF5 object; the line's products in HDF5

**Files:**
- Modify:
  - `sigpipe/src/sigpipe/objects/model.py`: `Model.save` and `load` (Decision 3).
  - `dataio/run/products.py`: `LineProduct.HDF5 = True`; `save_product` is `product.save(path)`; `saved_product` is `kind.load(path)`, and a file that does not read (ValidationError, OSError, KeyError, TypeError, ValueError) is logged and returns None.
  - The five products' `FILE` (Decision 5), in `dataio/dispersion/picks.py`, `dataio/inversion/line.py` and `dataio/petro_model/line.py`.
  - Any name of their old files in PAC, PACo and the check tools (grep `_0000.json`).
- Test: `tests/objects/test_files.py`, `tests/dataio/test_products.py`.

**Interfaces:**
- Produces: `Model.save` and `Model.load` for every class with `HDF5 = True`, objects within objects included. The products' file names (Decision 5).

- [ ] **Step 1: Write the failing tests.** In `tests/objects/test_files.py`:

```python
class Inner(Model):
    values: Float32Array
    names: Array | None = None
    label: str = ""

class Outer(Model):
    HDF5: ClassVar[bool] = True
    top: Float64Array
    one: Inner | None = None
    by_kind: dict[Quantity, Inner] = Field(default_factory=dict)  # a StrEnum key
    many: tuple[Inner, ...] = ()

def test_an_hdf5_object_keeps_the_arrays_of_the_objects_it_holds(tmp_path):
    outer = Outer(top=[1.0, np.nan], one=Inner(values=[1, 2], names=np.array(["a", "b"])),
                  by_kind={Quantity.VS: Inner(values=[3])},
                  many=(Inner(values=[np.nan, 5], label="x"), Inner(values=[])))
    outer.save(tmp_path / "outer.hdf5")
    assert Outer.load(tmp_path / "outer.hdf5").model_dump_json() == outer.model_dump_json()
    with h5py.File(tmp_path / "outer.hdf5") as file:
        assert file["one/values"].dtype == np.float32 and file["many/1/values"].shape == (0,)
        assert h5py.check_string_dtype(file["one/names"].dtype) is not None
        assert json.loads(file.attrs["many"])[0] == {"values": None, "names": None, "label": "x"}

def test_a_key_holding_arrays_may_not_split_a_path(tmp_path):
    # a dict[str, Inner] field keyed "a/b"
    with pytest.raises(ValueError, match="a/b"):
        ...save(tmp_path / "keyed.hdf5")

def test_an_hdf5_file_of_plan_1a_reads_as_it_was(tmp_path):
    # a RockPhysicsProfile file written with h5py as 1a's save wrote it: a dataset per array,
    # an attribute of JSON per other field; RockPhysicsProfile.load gives it back
```

  In `tests/dataio/test_products.py`:
  - `test_a_product_is_saved_as_its_hdf5`: a `PseudoSections` with one section; `save_product` returns a `.hdf5` path, and `saved_product` gives it back equal, by JSON.
  - `test_a_product_file_that_does_not_read_is_not_saved`: bytes that are not HDF5 at the product's path; `saved_product` returns None.
- [ ] **Step 2: Run them to see them fail.** Expected: FAIL. The nested arrays land in JSON attributes, and the product's file is `.json`.
- [ ] **Step 3: Write `save` and `load`.** Take the field's Python dump, and split out its arrays by path (dict keys and sequence indices; a key with "/" raises). Write the rest with `json.dumps(…, default=pydantic_core.to_jsonable_python)`. Load the attributes, then put each dataset back at its path (`visititems`, an index where the node is a list). Then rename the products' files.
- [ ] **Step 4: Run sigpipe's suite, ruff and pyright.** Expected: all pass, clean, 0.
- [ ] **Step 5: Commit (sigpipe):** "An HDF5 object holds objects: their arrays datasets at their path, the rest JSON; the line's products saved as HDF5".

### Task 2: the acquisitions in `sigpipe.objects`

**Files:**
- Create: `objects/acquisition.py` (from `base/acquisition.py`), `tests/objects/test_acquisition.py` (the acquisition tests from `tests/base/`).
- Delete: `base/acquisition.py`.
- Modify:
  - `dataio/_h5.py`: `acquisition_kind`, `acquisition_from_kind` (Decision 2), imported by `dataio/stream/*` and `dataio/beam/*` alone.
  - Every import of the acquisitions in sigpipe, PAC, PACo and synthlines (`grep -rn "base.acquisition"`).

**Interfaces:**
- Produces: `sigpipe.objects.acquisition`, holding:
  - `Acquisition` (`kind: Literal["any"]`), `PlanarAcquisition` (`"planar"`), `LinearAcquisition` (`"linear"`);
  - `UNKNOWN_ACQUISITION`;
  - `AnyAcquisition = Annotated[Acquisition | PlanarAcquisition | LinearAcquisition, Field(discriminator="kind")]`.

- [ ] **Step 1: Write the failing tests.**

```python
class Holding(Model):
    acquisition: AnyAcquisition

def test_an_acquisition_is_read_back_of_its_class():
    for acquisition in (line_acquisition(), plane_acquisition(), UNKNOWN_ACQUISITION):
        read = Holding.model_validate_json(Holding(acquisition=acquisition).model_dump_json())
        assert type(read.acquisition) is type(acquisition) and read.acquisition == acquisition

def test_a_window_from_before_reads_its_acquisitions_as_linear():
    # a window.json written before 1b (no kind) loads into MASWWindow, its acquisitions
    # LinearAcquisition
```
- [ ] **Step 2: Run them to see them fail.** Expected: ImportError (no `sigpipe.objects.acquisition`).
- [ ] **Step 3: Move the module and every import.** The subclasses' `kind` overrides take `# pyright: ignore[reportIncompatibleVariableOverride]`.
- [ ] **Step 4: Run the suites of sigpipe, synthlines, PACo and PAC, ruff and pyright.** Expected: all pass, clean, 0.
- [ ] **Step 5: Commit in each repo:** "The acquisitions in sigpipe.objects, each of its kind (AnyAcquisition)".

### Task 3: the curves in `sigpipe.objects`, their files JSON

**Files:**
- Create: `objects/dispersion.py` (from `base/dispersion_curve.py`), `tests/objects/test_dispersion.py` (with the dispersion test of `tests/base/test_section_grids.py` and the curve tests of `tests/base/test_base_models.py`).
- Delete: `base/dispersion_curve.py`; `GetDispersionCurves` (`transformers/getting.py`, the registry, `__init__`).
- Modify:
  - `base/dispersion_image.py`: no `dispersion_curves`, no `has_curves`. Its saver writes the image alone and its loader reads it alone, for Task 4 to replace.
  - `dataio/dispersion/saving.py`, `loading.py`: the curves' writers and readers go.
  - `dataio/dispersion/picks.py`:
    - `CURVES_FILE = "DispersionCurves_0000.json"`;
    - `load_curves` reads `DispersionCurves.load`, None when the file is missing;
    - `save_curves` writes `curves.save`;
    - `save_pick` keeps its signature.
  - The pickers, their registry and `Pick` (Decision 4): `algorithms/picking/dispersion/{curve,lasso,lines}.py`, `tracking/*`, `algorithms/picking/registry.py`, `transformers/picking.py`.
  - `dataio/dispersion/{modes,section,plotting}.py`, `dataio/run/origin.py`.
  - `dataio/inversion/{files,window,line,forward,measuring,plotting}.py`: the modelled curves `.json`; `ComparisonGrids` (Decision 1); the line's observed and predicted `DispersionSection`s.
  - `dataio/petro_model/{files,window,line,window_plotting}.py`: `MODELED_CURVE_FILE = "PetroInversion_DispersionCurves_0000.json"`.
  - `dataio/registry.py`: `DispersionCurves` saved with `save_object` and loaded with `DispersionCurves.load`; `SECTION_HANDLERS` keyed by `DispersionSection`.
  - The measures (`algorithms/quality/{curve,pick}.py`), the inversions (`algorithms/inversion/**`), the transformers (`forward`, `invert`, `loading`) and `runs/line.py`.
  - Every curve's fields: `fs` → `frequencies`, `vs` → `phase_velocities`, `vs_err` → `phase_velocity_stds`; its `type` goes (a curve holds phase velocities). `DispersionCurvesImage(dispersion_curves=…)` becomes `DispersionCurves(curves=…)`, no longer iterable: a caller reads `.curves`.
  - The tests reading them.

**Interfaces:**
- Consumes Task 1's `save`/`load` and Task 2's `AnyAcquisition`.
- Produces, in `sigpipe.objects.dispersion`:
  - `Mode` (as before); `VelocityType`, for the image alone until Task 4 removes it.
  - `DispersionCurve(frequencies: Float32Array, phase_velocities: Float32Array, phase_velocity_stds: Float32Array | None = None, mode: Mode, acquisition: AnyAcquisition)`. `phase_velocities` and `phase_velocity_stds` are as long as `frequencies`.
  - `DispersionCurves(curves: tuple[DispersionCurve, ...])`: one or more, a mode each, sorted by mode.
  - `DispersionSection(curves: tuple[DispersionCurve, ...])`: one mode, a position each, sorted by position; `.positions`; `.to_grid(points=PSEUDO_SECTION_POINTS) -> PseudoSection`.
  - `PseudoSection(positions, frequencies, phase_velocities_by_frequency, wavelengths, phase_velocities_by_wavelength)`.
  - `pseudo_section(positions, curves, points=PSEUDO_SECTION_POINTS) -> PseudoSection`.
- The pickers give `DispersionCurves | None` (`pick_curves`, `pick_tracking`) and `DispersionCurve` (`pick_lasso`).

- [ ] **Step 1: Write the failing tests.**
  - `test_a_windows_curves_file_is_their_json`:
    - Setup: M1 then M0, on a `LinearAcquisition`, M0 with its `phase_velocity_stds`.
    - Expected after `save` and `load`: M0 is first; the JSON is equal; the acquisition's class and float32 are kept.
  - `test_a_window_holds_one_curve_a_mode`: duplicate modes raise ValidationError.
  - `test_a_curves_spread_is_as_long_as_its_frequencies`: `phase_velocity_stds` of another length raises ValidationError.
  - `test_a_section_holds_one_mode_along_the_line` (moved): `to_grid`'s fields are `positions`, `frequencies`, `phase_velocities_by_frequency`, `wavelengths`, `phase_velocities_by_wavelength`.
  - In `tests/dataio/test_picks.py`:
    - `test_a_window_of_a_run_from_before_has_no_picks`: a `DispersionCurves_0000.csv` alone gives `load_curves(folder) is None`.
    - `test_a_pick_replaces_its_modes_curve_and_keeps_the_others`: a window holds M0 and M1. `save_pick` of a new M1 keeps M0 as it was, and its M1 is the new one.
  - In `tests/algorithms/test_picking.py`: `test_the_pickers_give_the_curves_they_pick`. `pick_lasso` gives a `DispersionCurve` of its mode. `pick_curves` gives a `DispersionCurves` of the labels' modes.
- [ ] **Step 2: Run them to see them fail.** Expected: ImportError (no `sigpipe.objects.dispersion`).
- [ ] **Step 3: Write the module and move every sigpipe user**, with sigpipe's suite failing until done. PAC, PACo and synthlines move in Tasks 5 and 6.
- [ ] **Step 4: Run sigpipe's suite.** Expected: all pass.
- [ ] **Step 5: Run ruff and pyright.** Expected: clean, 0.
- [ ] **Step 6: Commit (sigpipe):** "The curves in sigpipe.objects: DispersionCurve (frequencies, phase_velocities, phase_velocity_stds), DispersionCurves, DispersionSection, PseudoSection; a window's picks and modelled curves their JSON; the pickers give the curves they pick, the image holds none".

### Task 4: the image in `sigpipe.objects`, its file HDF5

**Files:**
- Modify: `objects/dispersion.py` (`DispersionImage`, `GroupDispersionImage`; `VelocityType` gone, and `plot_config`'s labels by it).
- Delete: `base/dispersion_image.py`, `dataio/dispersion/saving.py`, `dataio/dispersion/loading.py`.
- Move onto it:
  - the imaging (`algorithms/dispersion/*`, FTAN giving a `GroupDispersionImage`; `algorithms/stacking/**`, `algorithms/beamforming/cross.py`);
  - the pickers' readers of the image;
  - the image's measures (`algorithms/quality/image.py`);
  - the figures (`dataio/dispersion/plotting.py`);
  - `dataio/run/finding.py` (`load_image` is `DispersionImage.load(folder / IMAGE_FILE)`) and `runs/measuring.py`;
  - the transformers (`dispersion`, `stacking`, `loading`, `composites/imaging.py`);
  - `dataio/registry.py` (Save is `save_object`; the Load of "dispersion_image" is `DispersionImage.load` each, of "group_dispersion_image" `GroupDispersionImage.load`; Plot draws either, its axis named by its class);
  - the tests.

**Interfaces:**
- Produces:
  - `DispersionImage(energies: Float32Array, frequencies: Float32Array, phase_velocities: Float32Array, acquisition: AnyAcquisition)`, `HDF5 = True`, `energies` of shape `(len(frequencies), len(phase_velocities))`.
  - `GroupDispersionImage(energies, frequencies, group_velocities, acquisition)`, alike, what FTAN gives.

- [ ] **Step 1: Write the failing tests.**
  - `test_an_image_file_is_its_hdf5`: `save` then `load` gives back an equal image. Its datasets are `energies`, `frequencies` and `phase_velocities`, in float32, and the acquisition keeps its class.
  - `test_an_images_energies_are_by_frequency_and_velocity`: transposed energies raise ValidationError.
  - `test_ftan_gives_an_image_of_group_velocities`: the "group" method of the imaging registry gives a `GroupDispersionImage`, saved and loaded as one, its `group_velocities` its axis.
  - `test_an_image_file_from_before_does_not_read`: a file of `fv_map`, `fs`, `vs`, `type`, `source`, `receivers` and `acquisition_kind` datasets makes `DispersionImage.load` raise ValidationError.
- [ ] **Step 2: Run them to see them fail.** Expected: ImportError (no `DispersionImage` in `sigpipe.objects.dispersion`).
- [ ] **Step 3: Write it and move every sigpipe user.**
- [ ] **Step 4: Run sigpipe's suite, ruff and pyright.** Expected: all pass, clean, 0.
- [ ] **Step 5: Commit (sigpipe):** "The dispersion image in sigpipe.objects: energies by frequency and phase velocity (FTAN's by group velocity, GroupDispersionImage), its file sigpipe's HDF5; the old savers and loaders gone".

### Task 5: synthlines and PACo on the dispersion objects

**Files:**
- Modify:
  - synthlines:
    - `dataio/run.py`: `curves_<label>.json` (Decision 7) and the module's doc;
    - `lines.py`: `LineTruth.curves` gives a `DispersionSection`;
    - the generators that build curves;
    - `README.md` and `docs/` where they name the truth's files;
    - `tests/test_run.py`, `tests/test_lines.py`, `tests/algorithms/test_fullwave_physics.py`.
  - PACo: `src/paco/workflow/{images,picking,reading}.py`, `src/paco/synthetic/{scoring,workflow_scores,yardstick}.py`, `scripts/library_change.py` (a window's `DispersionCurves_0000.json`), and their tests.

**Interfaces:** consumes Tasks 2–4. A line's truth holds `curves_<label>.json`, one `DispersionSection` per mode.

- [ ] **Step 1: Write the failing test.** `synthlines/tests/test_run.py::test_a_lines_truth_holds_each_modes_curves_as_a_section`: `DispersionSection.load(truth / "curves_M0.json").positions` is the receivers' x where M0 exists, and `truth / "curves.csv"` does not exist.
- [ ] **Step 2: Run it to see it fail.** Expected: FAIL (ImportError, or `curves.csv` written).
- [ ] **Step 3: Move synthlines, then PACo.**
- [ ] **Step 4: Run synthlines' suite and PACo's, ruff and pyright.** Expected: all pass, clean, 0.
- [ ] **Step 5: Commit in each repo.**

### Task 6: PAC on the dispersion objects

**Files:**
- Modify:
  - `PAC/src/masw/io/dispersion_images.py`:
    - `load_dispersion_image` gives the image alone, and the picks are `load_curves`;
    - the box and the lasso save the curve picked with `save_pick`;
    - `delete_curve` returns the window's curves left.
  - `api/routers/dispersion_images.py`: the image, its curves and the pseudo-sections answer with their objects' field names (Decision 9). An image that does not read answers 409, naming its file.
  - `api/routers/{inversion,petro_inversion}.py` (comparisons), `io/history.py` (an archived pick is `DispersionCurves.load`), `io/changes.py`, `io/quality/{dispersion,files,inversion,petro,runs}.py` (`observed_frequency`, … for the fit card).
  - `frontend/src`:
    - `components/DispersionImageCanvas.tsx` and `DispersionPickingPage.tsx`;
    - `components/PseudoSectionCanvas.tsx` and `PseudoSectionComparisonCanvas.tsx`;
    - `components/viz/types.ts` and `plots.tsx`.
  - The tests reading these answers.

**Interfaces:** consumes Tasks 2–4. The API's keys:
- the image: `energies`, `frequencies`, `phase_velocities`;
- a curve: `label`, `frequencies`, `phase_velocities`, `phase_velocity_stds`;
- a pseudo-section: `positions`, `frequencies`, `phase_velocities_by_frequency`, `wavelengths`, `phase_velocities_by_wavelength`;
- a comparison: `ComparisonGrids`' fields (Decision 1).

- [ ] **Step 1: Write the failing tests** in `tests/test_api.py`, or the dispersion routes' test module:
  - `test_a_windows_image_answers_with_the_images_fields`: the keys above.
  - `test_a_box_pick_keeps_the_windows_other_modes`: a window with M0 and M1 picked; a box pick of M1 leaves M0's curve as it was.
  - `test_an_image_from_an_earlier_sigpipe_is_named_not_a_server_error`: a window's image in the old layout answers 409, and its message names `DispersionImage_0000.hdf5`.
- [ ] **Step 2: Run them to see them fail.** Expected: FAIL on the old keys and the 500.
- [ ] **Step 3: Move PAC and its frontend.**
- [ ] **Step 4: Run PAC's suite, ruff, pyright, `npm run lint` and `npm run build`.** Expected: all pass, clean, 0.
- [ ] **Step 5: Commit (PAC).**

### Task 7: the old files converted, the same numbers

**Files:**
- Modify (outside the repos): `code/upgrade-runs/upgrade_runs.py`, its `README.md` and `test_upgrade_runs.py`.
- Check tools: `~/tmp/p3` (`source` converted, `pac.py --answer`).

**Interfaces:** `upgrade_runs.py`, besides plan 1a's conversions, converts the following in every folder of a run, set-aside ones too:
1. An image in the form before (a dataset `fv_map`) becomes `DispersionImage`'s file, under the same name, with its values as they were. Its report, if it was current, is saved again as it was (Decision 10).
2. A window's `DispersionCurves_0000.csv` becomes `DispersionCurves_0000.json`, and its report is kept likewise.
3. The modelled curves' `.csv` (seismic and petrophysical) become `.json`.
4. The line's products from before (their `.json` at the run's root) are removed. The line is saved again, with its figures, where one was saved.
5. A truth folder's `curves.csv` becomes `curves_<label>.json`, one per mode.

Each run converts all or nothing, read and checked first. A file in the new form found beside its old one is kept.

- [ ] **Step 1: Write the failing tests.** They run on each folder of runs `UPGRADE_RUNS_OLD` names (`os.pathsep`-separated; by default `~/tmp/p3/pre-1a/output` and `~/tmp/p3/pre-1b/output`, the second with its line saved). After the upgrade:
  - every window's image loads;
  - its picks hold the CSV's values (frequencies, phase_velocities, phase_velocity_stds);
  - no curve CSV is left;
  - every report current before is current after, with the same bytes;
  - `unsaved(run) == ()` where the line was saved;
  - the copy is as the run was;
  - again: nothing is written.

  Also: a set-aside pick from before loads after.
- [ ] **Step 2: Run them to see them fail.** Expected: FAIL (images and picks unconverted).
- [ ] **Step 3: Write the conversion and pass the tests.** Then update the README: what each plan's files become.
- [ ] **Step 4: Check the P2 baseline.** `pre-1b` was made before Task 1, at sigpipe 7596b91, PAC 2391928, PACo 0214816 and synthlines bfccd3f (`~/tmp/p3/code-pre-1b`). Long runs go detached.
  - Commands:
    1. `cp -a --reflink=always ~/tmp/p3/source ~/tmp/p3/source-pre-1b`, then convert `~/tmp/p3/source`.
    2. Convert `pre-1b/output`, `pre-1b/sl` and `~/tmp/p2check/output` with `--no-measure --no-backup`.
    3. `pac.py pre-1b --answer`.
    4. Step 5's conversion of the user's runs (make.sh's loads step reads `data/output`).
    5. `make.sh after-1b`.
    6. `compare.sh pre-1b after-1b`.
  - Expected:
    - each part's "exit=0", or each difference named: a modelled curve moves by its CSV's rounding (5e-7), within `--atol 1e-6`;
    - the times within 5 % of `pre-1b`'s.
- [ ] **Step 5: Convert the user's runs.**
  - Commands:
    1. `upgrade_runs.py --no-measure --backup PAC/data/output-before-plan1b PAC/data/output`.
    2. `load_runs.py data/output`. Expected: every run loads.
  - Then PAC's dispersion page and Visualization on a converted run (the job-tmp Playwright check). Expected:
    - the image, its picks and the pseudo-sections draw;
    - no "not saved" and no "not measured" appear that were not there before.
- [ ] **Step 6: Update the records.**
  - `PAC/TASKS.md`: plan 1b done, its rulings.
  - `PAC/REPOS.md`: `objects` holds the acquisitions and the dispersion objects.
  - `PAC/GATES.md`: the products' file names.
- [ ] **Step 7: Commit** whatever the check tools changed in a repo. The script lives outside the repos and has no commit.
