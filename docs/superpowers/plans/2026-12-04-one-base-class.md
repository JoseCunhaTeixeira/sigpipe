# One Base Class Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every sigpipe data class (70 dataclasses, 37 pydantic models with `StrictModel`, the NamedTuple `Mode`) derives from one pydantic base, `sigpipe.base.Model`. PAC and PACo are adapted, and every result and file stays the same.

**Architecture:** First, numbers are grouped by thousands (`1_000`) in the three repos, the user's rule. Then `sigpipe/base/model.py` holds `Model` (frozen, unknown fields refused, numpy arrays allowed), the `Array` field type and `replace`. Classes move onto it in place, layer by layer: base, then algorithms and dataio, then masw. Each task also adapts that layer's uses in the three repos. A baseline recorded before any change is the yardstick of the last task: the suites, the files the slow suites and two real profiles write, old runs loading, the presets' schemas, and timings.

**Tech Stack:** Python 3.14, pydantic 2.13, numpy 2.4, pytest, pyright (strict), ruff, uv.

**Spec:** `sigpipe/docs/superpowers/specs/2026-12-04-homogeneous-sigpipe-design.md`, plan 1 of 2 ("The one base class").

## Global Constraints

- **When:** it starts once the SPECFEM2D agent is done, since its runs use sigpipe's working tree. Don't touch `PACo/.worktrees/fullwave` or the branch `agent/fullwave-synthetics`.
- **`forward.py`:** sigpipe's unstaged change in `algorithms/inversion/rayleigh/seismic/forward.py` is the user's. Task 2 commits it with its own (the user, 2026-12-04).
- **Numbers:** in Python code, a decimal number's integer part is grouped by thousands with `_` (`1_000`, `12_345.5`), in sigpipe, PAC and PACo (the user, 2026-12-04). Years given to dates, fractional parts and exponents stay as written.
- **Git:** all three repos on `agent/workflow`, no worktree (the user's standing choice). Commits are local, never pushed, and carry no Co-Authored-By line.
- **uv:** `uv run --no-sync` in sigpipe, `UV_NO_SYNC=1 uv run` in PAC and PACo. PAC and PACo commit with `UV_NO_SYNC=1 SKIP=fast-tests git commit`, after their fast suite has run by hand.
- **Temporary files:** tests' `--basetemp` goes under `~/tmp`, never `/tmp`. Run `df -h ~` before each slow run, and remove `~/tmp/one-base` once Task 7's checks pass.
- **pyright, strict, clean in the three repos:** `uv run --no-sync --with pyright pyright src` in sigpipe, `UV_NO_SYNC=1 uv run pyright` in PAC and PACo.
- **The base config, from the spec:** `frozen=True`, `extra="forbid"`, `arbitrary_types_allowed=True`. `extra="ignore"` only on the models that read files older runs wrote (Task 6's list, plus `SelectionScores` in Task 5). A model that refuses unknown keys today keeps refusing them.
- **Construction and copies:** construction is by keyword. `replace(**changes)` returns a validated copy, and it replaces `dataclasses.replace`.
- **Unchanged:** every number and file a run writes. Old runs still load (PAC's `data/output`, `~/tmp/p2check`). PAC's UI and PACo's agent see no change, error messages included.
- **No shims:** `StrictModel` goes, with no alias left.
- **No workflow words:** sigpipe gains no mention of assistant, agent, QC, gate, workflow, PAC or PACo. Plan 2 removes the existing ones.
- **Out of scope:**
  - PAC's and PACo's own classes, including their dataclasses and their `model_copy` calls;
  - transformers, configs and presets as files;
  - masw's moves.
- **Push:** a phone push when each task finishes.

## Review Focus

1. **An old run file holding a key since removed**, read by a model: it loads, the key ignored as today. Pinned in Task 6: `test_old_run_files_with_unknown_keys_load`.
2. **A check failing on bad input** (a profile whose receivers aren't on a line, arrays of mismatched sizes): today's exception type and message reach the user, not pydantic's wrapper. Pinned in Task 3 (`test_check_errors_keep_their_type_and_message`) and Task 4 (`test_a_bad_acquisition_says_why_as_before`).
3. **NumPy scalars and lists** (`np.float32`, `np.int64`, lists) passed where floats, ints and arrays are declared: converted as today's `__post_init__` did, with `Stream`'s arrays float32 and read-only. Pinned in Task 4: `test_coordinate_takes_numpy_scalars`, `test_stream_arrays_are_float32_and_read_only`.
4. **Objects sent to the workers** (`Split` with its parts, `Problem` with its derived arrays): their private attributes survive pickling. Pinned in Task 3 (`test_models_pickle_with_their_private_attributes`) and Task 5 (`test_problem_pickles_with_its_derived_arrays`).
5. **`Mode` as a dict key, in a set and sorted, and `Acquisition` compared across its subclasses:** the same equality, hash and order as today. Pinned in Task 4: `test_mode_sorts_and_hashes_as_its_tuple_did`, `test_acquisitions_compare_and_hash_by_their_points`.

## The conversion rules (every task)

- **R1:** `@dataclass(...)` becomes `class X(Model)`, without `slots`, `frozen` or `eq`. A pydantic model's `BaseModel` becomes `Model`, and its `model_config` keeps only what differs from `Model`'s (`extra="ignore"` where listed).
- **R2:** `field(default_factory=f)` becomes `Field(default_factory=f)`.
- **R3:** a `__post_init__` that normalizes fields (`np.asarray` with a dtype, `float()`, `tuple()`, sorting, `setflags(write=False)`) becomes `@field_validator(..., mode="after")` classmethods that return the normalized value. Its checks become one `@model_validator(mode="after")` that returns `self` and raises the same exception types with the same messages. Checks that ran before normalization run after it, on the normalized values.
- **R4:** a field computed from the others (`field(init=False)`, set with `object.__setattr__`) becomes a private attribute set in `model_post_init` when its name starts with `_`, else a `functools.cached_property` of the same name.
- **R5:** a class that defines `__eq__` also defines `__hash__` from the same values. A class pyright reports unhashable where it is used as a key gets `__hash__` over its fields.
- **R6:** collection classes keep `__iter__`, `__getitem__` and `__len__`. `__iter__` carries `# pyright: ignore[reportIncompatibleMethodOverride]`.
- **R7:** in the three repos (src, tests, scripts):
  - positional constructions become keyword ones, through the workspace's `keywords.py` (Task 4, Step 3);
  - `dataclasses.replace(x, **c)` becomes `x.replace(**c)`, and `asdict(x)` becomes `x.model_dump()`, wherever pyright says `x` is no longer a dataclass;
  - unpacking a `Mode` becomes attribute access.
  PACo's own dataclasses keep `dataclasses.replace`.
- **R8:** an `except ValidationError` whose `try` builds a sigpipe model by keyword, not with `model_validate`, also catches the check's own exception. The survey found none: sigpipe's and PAC's and PACo's catches wrap `model_validate`.

---

### Task 1: The check tools and the baseline

**Files:**
- Create: `PACo/scripts/same_outputs.py`, `PACo/scripts/load_runs.py`
- Test: `PACo/tests/test_check_tools.py` (loads each script with `importlib.util.spec_from_file_location`)
- Workspace (not committed): `lines.py`, a copy of `~/tmp/p2check/run.py` that takes its output root as its first argument

**Interfaces:**
- Produces: `differences(before: Path, after: Path) -> list[str]` and `python scripts/same_outputs.py BEFORE AFTER` (prints each difference, exits 1 if any); `load_failures(roots: Sequence[Path]) -> dict[str, str]` (folder → `"Type: message"`) and `python scripts/load_runs.py ROOT...` (prints that dict as sorted JSON).

`differences` compares the two trees file by file, by relative path:
- **Run folders:** a folder named like a run ID (`^\d{8}-\d{6}-[0-9a-f]{4}$`) pairs with the run-ID folder at the same place in the other tree, in sorted order.
- **Strings:** in every text, JSON and JSONL file, run IDs, ISO times (`\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})?`) and each tree's own root path are replaced by placeholders.
- **JSON and JSONL:** keys `run_id`, `duration_s` and any key ending in `_at` are removed at every depth. The parsed values are then compared.
- **`.npz`, `.npy`, `.hdf5`, `.h5`:** every array is compared for equal dtype and `np.array_equal(..., equal_nan=True)`, and every HDF5 attribute likewise.
- **Everything else:** compared byte for byte.
- **Output:** each difference is `"<relative path>: <array or attribute name> differs"`, `"<relative path>: differs"`, `"<relative path>: only in before"` or `"<relative path>: only in after"`.

`load_failures` finds every run folder (one holding `run.json`) under the roots. For each, it calls `RunManifest.model_validate_json` and `log_entries`, then, in each of its `window_folders`, every loader below whose file exists:
- `load_image`, `load_curves`, `read_changes`;
- `load_parameters`, `load_spread`, `load_vs_spread`, `load_misfits`, `load_samples`, `load_profiles` (`masw.inversion.window`);
- `load_petro_model`, `load_modeled_curve`, `load_profile` (`masw.petro.window`).

Each is called as its signature asks, with `M0` where it wants a mode. A `FileNotFoundError` skips the loader; any other exception is recorded under that folder.

- [ ] **Step 1: Write the failing tests**

```python
def test_same_outputs_ignores_times_run_ids_and_roots(tmp_path: Path) -> None:
    for side, run, at in (("a", "20261204-004624-2666", "2026-12-04T00:51:50.24Z"),
                          ("b", "20261205-101010-abcd", "2026-12-05T10:10:10Z")):
        folder = tmp_path / side / "line" / run
        folder.mkdir(parents=True)
        (folder / "run.json").write_text(json.dumps(
            {"run_id": run, "started_at": at, "duration_s": 1.0, "folder": str(folder), "windows": 3}))
    assert differences(tmp_path / "a", tmp_path / "b") == []

def test_same_outputs_reports_a_changed_number(tmp_path: Path) -> None:
    for side, value in (("a", 1.0), ("b", 1.5)):
        (tmp_path / side).mkdir()
        np.savez(tmp_path / side / "Spectrum_0000.npz", f=np.array([value]))
    assert differences(tmp_path / "a", tmp_path / "b") == ["Spectrum_0000.npz: f differs"]

def test_load_runs_reports_a_manifest_that_does_not_load(tmp_path: Path) -> None:
    run = tmp_path / "line" / "20261204-004624-2666"
    run.mkdir(parents=True)
    (run / "run.json").write_text("{}")
    assert list(load_failures([tmp_path])) == [str(run)]
```

- [ ] **Step 2: Run them to see them fail**

Run: `cd PACo && UV_NO_SYNC=1 uv run pytest tests/test_check_tools.py -q -p no:cacheprovider`
Expected: FAIL (the scripts don't exist).

- [ ] **Step 3: Write `scripts/same_outputs.py` and `scripts/load_runs.py`** as the Interfaces block says.

- [ ] **Step 4: Run the tests to see them pass**

Run: the Step 2 command. Expected: 3 passed.

- [ ] **Step 5: Record the baseline** in `~/tmp/one-base/before/`, on the commits named in the ledger:
  - sigpipe: `uv run --no-sync pytest -q -p no:cacheprovider -rf --basetemp ~/tmp/one-base/before/sigpipe > ~/tmp/one-base/before/sigpipe.txt`
  - PAC: `UV_NO_SYNC=1 uv run pytest -q -p no:cacheprovider -rf --basetemp ~/tmp/one-base/before/pac > ~/tmp/one-base/before/pac.txt`
  - PACo fast: `UV_NO_SYNC=1 uv run pytest -q -p no:cacheprovider -rf --basetemp ~/tmp/one-base/before/paco --deselect tests/autonomous/test_autonomous_pins.py::test_sigpipe_is_imported_at_the_commit_uv_lock_records > ~/tmp/one-base/before/paco.txt`
  - PACo slow: the same, with `-m slow --slow`, its basetemp `~/tmp/one-base/before/paco-slow` and its output in `paco-slow.txt`
  - the lines: `<workspace>/lines.sh before lines`, which runs `UV_NO_SYNC=1 uv run python <workspace>/lines.py ~/tmp/one-base/before/lines active_p2,passive_p2 4` from PACo (P2 only, never P1 nor the test profiles, the user; the seconds per profile are the timing baseline)
  - old runs: `UV_NO_SYNC=1 uv run python scripts/load_runs.py ../PAC/data/output ~/tmp/p2check/output > ~/tmp/one-base/before/loads.json`
  - the schemas: `uv run --no-sync python -c "import json; from sigpipe.masw.presets.making import PRESETS; from sigpipe.masw.presets.schemas import override_schema; print(json.dumps({str(n): override_schema(n) for n in PRESETS}, sort_keys=True))" > ~/tmp/one-base/before/schemas.json`

  Expected: each suite's counts and failures in the ledger (the failures there before this plan are its baseline).

- [ ] **Step 6: Commit** (PACo; fast suite run by hand first)

```bash
git add scripts/same_outputs.py scripts/load_runs.py tests/test_check_tools.py
UV_NO_SYNC=1 SKIP=fast-tests git commit -m "Two checks for changes that must not change results: same_outputs compares two output trees file by file, times, run IDs and roots aside; load_runs loads every run under some folders with sigpipe's loaders and lists what fails"
```

### Task 2: Numbers grouped by thousands

**Files:**
- Modify: every `.py` file under sigpipe's `src` and `tests`, PAC's `src` and `tests`, and PACo's `src`, `tests` and `scripts`. That is about 465 numbers (sigpipe 98, PAC 22, PACo 345), with the user's own change in sigpipe's `forward.py`.
- Test: `tests/test_numbers.py` in each of the three repos
- Workspace (not committed): `digits.py`

**Interfaces:**
- Produces:
  - **The rule:** a decimal number whose integer part has four digits or more groups them by thousands with `_` (`1000` → `1_000`, `20000` → `20_000`, `7200.0` → `7_200.0`). Years given to `date` or `datetime` (their first argument, or `year=`), fractional parts and exponents stay as written.
  - **`ungrouped(folders: Sequence[Path]) -> list[str]`**, in each test file: `"<file>:<line> <number>"` for each `tokenize.NUMBER` token that breaks the rule.
  - **`digits.py FILE...`:** it rewrites those numbers through `tokenize` and leaves every other character as it was. It refuses to write a file whose `ast.dump` changes.

- [ ] **Step 1: Write the failing test**, in each repo:

```python
def test_numbers_are_grouped_by_thousands() -> None:
    assert ungrouped(<the repo's src, tests and scripts folders>) == []
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run --no-sync pytest tests/test_numbers.py -q -p no:cacheprovider --no-cov` in sigpipe, and `UV_NO_SYNC=1 uv run pytest tests/test_numbers.py -q -p no:cacheprovider` in PAC and PACo.
Expected: FAIL, listing the repo's ungrouped numbers.

- [ ] **Step 3: Run `digits.py` over the three repos' files, then `ruff format` on them**

Expected: no file refused (no `ast.dump` changed), and nothing for ruff to change.

- [ ] **Step 4: Run the tests, the suites and pyright**

Run: the Step 2 commands, then the suites and pyright as in Task 4, Step 4.
Expected: the new tests pass, the suites show only the baseline's failures, and pyright reports 0 errors.

- [ ] **Step 5: Commit** (each repo; in PAC and PACo, the fast suite first)

```bash
# sigpipe: the user's forward.py change goes in with this commit, as they asked
git add src tests
git commit -m "Numbers grouped by thousands (1_000), the user's rule, their own change in forward.py with it; a test that keeps them grouped"
# PAC and PACo
UV_NO_SYNC=1 SKIP=fast-tests git commit -m "Numbers grouped by thousands (1_000), the user's rule; a test that keeps them grouped"
```

### Task 3: `Model`, the one base

**Files:**
- Create: `sigpipe/src/sigpipe/base/model.py`
- Modify: `sigpipe/src/sigpipe/base/__init__.py` (exports `Model`, `Array`)
- Test: `sigpipe/tests/base/test_model.py`

**Interfaces:**
- Produces:
  - `class Model(pydantic.BaseModel)`, with `model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)`. Frozen lives in `model_config`, not in class keywords: with class keywords, pyright wants every subclass to repeat them.
  - `Model.__init__(self, /, **data: Any) -> None`: when validation fails with exactly one error of type `value_error` or `assertion_error`, it raises the original exception (`error.errors()[0]["ctx"]["error"]`) `from None`; otherwise it raises the `ValidationError`. This keeps the dataclasses' plain errors for objects built by keyword.
  - `model_validate` is left as pydantic's: data and settings read from dicts and files still raise `ValidationError`, which sigpipe's `explain` and `priors.py` read as they do today.
  - `Model.replace(self, **changes: Any) -> Self`: a copy validated from the declared fields only (`type(self).model_fields`, never `dict(self)`, which holds cached values), updated by `changes`, built by field name (`model_validate(..., by_name=True)`), with the same unwrapping.
  - `Array = Annotated[np.ndarray, BeforeValidator(<np.asarray unless already an ndarray>), PlainSerializer(<.tolist()>, when_used="json")]`.

- [ ] **Step 1: Write the failing tests**

```python
class Sample(Model):
    x: float
    a: Array = Field(default_factory=lambda: np.zeros(2))
    _twice: float = 0.0

    def model_post_init(self, context: Any, /) -> None:
        self._twice = 2 * self.x

    @cached_property
    def size(self) -> int:
        return len(self.a)

    @model_validator(mode="after")
    def _positive(self) -> Self:
        if self.x < 0:
            raise ValueError("x must be positive")
        return self

def test_models_are_frozen() -> None:
    with pytest.raises(ValidationError):
        Sample(x=1.0).x = 2.0  # pyright: ignore[reportAttributeAccessIssue]

def test_models_refuse_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        Sample(x=1.0, y=2.0)  # pyright: ignore[reportCallIssue]

def test_arrays_keep_their_dtype_and_lists_become_arrays() -> None:
    a = np.array([1, 2], dtype=np.float32)
    assert Sample(x=1.0, a=a).a is a
    assert Sample.model_validate({"x": 1.0, "a": [1.0, 2.0]}).a.dtype == np.float64

def test_replace_validates_and_keeps_the_other_fields() -> None:
    one = Sample(x=1.0, a=np.ones(3))
    assert one.size == 3
    two = one.replace(x=2.0)
    assert (two.x, two.size, two._twice) == (2.0, 3, 4.0)  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(ValueError, match="x must be positive"):
        one.replace(x=-1.0)

def test_check_errors_keep_their_type_and_message() -> None:
    with pytest.raises(ValueError) as error:
        Sample(x=-1.0)
    assert type(error.value) is ValueError
    assert str(error.value) == "x must be positive"

def test_validating_data_keeps_pydantic_errors() -> None:
    with pytest.raises(ValidationError):
        Sample.model_validate({"x": -1.0})

def test_arrays_are_written_as_lists() -> None:
    assert Sample(x=1.0, a=np.array([1.0, 2.0])).model_dump_json() == '{"x":1.0,"a":[1.0,2.0]}'

def test_models_without_arrays_hash_by_value() -> None:
    class Key(Model):
        wave: str
        number: int
    assert {Key(wave="M", number=0): 1}[Key(wave="M", number=0)] == 1

def test_models_pickle_with_their_private_attributes() -> None:
    copy = pickle.loads(pickle.dumps(Sample(x=3.0)))
    assert (copy.x, copy._twice) == (3.0, 6.0)  # pyright: ignore[reportPrivateUsage]
```

- [ ] **Step 2: Run them to see them fail**

Run: `cd sigpipe && uv run --no-sync pytest tests/base/test_model.py -q -p no:cacheprovider --no-cov`
Expected: FAIL (`sigpipe.base.model` doesn't exist).

- [ ] **Step 3: Write `base/model.py`** as the Interfaces block says, and export `Model` and `Array` from `sigpipe.base`.

- [ ] **Step 4: Run them to see them pass**

Run: the Step 2 command. Expected: 9 passed. Then pyright on `src`: clean.

- [ ] **Step 5: Commit** (sigpipe)

```bash
git add src/sigpipe/base/model.py src/sigpipe/base/__init__.py tests/base/test_model.py
git commit -m "Model, the one base of sigpipe's data classes: a pydantic model, frozen, unknown fields refused, numpy arrays allowed (Array: lists read as arrays, arrays written as lists); replace, a validated copy; a check's own error raised as it is, not wrapped"
```

### Task 4: The base objects and `Mode`

**Files:**
- Modify: `sigpipe/src/sigpipe/base/`: `acquisition.py` (`Acquisition`, `PlanarAcquisition`, `LinearAcquisition`), `arrivals.py` (`Arrival`, `TraceArrivals`), `beamforming.py` (`Beam`), `coordinate.py` (`Coordinate`), `dispersion_curve.py` (`Mode`, `DispersionCurve`, `DispersionCurves`, `DispersionCurvesImage`, `DispersionCurvesSection`), `dispersion_image.py` (`DispersionImage`), `inversion.py` (`LayeredSamples`, `InversionResult`), `petro_model.py` (`PetroModel`, `PetroModels`, `PetroModelsSection`), `stream.py` (`Stream`), `velocity_model.py` (`VelocityModel`, `VelocityModels`, `VelocityModelsSection`)
- Modify: their uses in sigpipe, PAC and PACo (src, tests, scripts), by R7. From the survey: about 240 positional calls (`Coordinate` 145, `Mode` 91), and the `replace` calls in `algorithms/residual_phase/arrival.py`, `algorithms/shifting/shifting.py`, `masw/petro/section.py`, PAC's `io/dispersion_images.py` and `io/quality/records.py`. pyright is the full list.
- Workspace (not committed): `keywords.py`
- Test: `sigpipe/tests/base/test_base_models.py`

**Interfaces:**
- Consumes: `Model`, `Array` (Task 3).
- Produces:
  - `Mode(wave: str, number: int)`, a `Model` with `functools.total_ordering`. `__lt__` compares `(wave, number)` and `__hash__` is `hash((self.wave, self.number))`, so order and hash are the tuple's. Its other members stay.
  - `Acquisition.__hash__`: `hash((self.source, self.receivers))`.
  - Every other class keeps its fields, names, methods and properties.
- `keywords.py CLASS... -- FILE...`: for every call of a listed class, resolved through the file's imports or its own definitions, it writes `<field>=` before each positional argument. Fields are taken in declaration order, base classes' first. It prints the files it changed; then run `ruff format` on them.

- [ ] **Step 1: Write the failing tests**

```python
def test_mode_sorts_and_hashes_as_its_tuple_did() -> None:
    m0, m1, r0 = Mode(wave="M", number=0), Mode(wave="M", number=1), Mode(wave="R", number=0)
    assert sorted([r0, m1, m0]) == [m0, m1, r0]
    assert {m0: "fundamental"}[Mode(wave="M", number=0)] == "fundamental"
    assert len({m0, Mode(wave="M", number=0), m1}) == 2

def test_acquisitions_compare_and_hash_by_their_points() -> None:
    source = Coordinate(x=0.0, y=0.0, z=0.0)
    receivers = tuple(Coordinate(x=float(x), y=0.0, z=0.0) for x in range(1, 5))
    planar = PlanarAcquisition(source=source, receivers=receivers)
    linear = LinearAcquisition(source=source, receivers=receivers)
    assert planar == linear and hash(planar) == hash(linear)

def test_coordinate_takes_numpy_scalars() -> None:
    point = Coordinate(x=np.float32(1.5), y=np.int64(2), z=0)
    assert (point.x, point.y, point.z) == (1.5, 2.0, 0.0)
    assert all(type(value) is float for value in (point.x, point.y, point.z))

def test_stream_arrays_are_float32_and_read_only() -> None:
    stream = <a Stream built as tests/base/test_stream.py builds one, with xt and ts as int64 arrays>
    assert stream.xt.dtype == np.float32 and not stream.xt.flags.writeable
    assert stream.ts.dtype == np.float32 and not stream.ts.flags.writeable

def test_a_bad_acquisition_says_why_as_before() -> None:
    with pytest.raises(<the type acquisition.py raises today for receivers off the line>) as error:
        LinearAcquisition(source=<as today's test_acquisition.py does>, receivers=<off the line>)
    assert type(error.value) is <that type>
    assert str(error.value) == <the message acquisition.py raises today, copied>
```

- [ ] **Step 2: Run them to see them fail**

Run: `cd sigpipe && uv run --no-sync pytest tests/base/test_base_models.py -q -p no:cacheprovider --no-cov`
Expected: FAIL (keyword construction of `Mode`, unhashable `Acquisition`, and the like).

- [ ] **Step 3: Convert the classes by R1–R6, then rewrite their uses by R7 and R8** with `keywords.py` over sigpipe's, PAC's and PACo's src, tests and scripts.

- [ ] **Step 4: Run the tests, the suites and pyright**

Run:
- `uv run --no-sync pytest tests/base -q -p no:cacheprovider --no-cov`. Expected: all pass.
- The sigpipe suite, PAC's suite and PACo's fast suite, each with its basetemp under `~/tmp/one-base/work`. Expected: only the baseline's failures.
- pyright in the three repos. Expected: 0 errors.

- [ ] **Step 5: Commit** (each repo touched, explicit paths)

```bash
# sigpipe
git add src/sigpipe/base tests src/sigpipe/<files keywords.py changed>
git commit -m "sigpipe's base objects on Model: acquisitions, arrivals, beams, coordinates, dispersion curves and images, inversion results, petro and velocity models, streams, and Mode (its order and hash its tuple's); built by keyword, copied with replace"
# PAC, then PACo (fast suite run by hand)
UV_NO_SYNC=1 SKIP=fast-tests git commit -m "sigpipe's base objects built by keyword and copied with their replace"
```

### Task 5: The algorithms' and dataio's classes

**Files:**
- Modify:
  - `sigpipe/src/sigpipe/algorithms/inversion/rayleigh/petro/silex.py` (`SilexModel`), `silex_catalog.py` (`SilexCard`);
  - `algorithms/inversion/rayleigh/seismic/`: `data.py` (`Curve`), `dream.py` (`Problem`, `ChainResult`, `Sampled`), `mcmc.py` (`_Run`, `Sampling`), `transdimensional.py` (`Space`, `Settings`, `Chain`), `parameters.py` (`VsLayer`, `ThicknessLayer`, `FreeLayers`, `InversionParameters`, `SavedInversionParameters`; R1), `forward.py` (its positional calls);
  - `algorithms/picking/dispersion/lines.py` (`Segment`, `WindowSegments`, `Verdict`, `WindowLabels`, `_Prepared`, `LineRules`), `tracking/models.py` (`PickedMode`, `PickingParameters`), `tracking/modes.py` (`_Tracked`);
  - `dataio/section_plotting.py` (`SectionPanel`), `signal_plotting.py` (`TraceSpectra`), `selection_plotting.py` (`SelectionScores`, `extra="ignore"`), `stream/loading.py` (`SeismicHeader`);
  - their uses in the three repos, by R7.
- Test: `sigpipe/tests/algorithms/test_algorithms_models.py`

**Interfaces:**
- Consumes: `Model`, `Array` (Task 3); `keywords.py` (Task 4).
- Produces: the same classes, fields and names. `Problem`'s six derived arrays (`_vs`, `_thickness`, `_vs_from`, `_vs_to`, `_thickness_from`, `_thickness_to`) become private attributes set in `model_post_init` (R4).

- [ ] **Step 1: Write the failing test**

```python
def test_problem_pickles_with_its_derived_arrays() -> None:
    problem = <a Problem built as tests/algorithms' DREAM tests build one>
    copy = pickle.loads(pickle.dumps(problem))
    for name in ("_vs", "_thickness", "_vs_from", "_vs_to", "_thickness_from", "_thickness_to"):
        assert np.array_equal(getattr(copy, name), getattr(problem, name))
    assert isinstance(problem, Model)
```

- [ ] **Step 2: Run it to see it fail**

Run: `cd sigpipe && uv run --no-sync pytest tests/algorithms/test_algorithms_models.py -q -p no:cacheprovider --no-cov`
Expected: FAIL (`Problem` is not a `Model`).

- [ ] **Step 3: Convert the classes by R1–R6, and their uses by R7 and R8.**

- [ ] **Step 4: Run the test, the suites and pyright**, as in Task 4, Step 4. Expected: the same.

- [ ] **Step 5: Commit** (each repo touched, explicit paths)

```bash
git commit -m "The algorithms' and dataio's classes on Model: the Rayleigh inversion's samplers and parameters, Silex's models and cards, the pickers' segments, labels and settings, the plots' panels, headers and scores"
```

### Task 6: masw's classes, and `StrictModel` gone

**Files:**
- Modify `sigpipe/src/sigpipe/masw/`:
  - `inversion/priors.py` (`Derived`, `PriorRules`), `section.py` (`VelocityGrid`, `AlongLine`, `SectionWindow`, `VelocitySection`, `ComparisonGrids`), `window.py` (`WindowSampling`, `Spread`, `VsSpread`, `WindowParameters`), `measuring.py` (`BandFit`, `ModelFit`, `BoundShare`, `ModeCheck`, `InversionMeasures`);
  - `petro/line.py` (`PetroOutcome`), `section.py` (`PetroGrid`, `RockPhysicsGrid`), `window.py` (`RockPhysicsQuantity`), `measuring.py` (`PetroMeasures`);
  - `picks.py` (`PseudoSection`);
  - `presets/explaining.py` (`_Stages`), `stages.py` (`Parameter`, `Stage`), `generation.py` (`StrictModel` removed; `create_model(..., __base__=Model)`), `models.py`;
  - `quality/curve.py` (`CurveReport`, `Slide`, `PickLimits`, `CurveLimits`), `image.py` (`ImageReport`, `ImageLimits`), `measures.py` (`SignalReport`, `_Unmuted`, `Measure`, `SignalLimits`), `model.py` (`ModelReport`, `ModelLimits`), `signal.py` (`Windows`), `pick.py` (`PickMeasures`), `soil.py` (`SoilLimits`);
  - `runs/caching.py` (`Cache`), `scheduling.py` (`Split`, `_Work`), `history.py` (`Change`), `models.py` (`RecordOutcome`, `InputFile`, `WindowOutcome`, `RunManifest`);
  - `workspace.py` (`Folders`), `profiles/models.py` (`Record`, `Profile`, `ProfileSummary`), `windows/models.py` (`MASWParameters`, `Exclusions`, `MASWWindow`).
- Modify: every `StrictModel` import in the three repos, which becomes `Model`; their uses in the three repos, by R7.
- Test: `sigpipe/tests/masw/test_masw_models.py`

**Interfaces:**
- Consumes: `Model` (Task 3); `keywords.py` (Task 4).
- Produces:
  - **`extra="ignore"`:** kept on the models that read files older runs wrote (21 here): `ProfileSummary`, `Exclusions`, `RecordOutcome`, `InputFile`, `WindowOutcome`, `RunManifest`, `Change`, `WindowParameters`, `BandFit`, `ModelFit`, `BoundShare`, `ModeCheck`, `InversionMeasures`, `PetroMeasures`, `MASWWindow`, `ImageLimits`, `SoilLimits`, `PickLimits`, `CurveLimits`, `ModelLimits`, `SignalLimits`.
  - **Base config:** every other model takes it. `Record`, `Profile`, `PickMeasures` and `Measure` go from ignoring unknown keys to refusing them: no file feeds them, which Task 7's old-runs check confirms. A model one of those checks shows a file feeds moves to the list above, with a ruling in the ledger.
  - **`MASWWindow`:** frozen, like the rest.
  - **`_Work`:** a plain class with `__slots__` and the same four attributes set in `__init__`. It is the scheduler's mutable state, not data (a ruling in the ledger).
  - **PACo's subclasses:** `QualityParameters(PickLimits)`, `PetroThresholds(SoilLimits)`, `ImageThresholds(ImageLimits)`, `ModelThresholds(ModelLimits)`, `CurveThresholds(CurveLimits)` and `SignalThresholds(SignalLimits)` inherit all this unchanged.

- [ ] **Step 1: Write the failing tests**

```python
def test_old_run_files_with_unknown_keys_load() -> None:
    manifest = json.loads(<a run.json from tests/masw' run fixtures>)
    manifest["gone_since"] = 1
    assert isinstance(RunManifest.model_validate_json(json.dumps(manifest)), Model)

def test_presets_derive_from_model_and_refuse_unknown_keys() -> None:
    assert all(issubclass(preset, Model) for preset in PRESETS.values())
    with pytest.raises(PresetError):
        make_preset("active", {"not_a_stage": {}})

def test_profiles_refuse_unknown_keys() -> None:
    with pytest.raises(ValidationError):
        Record(**<a Record's fields as tests/masw' profile tests give them>, unknown=1)
```

- [ ] **Step 2: Run them to see them fail**

Run: `cd sigpipe && uv run --no-sync pytest tests/masw/test_masw_models.py -q -p no:cacheprovider --no-cov`
Expected: FAIL (no `Model` in masw yet; `Record` ignores the key).

- [ ] **Step 3: Convert the classes by R1–R6, remove `StrictModel`, and adapt the uses by R7 and R8.**

- [ ] **Step 4: Run the tests, the suites and pyright**, as in Task 4, Step 4. Expected: the same.

- [ ] **Step 5: Commit** (each repo touched, explicit paths)

```bash
git commit -m "masw's classes on Model: inversion, petro, picks, presets, quality, runs, profiles and windows; StrictModel gone, the presets generated on Model; the models that read older runs' files still ignoring keys they don't know"
```

### Task 7: The homogeneity test and the checks against the baseline

**Files:**
- Test: `sigpipe/tests/test_homogeneity.py`

**Interfaces:**
- Consumes: everything above; the baseline (Task 1).

- [ ] **Step 1: Write the test** (it passes only if Tasks 4–6 left nothing behind)

```python
def test_one_kind_of_data_class() -> None:
    found = <for each .py under src/sigpipe, parsed with ast: each `dataclass` import or decorator,
             each class deriving from NamedTuple, and each class deriving from pydantic's BaseModel
             other than Model in base/model.py, as "<file>:<line> <class or import>">
    assert found == []
```

- [ ] **Step 2: Run it**

Run: `cd sigpipe && uv run --no-sync pytest tests/test_homogeneity.py -q -p no:cacheprovider --no-cov`
Expected: PASS. A finding left from Tasks 4–6 is converted by R1–R7 first.

- [ ] **Step 3: Record the after-run.** Repeat Task 1, Step 5 into `~/tmp/one-base/after/`, the lines once (`<workspace>/lines.sh after lines`), and of PACo's slow suite only the stages the lines don't reach, picking, inversion and petrophysics (`tests/test_inversion.py tests/test_qc_inverting.py tests/test_qc_petro.py tests/test_qc_line_picking.py tests/autonomous/test_autonomous_picking.py tests/autonomous/test_autonomous_invert.py`, the user: the rest is PACo's workflow, which later steps rewrite), compared with the same tests' folders in the baseline.

- [ ] **Step 4: Compare it with the baseline**

Run:
- `UV_NO_SYNC=1 uv run python scripts/same_outputs.py ~/tmp/one-base/before/<x> ~/tmp/one-base/after/<x>`, for `<x>` in `paco-slow`, `pac` and `lines`;
- `diff` of `loads.json`, `schemas.json`, and the suites' failure lines.

Expected:
- no difference;
- no new failure to load;
- the same schemas;
- each line's time within 5 % of its baseline's.

A difference is a finding unless a second run on the old commits shows it too (a non-deterministic file: a ruling in the ledger); that run is made only then. A time over 5 % is measured again before it counts.

- [ ] **Step 5: Commit, and update the notes**

```bash
git add tests/test_homogeneity.py
git commit -m "A test that sigpipe keeps one kind of data class: no dataclass, no NamedTuple, no pydantic base but Model"
```

Then:
- `PAC/TASKS.md`: plan 1 done.
- `PAC/REPOS.md`: sigpipe's data classes are all on `Model`.
- Remove `~/tmp/one-base`.
