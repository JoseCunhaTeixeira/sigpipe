"""sigpipe is homogeneous: one kind of data class (no dataclass, no NamedTuple, no pydantic base
but Model), every layer sorted by the same domains and its imports going one way, and no word of
a workflow built on it."""

import ast
import importlib
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import sigpipe

SOURCE = Path(sigpipe.__file__).parent
MODEL = SOURCE / "objects" / "model.py"
# sigpipe's top: the core's layers, its applications and its commands (SPECFEM2D's, the bundled
# Silex models').
TOP = {
    *("objects/", "io/", "algorithms/", "figures/", "pipelines/", "running/", "applications/"),
    "specfem2d.py",
    "silex.py",
}
# The domains, in import order: an algorithm imports those of its own domain or above it.
DOMAINS = (
    *("acquisition", "records", "dispersion", "beams"),
    *("grounds", "forward", "inversion", "measures"),
)
# The layers sorted by domain (a folder a domain, or a module a domain), and what their domains
# share beside them.
BY_FOLDER = {"objects": {"model.py", "explaining.py", "coordinate.py"}, "algorithms": set()}
BY_MODULE = {"figures": {"style.py", "sections.py"}, "pipelines/steps": {"files.py"}}
# The layers each layer imports, beside itself: running the objects' base alone.
IMPORTED = {
    "objects": set(),
    "running": {"objects.model"},
    "io": {"objects"},
    "algorithms": {"objects", "running"},
    "figures": {"objects"},
    "pipelines": {"objects", "running", "algorithms", "figures"},
}
CORE = (*IMPORTED, "specfem2d")
# The modules that import torch or keras: the beamforming and silex extras.
EXTRAS = (
    "sigpipe.algorithms.beams.beamforming",
    "sigpipe.algorithms.inversion.dispersion.petro.silex",
)
# The words of the workflows built on sigpipe: their assistant or agent, their QC process and its
# gates (G1, G2, ...), the applications themselves.
WORKFLOW = re.compile(r"\b(assistant|agents?|qc|gates?|workflows?|pac|paco)\b", re.IGNORECASE)
GATE = re.compile(r"\bG[0-9]\b")


def _other_kinds(path: Path) -> list[str]:
    found: list[str] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module == "dataclasses":
            found.append(f"{node.lineno} from dataclasses import")
        elif isinstance(node, ast.Import) and any(one.name == "dataclasses" for one in node.names):
            found.append(f"{node.lineno} import dataclasses")
        elif isinstance(node, ast.ClassDef):
            decorators = {ast.unparse(one).split("(")[0] for one in node.decorator_list}
            bases = {ast.unparse(one) for one in node.bases}
            if decorators & {"dataclass", "dataclasses.dataclass"}:
                found.append(f"{node.lineno} {node.name}, a dataclass")
            if bases & {"NamedTuple", "typing.NamedTuple"}:
                found.append(f"{node.lineno} {node.name}, a NamedTuple")
            if bases & {"TypedDict", "typing.TypedDict"}:
                found.append(f"{node.lineno} {node.name}, a TypedDict")
            if bases & {"BaseModel", "pydantic.BaseModel"} and path != MODEL:
                found.append(f"{node.lineno} {node.name}, a BaseModel")
    return [f"{path.relative_to(SOURCE)}:{one}" for one in found]


# No parameter of a public function nor field of a class is a name of the table's old column,
# says its unit by an abbreviation, a prefix or outside SI (degrees and dB its two others), or
# counts by an n_.
SHORT = frozenset(
    {
        *("f", "fs", "freqs", "f0", "f0s", "fmin", "fmax", "fmins", "fmaxs", "nf", "n_freqs"),
        *("vs", "vp", "rho", "vs_err", "vs_std", "vp_vs", "vmin", "vmax", "vmins", "vmaxs", "nv"),
        *("xt", "ts", "t", "t0", "dt", "nt", "tmin", "tmax", "tmins", "tmaxs", "sampling_freq"),
        *("fv_map", "xy_map", "nx", "nz", "xs", "ys", "zs", "dz", "dx", "vs_min", "depth_max"),
        *("distance_min", "lambdas", "lam", "wl", "k", "omega", "n", "nu", "frac", "alpha"),
        *("dc", "disp", "img", "obs", "pred", "corr", "seg", "src", "rec", "dist", "amp", "pos"),
        *("idx", "params", "cfg", "arr", "val", "tmp", "res", "info", "fig", "ax"),
    }
)
ABBREVIATED = re.compile(
    r"(_Hz|_sec|_pts|_ms|_km|_kms|_km_per_s|_cm|_mm|_gpa|_mpa|_kpa|_g_per_cm3|_pct|_percent)$|^n_"
)


def _contents(folder: Path) -> set[str]:
    """A folder's modules and packages."""
    return {
        path.name + ("/" if path.is_dir() else "")
        for path in folder.iterdir()
        if path.name not in ("__init__.py", "__pycache__")
        and (path.suffix == ".py" or path.is_dir())
    }


def test_every_module_says_what_it_holds_and_a_package_lists_no_files() -> None:
    # Each fact written once: a module's docstring says what it holds, a package's what it is
    # (its files listed by pydoc, not by hand); a package holds its docstring alone (no exports:
    # one import path).
    for source in sorted(SOURCE.rglob("*.py")):
        tree = ast.parse(source.read_text(encoding="utf-8"))
        docstring = ast.get_docstring(tree)
        assert docstring, source.relative_to(SOURCE)
        if source.name == "__init__.py":
            assert not re.search(r"^- \S+: ", docstring, re.M), source.relative_to(SOURCE)
            assert all(isinstance(node, ast.Expr) for node in tree.body), source.relative_to(SOURCE)


def test_every_layer_is_sorted_by_domain() -> None:
    assert _contents(SOURCE) == TOP
    found = [
        f"{layer}/{name}"
        for layers, kind in ((BY_FOLDER, "/"), (BY_MODULE, ".py"))
        for layer, shared in layers.items()
        for name in sorted(_contents(SOURCE / layer) - shared)
        if name not in {domain + kind for domain in DOMAINS}
    ]
    assert found == []


def _names(path: Path) -> list[tuple[int, str]]:
    """The parameters of `path`'s public functions and methods, and the fields of its classes."""
    found: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            arguments = (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
            found += [(node.lineno, one.arg) for one in arguments]
        elif isinstance(node, ast.ClassDef):
            found += [
                (one.lineno, one.target.id)
                for one in node.body
                if isinstance(one, ast.AnnAssign) and isinstance(one.target, ast.Name)
            ]
    return found


def test_names_are_in_full() -> None:
    found = [
        f"{path.relative_to(SOURCE)}:{line} {name}"
        for path in sorted(SOURCE.rglob("*.py"))
        for line, name in _names(path)
        if name in SHORT or ABBREVIATED.search(name)
    ]
    assert found == []


def _local_names(path: Path) -> list[tuple[int, str]]:
    """The names `path` gives in its functions: every parameter (private functions' and lambdas'
    too), and every name assigned or looped over."""
    found: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
            arguments = (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
            found += [(one.lineno, one.arg) for one in arguments]
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            found.append((node.lineno, node.id))
    return found


def test_local_names_are_in_full() -> None:
    # A local name is a name as a field's is: none of the table's old column.
    found = [
        f"{path.relative_to(SOURCE)}:{line} {name}"
        for path in sorted(SOURCE.rglob("*.py"))
        for line, name in _local_names(path)
        if name in SHORT or ABBREVIATED.search(name)
    ]
    assert found == []


# A quantity's name ends with its SI unit, '/' written _per_; a dimensionless one with none.
QUANTITY = re.compile(
    r"^(velocit|frequenc|period|time|duration|delay|lags?$|depth|thickness|elevation|position|"
    r"distance|offset|spacing|wavelength|slowness|wavenumber|densit|modul|pressure|stress|"
    r"excitation|azimuth|angle|snr|phase|energ)"
)
UNIT = re.compile(
    r"_(m|s|hz|kg|pa|n|rad|m_per_s|s_per_m|kg_per_m3|kg_per_m2|m_per_n|n_per_m|n_per_m2|n_per_m3|"
    r"rad_per_m|rad_per_s|degrees|db)$"
)
# An image's energies are normalized, of no unit; a divisor divides a quantity as a factor
# multiplies it.
DIMENSIONLESS = re.compile(
    r"_(ratio|fraction|factor|divisor|count|index|indice|type|kind|mode|number)s?$|_indices$"
    r"|^energies$"
    r"|_in_[a-z_]+s$|^(\w+_)?(points|samples|cells|receivers|elements|nodes)_per_\w+$"
)
NUMBERS = frozenset(
    {"float", "int", "ndarray", "np.ndarray", "NDArray", "Float64Array", "Floats", "tuple"}
    | {"list", "Sequence", "Finite", "Positive", "NonNegative", "PositiveInt", "NonNegativeInt"}
)


def _leaves(annotation: ast.expr) -> list[str]:
    """The types an annotation is made of: Annotated's first, both sides of a |, a container's
    items."""
    if isinstance(annotation, ast.Subscript):
        container = ast.unparse(annotation.value)
        items = (
            annotation.slice.elts if isinstance(annotation.slice, ast.Tuple) else [annotation.slice]
        )
        if container in ("Annotated", "typing.Annotated"):
            return _leaves(items[0])
        return [container, *(leaf for item in items for leaf in _leaves(item))]
    if isinstance(annotation, ast.BinOp):
        return [*_leaves(annotation.left), *_leaves(annotation.right)]
    if isinstance(annotation, ast.Constant):
        return ["None"] if annotation.value is None else ["..."]
    return [ast.unparse(annotation)]


def _numeric(annotation: ast.expr | None) -> bool:
    if annotation is None:
        return False
    leaves = set(_leaves(annotation)) - {"None", "..."}
    return bool(leaves) and leaves <= NUMBERS and bool(leaves - {"tuple", "list", "Sequence"})


def _quantities(path: Path) -> list[tuple[int, str]]:
    """The names a number of `path` is given by: its functions' parameters, its classes' fields
    and its module's constants, each typed as a number."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            arguments = (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
            found += [(one.lineno, one.arg) for one in arguments if _numeric(one.annotation)]
        elif isinstance(node, ast.ClassDef):
            found += [
                (one.lineno, one.target.id)
                for one in node.body
                if isinstance(one, ast.AnnAssign)
                and isinstance(one.target, ast.Name)
                and _numeric(one.annotation)
            ]
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant | ast.Tuple):
            values = node.value.elts if isinstance(node.value, ast.Tuple) else [node.value]
            if values and all(
                isinstance(one, ast.Constant)
                and isinstance(one.value, int | float)
                and not isinstance(one.value, bool)
                for one in values
            ):
                found += [
                    (node.lineno, one.id) for one in node.targets if isinstance(one, ast.Name)
                ]
    return found


def test_every_quantity_names_its_unit() -> None:
    sources = [*sorted(SOURCE.rglob("*.py")), SOURCE.parents[1] / "core" / "sigpipe_core.pyi"]
    found = [
        f"{path.name}:{line} {name}"
        for path in sources
        for line, name in _quantities(path)
        if any(QUANTITY.search(word) for word in name.lower().strip("_").split("_"))
        and not UNIT.search(name.lower())
        and not DIMENSIONLESS.search(name.lower())
    ]
    assert found == []


# A part of a whole is a fraction, in one word: no name says share, nor does a measure's id or a
# key. A word that is no part of a whole (a verb, `shared`) is no name here.
WORDS = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|[0-9]+")
ONE_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
CODE = [SOURCE.parents[1] / folder for folder in ("src", "tests", "experiments")]
# numpy's own name, and the XDG data folder's (~/.local/share).
NAMES_OF_OTHERS = {"shares_memory", "share"}


def _a_part_of_a_whole(name: str) -> bool:
    return name not in NAMES_OF_OTHERS and any(
        re.fullmatch(r"shares?", word.lower()) for word in WORDS.findall(name)
    )


def _written_names(path: Path) -> list[tuple[int, str]]:
    """The names `path` writes: variables, attributes, parameters, keywords, functions, classes,
    imports, and the strings that are one name (a measure's id, a key)."""
    found: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Name):
            found.append((node.lineno, node.id))
        elif isinstance(node, ast.Attribute):
            found.append((node.lineno, node.attr))
        elif isinstance(node, ast.arg):
            found.append((node.lineno, node.arg))
        elif isinstance(node, ast.keyword) and node.arg:
            found.append((node.value.lineno, node.arg))
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            # A test's name is a sentence, its verbs English.
            if not node.name.startswith("test_"):
                found.append((node.lineno, node.name))
        elif isinstance(node, ast.alias):
            found.append((node.lineno, (node.asname or node.name).split(".")[-1]))
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and ONE_NAME.fullmatch(node.value)
        ):
            found.append((node.lineno, node.value))
    return found


def test_a_part_of_a_whole_is_a_fraction() -> None:
    found = [
        f"{path.relative_to(SOURCE.parents[1])}:{line} {name}"
        for folder in CODE
        for path in sorted(folder.rglob("*.py"))
        for line, name in _written_names(path)
        if _a_part_of_a_whole(name)
    ]
    assert found == []


# Nor does a text (a comment, a description, a test's name): share as a noun, of a part of a
# whole, written before or after what it is a part of.
PART_OF_A_WHOLE_TEXT = re.compile(
    r"(?:(?<![a-z])(?:the|a|its|their)[ _]|'s )share(?![a-z])|(?<![a-z])share[ _]of(?![a-z])",
    re.IGNORECASE,
)


def test_a_text_says_fraction_for_a_part_of_a_whole() -> None:
    found = [
        f"{path.relative_to(SOURCE.parents[1])}:{number}: {line.strip()}"
        for folder in CODE
        for path in sorted(folder.rglob("*.py"))
        if path != Path(__file__)
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if PART_OF_A_WHOLE_TEXT.search(line)
    ]
    assert found == []


# One way for a bounded float: Finite, Positive and NonNegative (objects/model.py), with the
# field's other bounds in its Field. No pydantic type of the kind, no `float` with a bound in its
# Field nor an `Annotated[float, Field(...)]` written out, no allow_inf_nan: the infinities are
# refused by the three types and by nothing else.
BOUNDS = {"gt", "ge", "lt", "le", "multiple_of", "allow_inf_nan"}
PYDANTIC_FLOATS = {"PositiveFloat", "NegativeFloat", "NonNegativeFloat", "NonPositiveFloat"} | {
    "FiniteFloat",
    "confloat",
}


def _bounded_floats(path: Path) -> list[str]:
    found: list[str] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Name | ast.Attribute):
            name = node.id if isinstance(node, ast.Name) else node.attr
            if name in PYDANTIC_FLOATS:
                found.append(f"{node.lineno} {name}")
        elif isinstance(node, ast.keyword) and node.arg == "allow_inf_nan":
            found.append(f"{node.value.lineno} allow_inf_nan")
        elif isinstance(node, ast.AnnAssign) and "float" in ast.unparse(node.annotation):
            fields = [
                call
                for part in (node.annotation, node.value)
                for call in (ast.walk(part) if part else [])
                if isinstance(call, ast.Call) and ast.unparse(call.func) == "Field"
            ]
            if any(one.arg in BOUNDS for call in fields for one in call.keywords):
                found.append(
                    f"{node.lineno} {ast.unparse(node.target)}: {ast.unparse(node.annotation)}"
                )
    return found


def test_a_bounded_float_is_finite_positive_or_non_negative() -> None:
    found = [
        f"{path.relative_to(SOURCE)}:{one}"
        for path in sorted(SOURCE.rglob("*.py"))
        if path != MODEL
        for one in _bounded_floats(path)
    ]
    assert found == []


def test_one_kind_of_data_class() -> None:
    found = [one for path in sorted(SOURCE.rglob("*.py")) for one in _other_kinds(path)]
    assert found == []


def _module(path: Path) -> tuple[str, ...]:
    """The dotted parts of `path`'s module, without "sigpipe"."""
    parts = path.relative_to(SOURCE).with_suffix("").parts
    return parts[:-1] if parts[-1] == "__init__" else parts


def _imported(path: Path) -> list[tuple[int, tuple[str, ...]]]:
    """The modules of sigpipe `path` imports (a name imported from a module counted as its
    module), with their lines, lazy imports included."""
    found: list[tuple[int, tuple[str, ...]]] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module == "sigpipe":
            found += [(node.lineno, (one.name,)) for one in node.names]
        elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith("sigpipe."):
            found.append((node.lineno, tuple((node.module or "").split(".")[1:])))
        elif isinstance(node, ast.Import):
            found += [
                (node.lineno, tuple(one.name.split(".")[1:]))
                for one in node.names
                if one.name.startswith("sigpipe.")
            ]
    return found


def _layer(module: tuple[str, ...]) -> str:
    return "pipelines" if module[0] == "pipelines" else module[0].removesuffix(".py")


def _domain(module: tuple[str, ...]) -> str | None:
    """The domain of `module` in a layer sorted by domain, None for what its domains share."""
    place = module[2:] if module[:2] == ("pipelines", "steps") else module[1:]
    return place[0] if place and place[0] in DOMAINS else None


def _breaks(module: tuple[str, ...], imported: tuple[str, ...]) -> bool:
    """Whether `module` importing `imported` breaks the one way of the imports."""
    layer, other = _layer(module), _layer(imported)
    if layer == "applications":
        return other == "applications" and imported[1] != module[1]
    if other == "applications" or layer not in IMPORTED:
        return other == "applications"
    if other != layer:
        return not any(
            ".".join(imported) == one or ".".join(imported).startswith(one + ".")
            for one in IMPORTED[layer]
        )
    domain, imported_domain = _domain(module), _domain(imported)
    return (
        layer == "algorithms"
        and domain is not None
        and imported_domain is not None
        and DOMAINS.index(imported_domain) > DOMAINS.index(domain)
    )


def test_imports_go_one_way() -> None:
    found = [
        f"{path.relative_to(SOURCE)}:{line} imports sigpipe.{'.'.join(imported)}"
        for path in sorted(SOURCE.rglob("*.py"))
        if len(_module(path)) > 0
        for line, imported in _imported(path)
        if _layer(_module(path)) != "applications" or imported[0] == "applications"
        if _breaks(_module(path), imported)
    ]
    assert found == []


# The pickers: each imports what they share (peaks) and never another picker; a measure reads a
# curve and its image, never the tracker's own.
PICKING = ("algorithms", "dispersion", "picking")
PICKERS = ("box", "lasso", "tracking")


def test_a_picker_imports_what_the_pickers_share_never_another() -> None:
    for picker in PICKERS:
        place = SOURCE.joinpath(*PICKING, picker)
        sources = sorted(place.rglob("*.py")) if place.is_dir() else [place.with_suffix(".py")]
        imported = {module for source in sources for _, module in _imported(source)}
        assert (*PICKING, "peaks") in imported, picker
        others = {(*PICKING, other) for other in PICKERS if other != picker}
        crossed = {module for module in imported if module[:4] in others}
        assert not crossed, f"{picker} imports {crossed}"
    for source in sorted(SOURCE.joinpath("algorithms", "measures").rglob("*.py")):
        tracker = {
            module for _, module in _imported(source) if module[:4] == (*PICKING, "tracking")
        }
        assert not tracker, f"{source.name} imports {tracker}"


def test_the_core_never_imports_an_application() -> None:
    found = [
        f"{path.relative_to(SOURCE)}:{line} imports sigpipe.{'.'.join(imported)}"
        for path in sorted(SOURCE.rglob("*.py"))
        if _module(path)[:1] != ("applications",)
        for line, imported in _imported(path)
        if imported[0] == "applications"
    ]
    assert found == []


def test_sigpipe_imports_without_its_extras() -> None:
    # Every module imported where torch and keras cannot be, but those of the extras: a run that
    # uses neither beamforming nor Silex starts its workers without them.
    script = f"""
import importlib, pkgutil, sys

class Blocked:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("torch", "keras", "keras_nlp"):
            raise ModuleNotFoundError(name + " blocked", name=name)

sys.meta_path.insert(0, Blocked())
import sigpipe
for module in pkgutil.walk_packages(sigpipe.__path__, "sigpipe."):
    if module.name not in {EXTRAS!r}:
        importlib.import_module(module.name)
"""
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2_000:]


def test_no_word_of_a_workflow() -> None:
    found = [
        f"{path.relative_to(SOURCE)}:{number}: {line.strip()}"
        for path in sorted([*SOURCE.rglob("*.py"), *SOURCE.rglob("*.yaml")])
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if WORKFLOW.search(line) or GATE.search(line)
    ]
    assert found == []


# What no code reads: a removed generator's record length, a coordinate's tuples and products, a
# variation's widening and bound (PACo's own), unused figure constants; and what a view computes,
# PAC's (sigpipe is code, no UI).
GONE = (
    ("sigpipe.figures.records", None, "gather_view"),
    ("sigpipe.figures.records", None, "GATHER_SAMPLES"),
    ("sigpipe.figures.grounds", None, "thinned_profile"),
    ("sigpipe.figures.grounds", None, "ThinnedProfile"),
    ("sigpipe.figures.grounds", None, "PROFILE_POINT_COUNT"),
    ("sigpipe.algorithms.grounds.sections.smoothing", None, "VIEW_POSITION_COUNT"),
    ("sigpipe.algorithms.grounds.sections.velocity", None, "VIEW_ELEVATION_COUNT"),
    ("sigpipe.objects.grounds.ground", "Ground", "slowest_shear_velocity_m_per_s"),
    ("sigpipe.objects.grounds.ground", "ProfileGround", "slowest_shear_velocity_m_per_s"),
    ("sigpipe.objects.grounds.velocity_model", "VelocityModel", "slowest_shear_velocity_m_per_s"),
    ("sigpipe.objects.grounds.velocity_model", "VelocityGrid", "slowest_shear_velocity_m_per_s"),
    ("sigpipe.objects.grounds.velocity_model", "VelocitySection", "slowest_shear_velocity_m_per_s"),
    ("sigpipe.objects.grounds.drawing", "DrawnGround", "slowest_shear_velocity_m_per_s"),
    ("sigpipe.objects.coordinate", "Coordinate", "from_tuple"),
    ("sigpipe.objects.coordinate", "Coordinate", "dot"),
    ("sigpipe.objects.coordinate", "Coordinate", "cross"),
    ("sigpipe.objects.coordinate", None, "tuples_to_coordinates"),
    ("sigpipe.objects.grounds.ground", "Variation", "within"),
    ("sigpipe.objects.grounds.ground", "Variation", "strength"),
    ("sigpipe.figures.grounds", None, "_PICKED"),
    ("sigpipe.figures.grounds", None, "_MODELED"),
    ("sigpipe.figures.grounds", None, "_SMALL"),
)


def test_what_no_code_reads_is_gone() -> None:
    found = []
    for module, owner, name in GONE:
        holder = importlib.import_module(module)
        holder = holder if owner is None else getattr(holder, owner)
        fields = getattr(holder, "model_fields", {})
        if hasattr(holder, name) or name in fields:
            found.append(f"{module}.{owner or ''}.{name}")
    assert found == []
    dependencies = tomllib.loads((SOURCE.parents[1] / "pyproject.toml").read_text())["project"][
        "dependencies"
    ]
    assert not [one for one in dependencies if re.match(r"(tqdm|pandas)\b", one)]
