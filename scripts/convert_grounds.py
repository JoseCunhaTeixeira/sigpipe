"""The grounds' files from before plan 1a converted once, in place (this script is deleted once
run): every run folder (one holding run.json) and every synthlines truth folder (truth/, holding
columns.csv) under each ROOT.

    UV_NO_SYNC=1 uv run --no-sync python scripts/convert_grounds.py ROOT...

In a run, wherever they lie (its windows, their earlier attempts, what changes set aside):
- an inversion's model (SeismicInversion_Model_0000_<model>.csv) becomes its JSON, the values
  as the CSV wrote them;
- a soil column (PetroInversion_Model_0000.csv) becomes its JSON, each layer's frac and the
  elastic column under it the card's of the Silex model its window's history names (the job's
  values), and its rock physics is computed as the job computes it, its Vs and frame shear
  modulus within 1e-6 (relative) of its profiles' CSVs;
- the old CSVs and the line's four section exports are removed;
- a soil column's report that was current is measured again, and a line saved before is saved
  again with its figures: a run not measured stays so.
A run where any of this fails is left as it was. A truth folder's columns.csv becomes
columns.json (a VelocitySection). Prints each folder converted or left as it was (and why);
exits 1 when one was left.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from sigpipe.algorithms.inversion.rayleigh.petro.rock_physics import rock_physics
from sigpipe.algorithms.inversion.rayleigh.petro.silex_catalog import (
    bundled_silex_model_dir,
    load_silex_card,
)
from sigpipe.dataio.inversion.files import MODEL_STEM
from sigpipe.dataio.petro_model.files import MODEL_FILE, ROCK_PHYSICS_FILE
from sigpipe.dataio.petro_model.measuring import save_soil_report
from sigpipe.dataio.run.history import read_changes
from sigpipe.dataio.run.reports import reported
from sigpipe.objects.coordinate import UNKNOWN_COORDINATE, Coordinate
from sigpipe.objects.model import Model
from sigpipe.objects.petro_model import PetroModel, SoilType
from sigpipe.objects.velocity_model import VelocityModel, VelocitySection
from sigpipe.runs.line import PRODUCTS, save_line, save_line_figures

MODEL_HEADER = "thickness_m,vp_m/s,vs_m/s,rho_kg/m3,vs_std_m/s"
OLD_COLUMN = "PetroInversion_Model_0000.csv"
COLUMN_HEADER = "soil,thickness_m,N"
# A soil column's profiles: the rock physics' field each holds.
OLD_PROFILES = {
    "PetroInversion_Vs_0000.csv": "vs",
    "PetroInversion_ShearModulus_0000.csv": "frame_shear_modulus",
}
EXPORTS = (
    "SeismicInversion_VelocitySection_0000.hdf5",
    "PetroInversion_Section_0000.hdf5",
    "PetroInversion_ShearModulusSection_0000.hdf5",
    "PetroInversion_VsSection_0000.hdf5",
)
OLD_TRUTH = "columns.csv"
TRUTH = "columns.json"
TOLERANCE = 1e-6  # relative


def _blocks(path: Path) -> list[tuple[dict[str, str], str, list[str]]]:
    """Each block of an old CSV file (blocks parted by "---"): its "name: value" lines, its
    table's header and the table's lines."""
    blocks: list[tuple[dict[str, str], str, list[str]]] = []
    for block in path.read_text(encoding="utf-8").split("---"):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        start = next((i for i, line in enumerate(lines) if ":" not in line), len(lines))
        named = {
            key.strip(): value.strip()
            for key, value in (line.split(":", 1) for line in lines[:start])
        }
        if start == len(lines):
            raise ValueError(f"{path.name}: a block without its table")
        blocks.append((named, lines[start], lines[start + 1 :]))
    return blocks


def _position(named: dict[str, str]) -> Coordinate:
    if "position" not in named:
        return UNKNOWN_COORDINATE
    return Coordinate.from_tuple(json.loads(named["position"]))


def _velocity_model(
    path: Path, named: dict[str, str], header: str, lines: list[str]
) -> VelocityModel:
    if header != MODEL_HEADER:
        raise ValueError(f"{path.name}: its table is not a model's ({header})")
    rows = np.loadtxt(lines, delimiter=",", ndmin=2) if lines else np.empty((0, 5))
    thickness, vp, vs, rho, vs_std = rows.T
    return VelocityModel(
        thickness=thickness, vs=vs, vp=vp, rho=rho, vs_std=vs_std, position=_position(named)
    )


def _one_model(path: Path) -> VelocityModel:
    blocks = _blocks(path)
    if len(blocks) != 1:
        raise ValueError(f"{path.name}: {len(blocks)} models, one expected")
    return _velocity_model(path, *blocks[0])


def _window(run: Path, path: Path) -> Path:
    """The window folder of run `run` holding `path`, in it or below it."""
    return run / path.relative_to(run).parts[0]


def _silex_model(window: Path) -> str:
    """The Silex model window `window`'s history names for its soil columns: one."""
    names = {
        str(change.inputs.get("model"))
        for change in read_changes(window)
        if change.stage == "petro_inversion"
    }
    if len(names) != 1:
        raise ValueError(
            f"{window.name}: its history names Silex models {sorted(names)}, one expected"
        )
    return names.pop()


def _soil_column(path: Path, model: str) -> PetroModel:
    """The soil column of old file `path`, made with Silex model `model`."""
    blocks = _blocks(path)
    if len(blocks) != 1 or blocks[0][1] != COLUMN_HEADER:
        raise ValueError(f"{path.name}: not one soil column")
    named, _, lines = blocks[0]
    card = load_silex_card(bundled_silex_model_dir(model))
    soils, thickness, n = zip(*(line.split(",") for line in lines), strict=True)
    return PetroModel(
        thickness=np.array([float(value) for value in thickness]),
        soil=tuple(SoilType(soil) for soil in soils),
        n=np.array([float(value) for value in n]),
        frac=np.full(len(soils), card.frac),
        water_table=float(named["water_table_depth_m"]),
        under=card.under,
        position=_position(named),
    )


def _checked(folder: Path, column: PetroModel, window: Path) -> Model:
    """The rock physics of `column`, as the job computes it, checked against the profiles beside
    it in `folder` (those there are)."""
    profile = rock_physics(column)
    for name, field in OLD_PROFILES.items():
        if not (folder / name).exists():
            continue
        ((_, _, lines),) = _blocks(folder / name)
        old = np.loadtxt(lines, delimiter=",", ndmin=2)[:, 1]
        new = getattr(profile, field)
        if new.shape != old.shape or not np.allclose(new, old, rtol=TOLERANCE, atol=0):
            moved = np.max(np.abs(new / old - 1)) if new.shape == old.shape else None
            raise ValueError(
                f"{window.name}: its rock physics' {field} differs from {name} "
                f"({new.shape[0]} and {old.shape[0]} samples, {moved} relative at most)"
            )
    return profile


def convert_run(run: Path) -> bool:
    """Run `run`'s files from before plan 1a converted in place (the module's doc); False when
    it held none. Raises ValueError, the run left as it was, when one does not convert."""
    models = sorted(run.rglob(f"{MODEL_STEM}_*.csv"))
    columns = sorted(run.rglob(OLD_COLUMN))
    profiles = sorted(path for name in OLD_PROFILES for path in run.rglob(name))
    exports = [run / name for name in EXPORTS if (run / name).exists()]
    if not (models or columns or profiles or exports):
        return False
    # Every file read and checked before any is written: a run that does not convert is left
    # as it was.
    written: dict[Path, Model] = {}
    for path in models:
        written[path.with_suffix(".json")] = _one_model(path)
    measured: list[tuple[Path, str]] = []  # the soil columns whose report was current
    silex_models: set[str] = set()
    for path in columns:
        window = _window(run, path)
        model = _silex_model(window)
        silex_models.add(model)
        column = _soil_column(path, model)
        written[path.parent / MODEL_FILE] = column
        written[path.parent / ROCK_PHYSICS_FILE] = _checked(path.parent, column, window)
        if path.parent == window and reported(path):
            measured.append((window, model))
    if both := [path for path in written if path.exists()]:
        raise ValueError(f"already in the new form: {[str(p.relative_to(run)) for p in both]}")
    if len(silex_models) > 1:
        raise ValueError(f"soil columns of several Silex models: {sorted(silex_models)}")
    saved = any((run / kind.FILE).exists() for kind in PRODUCTS)

    for path, item in written.items():
        item.save(path)
    for path in (*models, *columns, *profiles, *exports):
        path.unlink()
    for window, model in measured:
        save_soil_report(window, model)
    if saved:
        save_line_figures(run, save_line(run, next(iter(silex_models), None)))
    return True


def convert_truth(truth: Path) -> None:
    """Truth folder `truth`'s columns.csv as its VelocitySection's JSON (columns.json)."""
    path = truth / OLD_TRUTH
    models = tuple(_velocity_model(path, *block) for block in _blocks(path))
    VelocitySection(models=models).save(truth / TRUTH)
    path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("roots", type=Path, nargs="+")
    arguments = parser.parse_args()
    left = 0
    for root in arguments.roots:
        for run in sorted(path.parent for path in root.rglob("run.json")):
            try:
                if convert_run(run):
                    print(f"converted {run}", flush=True)
            except ValueError as error:
                left += 1
                print(f"left as it was {run}: {error}", flush=True)
        for path in sorted(root.rglob(f"truth/{OLD_TRUTH}")):
            try:
                convert_truth(path.parent)
                print(f"converted {path.parent}", flush=True)
            except ValueError as error:
                left += 1
                print(f"left as it was {path.parent}: {error}", flush=True)
    sys.exit(1 if left else 0)


if __name__ == "__main__":
    main()
