"""Every Model of sigpipe saved and loaded back as it was: one small instance of each, built from
its fields' types (the least each takes: one item, the first kind, a default where it has one),
or, where its own checks ask for more, given here; and its arrays' JSON schema saying what they
hold, for a client generated from it."""

import importlib
import pkgutil
import types
import typing
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from enum import Enum
from inspect import isabstract
from pathlib import Path
from typing import Annotated, Any, Literal, TypeAliasType, get_args, get_origin

import numpy as np
import pytest
from pydantic import ValidationError
from pydantic.fields import FieldInfo

import sigpipe
from sigpipe.algorithms.inversion.dispersion.petro.catalog import (
    BUNDLED_FROM_SILEX,
    CARD_FILE,
    VOCABULARY_FILE,
    bundled_silex_model_folder,
)
from sigpipe.applications.line.modeling import Receivers
from sigpipe.applications.line.processing import LineProcessing
from sigpipe.objects.acquisition.acquisition import LinearAcquisition, PlanarAcquisition
from sigpipe.objects.acquisition.profile import ProcessingMode, Profile, ProfileKind
from sigpipe.objects.beams.beam import Beam
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import DispersionCurve, DispersionImage, Eigenfunctions
from sigpipe.objects.dispersion.sections import DispersionSection
from sigpipe.objects.forward.noises import Defect
from sigpipe.objects.forward.wavefield import Wavefield
from sigpipe.objects.forward.wavelet import BandWavelet, FileWavelet, Klauder, Ormsby
from sigpipe.objects.grounds.drawing import Body, Drawing, DrawnGround
from sigpipe.objects.grounds.petro_model import (
    PetroGrid,
    PetroModel,
    PetroSection,
    SoilProperties,
    SoilType,
)
from sigpipe.objects.grounds.velocity_model import Elastic, VelocityGrid, VelocityModel
from sigpipe.objects.inversion.inversion import MODEL_NAMES, InversionResult, KeptModels
from sigpipe.objects.inversion.silex import SilexCard, Vocabulary
from sigpipe.objects.measures.report import ImageReport
from sigpipe.objects.model import Model
from sigpipe.objects.records.spectra import TraceSpectra
from sigpipe.objects.records.stream import Stream
from sigpipe.pipelines.pipeline import Pipeline
from sigpipe.pipelines.steps.beams import BeamformCross
from sigpipe.pipelines.steps.dispersion import DispersionFTAN, DispersionPhaseShift, PickLasso
from sigpipe.pipelines.steps.files import Save

for found in pkgutil.walk_packages(sigpipe.__path__, "sigpipe."):
    importlib.import_module(found.name)


def _subclasses(base: type[Model]) -> Iterator[type[Model]]:
    for one in base.__subclasses__():
        yield one
        yield from _subclasses(one)


MODELS = sorted(
    {one for one in _subclasses(Model) if one.__module__.startswith("sigpipe.")},
    key=lambda one: f"{one.__module__}.{one.__qualname__}",
)
# What no file holds: the parts of a run (their callables: an inversion's, a window's, a split's
# steps), a Silex model (its network, saved as keras's own file beside its card and vocabulary).
NEVER_SAVED = {"InversionParts", "WindowParts", "Split", "SilexModel"}


class _Unbuilt(Exception):
    """A value of this type cannot be made from its type alone."""


def _value(annotation: object) -> object:
    """The least value of `annotation`: one item, the first kind, None where it may be."""
    if isinstance(annotation, TypeAliasType):
        return _value(annotation.__value__)
    origin, arguments = get_origin(annotation), get_args(annotation)
    if origin is Annotated:
        if arguments[0] is np.ndarray:
            return np.array([1.0, 2.0])
        return _value(arguments[0])
    if origin is Literal:
        return arguments[0]
    if origin in (types.UnionType, typing.Union):
        if type(None) in arguments:
            return None
        for one in arguments:
            try:
                return _value(one)
            except _Unbuilt, ValidationError, ValueError, TypeError:
                continue
        raise _Unbuilt(annotation)
    if origin is tuple:
        if len(arguments) == 2 and arguments[1] is Ellipsis:
            return (_value(arguments[0]),)
        return tuple(_value(one) for one in arguments)
    container = origin or annotation
    if isinstance(container, type) and issubclass(container, (list, set, frozenset, dict)):
        return container()
    if origin is Mapping:
        return {}
    if origin is Sequence:
        return ()
    if isinstance(annotation, type):
        if issubclass(annotation, Model):
            return _instance(annotation)
        if issubclass(annotation, Enum):
            return next(iter(annotation))
        if issubclass(annotation, bool):
            return True
        if issubclass(annotation, int):
            return 1
        if issubclass(annotation, float):
            return 1.0
        if issubclass(annotation, str):
            return "a"
        if issubclass(annotation, Path):
            return Path("a")
        if issubclass(annotation, datetime):
            return datetime(2026, 1, 1, tzinfo=UTC)
    raise _Unbuilt(annotation)


def _field_value(field: FieldInfo) -> object:
    annotation = field.annotation
    if field.metadata:
        annotation = Annotated[annotation, *field.metadata]  # pyright: ignore[reportInvalidTypeArguments]
    return _value(annotation)


def _instance[M: Model](model: type[M]) -> M:
    """One small instance of `model`: given here where its checks ask for it, else its required
    fields' least values."""
    if model.__name__ in GIVEN:
        return GIVEN[model.__name__]()
    return model(
        **{
            name: _field_value(field)
            for name, field in model.model_fields.items()
            if field.is_required()
        }
    )


HERE = Coordinate(x_m=0.0, y_m=0.0, z_m=0.0)
ACROSS = LinearAcquisition(source=HERE, receivers=(HERE.replace(x_m=1.0), HERE.replace(x_m=2.0)))
GRID = np.array([[1.0, 2.0], [3.0, 4.0]])
WAVELET = Path(__file__).with_name("round_trip_wavelet.csv")


def _bundled[M: Model](model: type[M], file: str) -> M:
    """The card or vocabulary of the first Silex model sigpipe bundles."""
    return model.load(bundled_silex_model_folder(next(iter(BUNDLED_FROM_SILEX))) / file)


def _layers(count: int) -> dict[str, Any]:
    """A soil column's `count` layers, loose sand each."""
    return {
        "thicknesses_m": np.full(count, 2.0),
        "soils": (SoilType.SAND,) * count,
        "coordination_numbers": np.full(count, 6.0),
        "non_slipping_fractions": np.full(count, 0.5),
        "water_table_depth_m": 1.0,
        "position": HERE,
    }


# The instances whose own checks ask for more than their fields' least values, by class name.
GIVEN: dict[str, Callable[[], Any]] = {
    "BandWavelet": lambda: BandWavelet(min_frequency_hz=4.0, max_frequency_hz=80.0),
    "Ormsby": lambda: Ormsby(
        rise_start_frequency_hz=4.0,
        rise_end_frequency_hz=8.0,
        fall_start_frequency_hz=60.0,
        fall_end_frequency_hz=80.0,
    ),
    "Klauder": lambda: Klauder(start_frequency_hz=4.0, end_frequency_hz=80.0),
    "Profile": lambda: Profile(
        name="line", kind=ProfileKind.ACTIVE, records=(), receivers=(HERE,), trace_indices=(0,)
    ),
    "Defect": lambda: Defect(kind="dead", receiver_index=1),
    "Receivers": lambda: Receivers(count=2, spacing_m=1.0),
    "Pipeline": lambda: Pipeline(steps=(Save(),)),
    "LineProcessing": lambda: LineProcessing(
        mode=ProcessingMode.ACTIVE,
        records=Pipeline(steps=(Save(),)),
        windows=Pipeline(steps=(Save(),)),
    ),
    "Beam": lambda: Beam(
        powers=GRID,
        x_positions_m=np.array([0.0, 1.0]),
        y_positions_m=np.array([0.0, 1.0]),
        acquisition=PlanarAcquisition(source=HERE, receivers=ACROSS.receivers),
    ),
    "DispersionImage": lambda: DispersionImage(
        energies=GRID,
        frequencies_hz=np.array([10.0, 20.0]),
        velocities_m_per_s=np.array([100.0, 200.0]),
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=ACROSS,
        position=HERE,
    ),
    "Eigenfunctions": lambda: Eigenfunctions(
        frequency_hz=20.0,
        wave_type="love",
        mode=0,
        phase_velocity_m_per_s=300.0,
        top_depths_m=np.array([0.0, 2.0]),
        horizontal_displacements=np.array([1.0, 0.5]),
        horizontal_stresses_pa=np.array([0.0, 10.0]),
    ),
    "DispersionSection": lambda: DispersionSection(
        curves=(_instance(DispersionCurve).replace(position=HERE),)
    ),
    "Wavefield": lambda: Wavefield(
        positions_m=np.array([0.0, 1.0]),
        elevations_m=np.array([0.0, -1.0]),
        times_s=np.array([0.01]),
        vertical_amplitudes=GRID[None],
        horizontal_amplitudes=-GRID[None],
        quantity="velocity",
    ),
    "FileWavelet": lambda: FileWavelet(path=WAVELET),
    "Body": lambda: Body(
        name="block",
        material=_instance(Elastic),
        points_m=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0)),
    ),
    "Drawing": lambda: Drawing(span_m=(0.0, 2.0), depth_m=2.0, cell_m=(1.0, 1.0)),
    "DrawnGround": lambda: DrawnGround(
        drawing=_instance(Drawing),
        grid=VelocityGrid(
            positions_m=np.array([0.5, 1.5]),
            elevations_m=np.array([-0.5, -1.5]),
            shear_velocities_m_per_s=GRID,
            ground_elevations_m=np.zeros(2),
            floor_elevations_m=np.full(2, -2.0),
        ),
    ),
    "PetroGrid": lambda: PetroGrid(
        positions_m=np.array([0.0, 1.0]),
        elevations_m=np.array([0.0, -1.0]),
        soil_names=np.array([["loose_sand", "clay"], ["clay", "loose_sand"]]),
        coordination_numbers=GRID,
        water_table_elevations_m=np.array([-1.0, -1.0]),
    ),
    "PetroModel": lambda: PetroModel(**_layers(1)),
    "PetroSection": lambda: PetroSection(models=(PetroModel(**_layers(1)),)),
    "SoilProperties": lambda: SoilProperties(
        sand_fraction=0.5,
        clay_fraction=0.2,
        porosity=0.4,
        van_genuchten_alpha_per_m=2.0,
        van_genuchten_n=1.5,
        residual_water_content=0.05,
    ),
    "Elastic": lambda: Elastic(
        shear_velocity_m_per_s=200.0,
        compressional_velocity_m_per_s=400.0,
        density_kg_per_m3=1_800.0,
    ),
    "KeptModels": lambda: KeptModels(
        interface_depths_m=np.array([[2.0]]),
        shear_velocities_m_per_s=np.array([[100.0, 200.0]]),
        noise_factors=np.array([1.0]),
        rms_m_per_s=np.array([1.0]),
        chain_count=1,
    ),
    "InversionResult": lambda: InversionResult.model_validate(
        {
            **{
                name: _field_value(field)
                for name, field in InversionResult.model_fields.items()
                if field.is_required()
            },
            "models": dict.fromkeys(MODEL_NAMES, _instance(VelocityModel)),
            "predicted_curves": dict.fromkeys(MODEL_NAMES, ()),
            "kept_models": _instance(KeptModels),
        }
    ),
    "SilexCard": lambda: _bundled(SilexCard, CARD_FILE),
    "Vocabulary": lambda: _bundled(Vocabulary, VOCABULARY_FILE),
    "TraceSpectra": lambda: TraceSpectra(
        positions_m=np.array([0.0, 1.0]), frequencies_hz=np.array([10.0, 20.0]), amplitudes=GRID
    ),
    "Stream": lambda: Stream(
        amplitudes=GRID,
        times_s=np.array([0.0, 0.001]),
        sampling_frequency_hz=1_000.0,
        acquisition=ACROSS,
    ),
    "BeamformCross": lambda: BeamformCross(
        medium_velocity_m_per_s=300.0,
        min_x_m=-1.0,
        max_x_m=1.0,
        min_y_m=-1.0,
        max_y_m=1.0,
        grid_step_m=0.5,
        min_frequency_hz=None,
        max_frequency_hz=None,
    ),
    "DispersionFTAN": lambda: DispersionFTAN(
        wave_type="rayleigh",
        min_frequency_hz=5.0,
        max_frequency_hz=50.0,
        min_velocity_m_per_s=100.0,
        max_velocity_m_per_s=500.0,
    ),
    "DispersionPhaseShift": lambda: DispersionPhaseShift(
        wave_type="rayleigh",
        min_frequency_hz=5.0,
        max_frequency_hz=50.0,
        min_velocity_m_per_s=100.0,
        max_velocity_m_per_s=500.0,
    ),
    "PickLasso": lambda: PickLasso(
        lasso_vertices=((10.0, 100.0), (20.0, 100.0), (20.0, 200.0)), mode=0
    ),
}
# The bases a model is made of, never one itself (abstract), and their generic forms.
SAVED = [
    one
    for one in MODELS
    if one.__name__ not in NEVER_SAVED and not isabstract(one) and "[" not in one.__name__
]


@pytest.mark.parametrize("model", SAVED, ids=lambda one: one.__qualname__)
def test_every_model_is_loaded_as_it_was_saved(model: type[Model], tmp_path: Path) -> None:
    instance = _instance(model)
    path = tmp_path / f"{model.__name__}.{'hdf5' if model.HDF5 else 'json'}"

    instance.save(path)

    assert model.load(path) == instance


def _array_schemas(model: type[Model]) -> dict[str, dict[str, Any]]:
    """The JSON schema of each of `model`'s array fields (its own, beside None's)."""
    properties = model.model_json_schema()["properties"]
    found: dict[str, dict[str, Any]] = {}
    for name, field in model.model_fields.items():
        if "ndarray" not in repr(field.annotation) + repr(field.metadata):
            continue
        schema = properties[name]
        found[name] = next(
            (one for one in schema.get("anyOf", [schema]) if one.get("type") == "array"), schema
        )
    return found


def _bare_arrays(schema: object, where: str) -> Iterator[str]:
    """Where `schema` holds an array that does not say its items."""
    if isinstance(schema, dict):
        if schema.get("type") == "array" and not {"items", "prefixItems"} & schema.keys():
            yield where
        for key, value in schema.items():
            yield from _bare_arrays(value, f"{where}.{key}")
    elif isinstance(schema, list):
        for index, value in enumerate(schema):
            yield from _bare_arrays(value, f"{where}[{index}]")


# A figure's panel: its normalization is matplotlib's, of no JSON schema.
WITHOUT_SCHEMA = {"SectionPanel"}


@pytest.mark.parametrize(
    "model",
    [one for one in SAVED if one.__name__ not in WITHOUT_SCHEMA],
    ids=lambda one: one.__qualname__,
)
def test_every_array_says_what_it_holds(model: type[Model]) -> None:
    # Its items: numbers, booleans or text, a list of them a dimension.
    assert list(_bare_arrays(model.model_json_schema(), model.__name__)) == []


def _nested(schema: dict[str, Any]) -> tuple[int, str]:
    """An array schema's dimensions and the type of its items."""
    dimension_count = 0
    while schema.get("type") == "array":
        dimension_count, schema = dimension_count + 1, schema["items"]
    return dimension_count, schema["type"]


def test_a_grid_is_a_list_of_lists_and_a_mask_of_booleans() -> None:
    assert _nested(_array_schemas(DispersionImage)["energies"]) == (2, "number")
    assert _nested(_array_schemas(DispersionImage)["frequencies_hz"]) == (1, "number")
    assert _nested(_array_schemas(VelocityGrid)["shear_velocities_m_per_s"]) == (2, "number")
    assert _nested(_array_schemas(Wavefield)["vertical_amplitudes"]) == (3, "number")
    assert _nested(_array_schemas(PetroGrid)["soil_names"]) == (2, "string")
    assert _nested(_array_schemas(ImageReport)["coherent_columns"]) == (1, "boolean")
