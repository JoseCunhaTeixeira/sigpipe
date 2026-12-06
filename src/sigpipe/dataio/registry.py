from collections.abc import Callable, Sequence
from pathlib import Path

from matplotlib.figure import Figure

from sigpipe.base.beamforming import Beam
from sigpipe.base.inversion import InversionResult
from sigpipe.base.stream import Stream
from sigpipe.dataio.beam.loading import load_beams
from sigpipe.dataio.beam.plotting import plot_beamforming
from sigpipe.dataio.beam.saving import save_beam
from sigpipe.dataio.dispersion.plotting import (
    plot_dispersion_curves,
    plot_dispersion_image,
)
from sigpipe.dataio.dispersion.section import plot_dispersion_curves_section
from sigpipe.dataio.inversion.plotting import plot_density_curves
from sigpipe.dataio.inversion.saving import save_inversion_result
from sigpipe.dataio.petro_model.plotting import plot_petro_models
from sigpipe.dataio.petro_model.section import plot_petro_models_section
from sigpipe.dataio.stream.loading import (
    load_gero_active,
    load_gero_passive,
    load_seismic,
    load_stream,
)
from sigpipe.dataio.stream.plotting import plot_stream
from sigpipe.dataio.stream.saving import save_stream
from sigpipe.dataio.velocity_model.plotting import plot_velocity_models
from sigpipe.dataio.velocity_model.section import plot_velocity_models_section
from sigpipe.objects.dispersion import (
    DispersionCurves,
    DispersionImage,
    DispersionSection,
    GroupDispersionImage,
)
from sigpipe.objects.model import Model
from sigpipe.objects.petro_model import PetroModel, PetroSection
from sigpipe.objects.velocity_model import VelocityModel, VelocitySection


def resolve_handler[R](
    handlers: dict[type, Callable[..., R]], instance: object
) -> Callable[..., R] | None:
    """
    Look up the handler registered for `instance`'s exact type, falling back to
    its base classes (in MRO order) so a handler registered for a base type
    also covers its subclasses unless a more specific override exists.
    """
    for klass in type(instance).__mro__:
        handler = handlers.get(klass)
        if handler is not None:
            return handler
    return None


def save_object(item: Model, path: Path) -> None:
    """`item` as its own file at `path` (a name without its suffix), with its kind's suffix:
    .hdf5 for an object of large arrays, .json for any other."""
    item.save(path.with_name(f"{path.name}{'.hdf5' if item.HDF5 else '.json'}"))


def objects_loader[M: Model](kind: type[M]) -> Callable[[Sequence[Path]], list[M]]:
    """The reader of files each holding an object of `kind`."""

    def load(file_paths: Sequence[Path]) -> list[M]:
        """The object each of `file_paths` holds."""
        return [kind.load(path) for path in file_paths]

    return load


SAVE_HANDLERS: dict[type, Callable[..., None]] = {
    Stream: save_stream,
    DispersionImage: save_object,
    GroupDispersionImage: save_object,
    DispersionCurves: save_object,
    VelocityModel: save_object,
    VelocitySection: save_object,
    InversionResult: save_inversion_result,
    Beam: save_beam,
    PetroModel: save_object,
    PetroSection: save_object,
}

LOAD_HANDLERS: dict[
    str,
    Callable[..., list[Stream]]
    | Callable[..., list[DispersionImage]]
    | Callable[..., list[GroupDispersionImage]]
    | Callable[..., list[DispersionCurves]]
    | Callable[..., list[VelocityModel]]
    | Callable[..., list[Beam]]
    | Callable[..., list[PetroModel]],
] = {
    "stream": load_stream,
    "gero_passive": load_gero_passive,
    "gero_active": load_gero_active,
    "seismic": load_seismic,
    "dispersion_image": objects_loader(DispersionImage),
    "group_dispersion_image": objects_loader(GroupDispersionImage),
    "dispersion_curves": objects_loader(DispersionCurves),
    "velocity_models": objects_loader(VelocityModel),
    "beam": load_beams,
    "petro_models": objects_loader(PetroModel),
}

PLOT_HANDLERS: dict[type, Callable[..., Figure]] = {
    DispersionImage: plot_dispersion_image,
    GroupDispersionImage: plot_dispersion_image,
    DispersionCurves: plot_dispersion_curves,
    Stream: plot_stream,
    VelocityModel: plot_velocity_models,
    InversionResult: plot_density_curves,
    Beam: plot_beamforming,
    PetroModel: plot_petro_models,
}


SECTION_HANDLERS: dict[type, Callable[..., Figure]] = {
    VelocitySection: plot_velocity_models_section,
    DispersionSection: plot_dispersion_curves_section,
    PetroSection: plot_petro_models_section,
}
