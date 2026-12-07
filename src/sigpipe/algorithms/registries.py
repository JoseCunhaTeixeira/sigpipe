"""The methods of each kind of computation, by the name a stage or a transformer gives them: the
registries a preset's stages and the transformers run their methods from (plan 4's pipelines
take them over).

A method needing an optional dependency imports it when run: torch for the beam
(`sigpipe[beamforming]`), keras for Silex (`sigpipe[silex]`)."""

from collections.abc import Callable

from sigpipe.algorithms.imaging.ftan import dispersion_ftan
from sigpipe.algorithms.imaging.phase_shift import dispersion_phase_shift
from sigpipe.algorithms.imaging.stacking.entropy import stack_ridge_entropy_image
from sigpipe.algorithms.imaging.stacking.linear import stack_linear as stack_images_linear
from sigpipe.algorithms.imaging.stacking.root import stack_root as stack_images_root
from sigpipe.algorithms.inversion.seismic.mcmc import inversion_mcmc
from sigpipe.algorithms.picking.dispersion.curve import pick_curves
from sigpipe.algorithms.picking.dispersion.lasso import pick_lasso
from sigpipe.algorithms.picking.dispersion.tracking import pick_tracking
from sigpipe.algorithms.picking.stream.arrival import pick_arrivals
from sigpipe.algorithms.processing.apodization import apodize_hanning
from sigpipe.algorithms.processing.correlation import correlate_cross
from sigpipe.algorithms.processing.detrending.constant import detrend_constant
from sigpipe.algorithms.processing.detrending.linear import detrend_linear
from sigpipe.algorithms.processing.filtering import filter_iir
from sigpipe.algorithms.processing.flipping import flip
from sigpipe.algorithms.processing.muting import mute
from sigpipe.algorithms.processing.normalization import normalize_onebit
from sigpipe.algorithms.processing.padding import pad
from sigpipe.algorithms.processing.residual_phase import arrival_residual_phase
from sigpipe.algorithms.processing.segmentation import slice_segments
from sigpipe.algorithms.processing.selection import selection_fk
from sigpipe.algorithms.processing.shifting import shift
from sigpipe.algorithms.processing.stacking.linear import stack_linear
from sigpipe.algorithms.processing.stacking.phase_weighted import stack_phase_weighted
from sigpipe.algorithms.processing.stacking.root import stack_root
from sigpipe.algorithms.processing.whitening.onebit import whiten_onebit
from sigpipe.algorithms.processing.whitening.onebit_apodized import whiten_onebit_apodized
from sigpipe.algorithms.processing.whitening.savgol import whiten_savgol
from sigpipe.algorithms.processing.whitening.stft_onebit import whiten_stft_onebit
from sigpipe.algorithms.processing.whitening.stft_savgol import whiten_stft_savgol
from sigpipe.objects.beam import Beam
from sigpipe.objects.dispersion import DispersionCurve, DispersionCurves, DispersionImage
from sigpipe.objects.inversion import InversionResult
from sigpipe.objects.petro_model import PetroModel
from sigpipe.objects.stream import Stream


def _beamform_cross(*args: object, **kwargs: object) -> Beam:
    from sigpipe.algorithms.imaging.beamforming import beamform_cross

    return beamform_cross(*args, **kwargs)  # type: ignore[arg-type]


def _inversion_silex(*args: object, **kwargs: object) -> PetroModel:
    from sigpipe.algorithms.inversion.petro.silex import inversion_silex

    return inversion_silex(*args, **kwargs)  # type: ignore[arg-type]


# Processing: what is done to a line's records.
APODIZATION_METHODS: dict[str, Callable[..., Stream]] = {"hanning": apodize_hanning}
CORRELATION_METHODS: dict[str, Callable[..., tuple[Stream] | tuple[Stream, Stream]]] = {
    "cross": correlate_cross,
}
DETRENDING_METHODS: dict[str, Callable[..., Stream]] = {
    "linear": detrend_linear,
    "constant": detrend_constant,
}
FILTERING_METHODS: dict[str, Callable[..., Stream]] = {"iir": filter_iir}
FLIPPING_METHODS: dict[str, Callable[..., Stream]] = {"flip": flip}
MUTING_METHODS: dict[str, Callable[..., Stream]] = {"mute": mute}
NORMALIZATION_METHODS: dict[str, Callable[..., Stream]] = {"onebit": normalize_onebit}
PADDING_METHODS: dict[str, Callable[..., Stream]] = {"zeros": pad}
RESIDUAL_PHASE_METHODS: dict[str, Callable[..., Stream]] = {"arrival": arrival_residual_phase}
SEGMENTATION_METHODS: dict[str, Callable[..., list[Stream]]] = {"slice": slice_segments}
STREAM_SELECTION_METHODS: dict[str, Callable[..., Stream | None]] = {"fk": selection_fk}
SHIFTING_METHODS: dict[str, Callable[..., Stream]] = {"shift": shift}
STREAM_STACKING_METHODS: dict[str, Callable[..., Stream]] = {
    "linear": stack_linear,
    "root": stack_root,
    "phase_weighted": stack_phase_weighted,
}
WHITENING_METHODS: dict[str, Callable[..., Stream]] = {
    "onebit": whiten_onebit,
    "onebit_apod": whiten_onebit_apodized,
    "savgol": whiten_savgol,
    "stft_onebit": whiten_stft_onebit,
    "stft_savgol": whiten_stft_savgol,
}

# Imaging: "phase" gives a window's image by phase velocity; "group" (FTAN) an image a trace by
# group velocity.
DISPERSION_METHODS: dict[str, Callable[..., DispersionImage | list[DispersionImage]]] = {
    "group": dispersion_ftan,
    "phase": dispersion_phase_shift,
}
DISPERSION_IMAGE_STACKING_METHODS: dict[str, Callable[..., DispersionImage]] = {
    "linear": stack_images_linear,
    "root": stack_images_root,
    "entropy": stack_ridge_entropy_image,
}
BEAMFORMING_METHODS: dict[str, Callable[..., Beam]] = {"cross": _beamform_cross}

# Picking: each gives the curves it picks on an image: those of its labels, its lasso's one, its
# modes.
DISPERSION_PICKING_METHODS: dict[str, Callable[..., DispersionCurves | DispersionCurve | None]] = {
    "maximum": pick_curves,  # within bounds: a box
    "lasso": pick_lasso,  # within a polygon: a lasso
    "tracking": pick_tracking,  # automatic: the ridge tracker
}
STREAM_PICKING_METHODS: dict[str, Callable[..., Stream]] = {"maximum": pick_arrivals}

# Inversion.
DISPERSION_CURVE_INVERSION_METHODS: dict[str, Callable[..., InversionResult | PetroModel]] = {
    "mcmc": inversion_mcmc,
    "silex": _inversion_silex,
}
