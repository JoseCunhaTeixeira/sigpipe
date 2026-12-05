"""Every transformer a config can name, by its name."""

from typing import Any

from sigpipe.base.transformer import Transformer
from sigpipe.transformers.apodization import Apodize
from sigpipe.transformers.beamforming import Beamform
from sigpipe.transformers.composites import (
    ActiveImaging,
    ActiveShotCorrelation,
    BidirectionalCorrelate,
    PassiveActiveImaging,
    PassiveImaging,
    RecordPreprocessing,
)
from sigpipe.transformers.correlation import Correlate
from sigpipe.transformers.detrending import Detrend
from sigpipe.transformers.dispersion import Dispersion
from sigpipe.transformers.filtering import Filter
from sigpipe.transformers.flipping import Flip
from sigpipe.transformers.forward import Forward
from sigpipe.transformers.getting import GetArrivals, GetDispersionCurves
from sigpipe.transformers.invert import Invert
from sigpipe.transformers.loading import Load
from sigpipe.transformers.mutting import Mute
from sigpipe.transformers.normalization import Normalize
from sigpipe.transformers.padding import Pad
from sigpipe.transformers.picking import Pick
from sigpipe.transformers.plotting import Plot, PlotSpectra
from sigpipe.transformers.plotting_section import PlotSection
from sigpipe.transformers.residual_phase import ArrivalResidualPhase
from sigpipe.transformers.saving import Save
from sigpipe.transformers.selection import Selection
from sigpipe.transformers.shifting import Shift
from sigpipe.transformers.slicing import Slice
from sigpipe.transformers.stacking import Stack
from sigpipe.transformers.whitening import Whiten

# Not PlotSelection: it draws the scores of a Selection of its own pipeline, which a file cannot
# name.
TRANSFORMERS: dict[str, type[Transformer[Any, Any]]] = {
    transformer.__name__: transformer
    for transformer in (
        ActiveImaging,
        ActiveShotCorrelation,
        Apodize,
        ArrivalResidualPhase,
        Beamform,
        BidirectionalCorrelate,
        Correlate,
        Detrend,
        Dispersion,
        Filter,
        Flip,
        Forward,
        GetArrivals,
        GetDispersionCurves,
        Invert,
        Load,
        Mute,
        Normalize,
        Pad,
        PassiveActiveImaging,
        PassiveImaging,
        Pick,
        Plot,
        PlotSection,
        PlotSpectra,
        RecordPreprocessing,
        Save,
        Selection,
        Shift,
        Slice,
        Stack,
        Whiten,
    )
}
