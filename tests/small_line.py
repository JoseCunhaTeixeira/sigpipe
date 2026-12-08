"""A small line shared by the modellers' and the perturbations' tests: its layered ground, its two
end shots' acquisitions and their modal shots."""

import numpy as np
from layered_grounds import layered

from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.forward.modeling import ModeExcitation, ShotContent
from sigpipe.objects.forward.wavelet import BandWavelet
from sigpipe.pipelines.steps.forward import ModalShots

SOIL = layered((2.0, 4.0, 10.0), (150.0, 250.0, 600.0), (400.0, 600.0, 1_400.0), (1_700.0, 1_800.0, 2_000.0))  # fmt: skip
RECEIVERS = np.arange(12) * 2.0
SAMPLING_FREQUENCY = 500.0
DURATION = 0.5
WAVELET = BandWavelet(min_frequency=4.0, max_frequency=50.0)
CONTENT = ShotContent(
    mode_excitations=(
        ModeExcitation(mode=0, strength=1.0, min_frequency=1.0, max_frequency=120.0),
    ),
    direct_p_wave=0.3,
    head_waves=0.2,
    reflections=0.1,
    air_wave=0.2,
)
SHOTS = ModalShots(
    ground=SOIL,
    sampling_frequency=SAMPLING_FREQUENCY,
    duration=DURATION,
    wavelet=WAVELET,
    content=CONTENT,
    shot_times=(0.0, 0.004),
    quantity="displacement",
    reach=30.0,
)


def acquisition(source_position: float) -> LinearAcquisition:
    return LinearAcquisition(
        source=Coordinate(x=source_position, y=0.0, z=0.0),
        receivers=tuple(Coordinate(x=float(position), y=0.0, z=0.0) for position in RECEIVERS),
    )


ACQUISITIONS = [acquisition(-4.0), acquisition(26.0)]
