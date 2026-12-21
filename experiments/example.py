"""A worked example: a passive profile's records cut into segments, whitened, correlated with the
first receiver and stacked, then imaged and its mode 0 picked; each step's settings named as its
function takes them, the pipeline written as YAML beside what it made."""

from pathlib import Path

from sigpipe.io.seismic_files import read_streams
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.picking import Box
from sigpipe.pipelines.pipeline import Pipeline
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift, PickBox
from sigpipe.pipelines.steps.files import Plot, Save
from sigpipe.pipelines.steps.records import (
    ApodizeHanning,
    CorrelateCross,
    DetrendConstant,
    DetrendLinear,
    FilterIIR,
    NormalizeOnebit,
    Pad,
    SliceSegments,
    StackPhaseWeighted,
    WhitenOnebitApodized,
)

data_folder = Path("/path/to/data/dir/")
file_paths = [data_folder / f"file{number}.data" for number in range(1, 5)]
saving_folder = Path("/path/to/saving/dir/")

# The profile's 7 receivers, 1 m apart; a passive record's source stands at the first.
receivers = tuple(Coordinate(x_m=x, y_m=0, z_m=0) for x in range(7))
acquisition = LinearAcquisition(source=receivers[0], receivers=receivers)

pipeline = Pipeline(
    steps=(
        DetrendConstant(),
        DetrendLinear(),
        FilterIIR(min_frequency_hz=10_000, max_frequency_hz=20_000, order=4),
        SliceSegments(segment_duration_s=0.002, segment_step_s=0.002),
        WhitenOnebitApodized(
            min_frequency_hz=10_000, max_frequency_hz=20_000, taper_bandwidth_hz=1_000
        ),
        NormalizeOnebit(),
        ApodizeHanning(taper_fraction=0.1),
        CorrelateCross(virtual_source_index=0),
        StackPhaseWeighted(coherence_power=2),
        Plot(normalize=True),
        Save(),
        Pad(sample_count=1_000, taper_sample_count=25),
        DispersionPhaseShift(
            wave_type="rayleigh",
            min_frequency_hz=0,
            max_frequency_hz=2_000_000,
            min_velocity_m_per_s=1,
            max_velocity_m_per_s=7_000,
        ),
        PickBox(
            boxes=(
                Box(
                    mode=0,
                    min_frequency_hz=20_000,
                    max_frequency_hz=200_000,
                    max_velocity_m_per_s=2_500,
                    min_wavelength_m=0.0065,
                    max_wavelength_m=0.1,
                ),
            )
        ),
        Plot(),
        Save(),
    )
)


def run() -> None:
    streams = read_streams(file_paths, [acquisition] * len(file_paths), by_offset=True)
    pipeline.run(streams, saving_folder)
    pipeline.save(saving_folder / "pipeline.yaml")  # read back by Pipeline.load
