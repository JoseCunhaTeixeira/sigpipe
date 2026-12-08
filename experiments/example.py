"""A worked example: a passive line's records cut into segments, whitened, correlated with the
first receiver and stacked, then imaged and its mode 0 picked; each step's settings named as its
function takes them, the pipeline written as YAML beside what it made."""

from pathlib import Path

from sigpipe.objects.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.seismic_files import read_streams
from sigpipe.pipelines.pipeline import Pipeline
from sigpipe.pipelines.steps.files import Plot, Save
from sigpipe.pipelines.steps.imaging import DispersionPhaseShift
from sigpipe.pipelines.steps.picking import PickBox
from sigpipe.pipelines.steps.processing import (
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

data_dir = Path("/path/to/data/dir/")
file_paths = [data_dir / f"file{number}.data" for number in range(1, 5)]
saving_dir = Path("/path/to/saving/dir/")

# The line's 7 receivers, 1 m apart; a passive record's source stands at the first.
receivers = tuple(Coordinate(x=x, y=0, z=0) for x in range(7))
acquisition = LinearAcquisition(source=receivers[0], receivers=receivers)

pipeline = Pipeline(
    steps=(
        DetrendConstant(),
        DetrendLinear(),
        FilterIIR(min_frequency=10_000, max_frequency=20_000, order=4),
        SliceSegments(segment_duration=0.002, segment_step=0.002),
        WhitenOnebitApodized(min_frequency=10_000, max_frequency=20_000, taper_bandwidth=1_000),
        NormalizeOnebit(),
        ApodizeHanning(taper_fraction=0.1),
        CorrelateCross(virtual_source_index=0),
        StackPhaseWeighted(coherence_power=2),
        Plot(normalize=True),
        Save(),
        Pad(sample_count=1_000, taper_sample_count=25),
        DispersionPhaseShift(
            wave_type="rayleigh",
            min_frequency=0,
            max_frequency=2_000_000,
            min_velocity=1,
            max_velocity=7_000,
        ),
        PickBox(
            modes=[0],
            min_frequencies=[20_000],
            max_frequencies=[200_000],
            max_velocities=[2_500],
            min_wavelengths=[0.0065],
            max_wavelengths=[0.1],
        ),
        Plot(),
        Save(),
    )
)


def run() -> None:
    streams = read_streams(file_paths, [acquisition] * len(file_paths), by_offset=True)
    pipeline.run(streams, saving_dir)
    pipeline.save(saving_dir / "pipeline.yaml")  # read back by Pipeline.load
