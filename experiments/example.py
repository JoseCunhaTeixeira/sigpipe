from pathlib import Path

from sigpipe.objects.acquisition import PlanarAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.transformers import (
    Apodize,
    Correlate,
    Detrend,
    Filter,
    Load,
    Normalize,
    Plot,
    Slice,
    Stack,
    Whiten,
)
from sigpipe.transformers.dispersion import Dispersion
from sigpipe.transformers.padding import Pad
from sigpipe.transformers.picking import Pick
from sigpipe.transformers.saving import Save

data_dir = Path("/path/to/data/dir/")
file_paths = [
    data_dir / "file1.data",
    data_dir / "file2.data",
    data_dir / "file3.data",
    data_dir / "file4.data",
]

saving_dir = Path("/path/to/saving/dir/")

source = Coordinate(x=0, y=0, z=0)
receivers = (
    Coordinate(x=0, y=0, z=0),
    Coordinate(x=1, y=0, z=0),
    Coordinate(x=2, y=0, z=0),
    Coordinate(x=3, y=0, z=0),
    Coordinate(x=4, y=0, z=0),
    Coordinate(x=5, y=0, z=0),
    Coordinate(x=6, y=0, z=0),
)
acquisition = PlanarAcquisition(
    source=source, receivers=receivers
)  # Planar acquisition can have (x, y) coordinates, but all z must be equal

pipeline = (
    Load(
        file_paths=file_paths,
        data_type="seismic",
        params={
            "acquisitions": [acquisition] * len(file_paths),  # one a file
            "sort": True,
            "receivers_to_load": [0, 1, 2, 3, 4, 5, 6],  # Load all 7 traces
        },
    )
    >> Detrend(method="constant")
    >> Detrend(method="linear")
    >> Filter(method="iir", params={"min_frequency": 10_000, "max_frequency": 20_000, "order": 4})
    >> Slice(params={"segment_duration": 0.002, "segment_step": 0.002})
    >> Whiten(
        method="onebit_apod",
        params={"min_frequency": 10_000, "max_frequency": 20_000, "taper_bandwidth": 1_000},
    )
    >> Normalize(method="onebit")
    >> Apodize(method="hanning", params={"taper_fraction": 0.1})
    >> Correlate(method="cross", params={"virtual_source_index": 0})
    >> Stack(method="phase_weighted", params={"coherence_power": 2})
    >> Plot(folder_path=saving_dir, params={"normalize": True})
    >> Save(folder_path=saving_dir)
    >> Pad(params={"sample_count": 1_000, "taper_sample_count": 25})
    >> Dispersion(
        method="phase",
        params={
            "wave_type": "rayleigh",
            "min_frequency": 0,
            "max_frequency": 2_000_000,
            "min_velocity": 0,
            "max_velocity": 7_000,
        },
    )
    >> Pick(
        method="maximum",
        params={
            "modes": [0],
            "min_frequencies": [20_000],
            "max_frequencies": [200_000],
            "min_velocities": [0],
            "max_velocities": [2_500],
            "min_wavelengths": [0.0065],
            "max_wavelengths": [0.1],
        },
    )
    >> Plot(folder_path=saving_dir)
    >> Save(folder_path=saving_dir)
)


def run() -> None:
    pipeline.run()
