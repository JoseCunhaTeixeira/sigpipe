"""The docs' code, run as written, so that it says what the code does.

- The README's Python blocks, in order, in a folder that holds what they read: a passive profile's
  four records (records/, the pipeline's block), and an active profile with a profile's processing
  (data/records/active_p1 and active.yaml, the profile's block), whose chains sample less than
  Sampling's defaults ask (CHEAP_SAMPLING), so that it runs in seconds.
- The SPECFEM2D guide's profile (docs/specfem2d.md): its file gives every key of each section, and
  its Python block models it, SPECFEM2D's seismograms the stub's (conftest's specfem_runs)."""

import re
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from layered_grounds import layered

from sigpipe.algorithms.forward.dispersion.seismic import mode_velocities
from sigpipe.algorithms.forward.waveform.fullwave.runs import Run
from sigpipe.applications.profile.folder import list_runs
from sigpipe.applications.profile.inversion import RESULT_FILE, SECTION_FIGURE
from sigpipe.applications.profile.manifest import MANIFEST_FILE, RunManifest
from sigpipe.applications.profile.modeling import (
    ColumnGround,
    ProfileDescription,
    ProfileNoise,
    Receivers,
    Recording,
    Shots,
    ShotSource,
)
from sigpipe.io.profile_folder import read_profile, write_profile
from sigpipe.io.seismic_files import write_stream
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.forward.modeling import Specfem2D
from sigpipe.objects.model import Model
from sigpipe.objects.records.stream import Stream
from sigpipe.pipelines.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
SPECFEM2D_GUIDE = ROOT / "docs" / "specfem2d.md"
PROCESSINGS = Path(__file__).parent / "processings"
PYTHON_BLOCK = re.compile(r"^```python\n(.*?)^```$", re.DOTALL | re.MULTILINE)
YAML_BLOCK = re.compile(r"^```yaml\n(.*?)^```$", re.DOTALL | re.MULTILINE)
# The profile's chains: 2 of 2_000 iterations, not 5 of 200_000.
CHEAP_SAMPLING = "Sampling(iteration_count=2_000, chain_count=2)"

# The passive records: 7 receivers, 20 ms of noise at 1 MHz (MiniSEED's times hold microseconds).
NOISE_SAMPLING_FREQUENCY_HZ = 1_000_000.0
NOISE_SAMPLE_COUNT = 20_000
# The active profile: 36 receivers 1 m apart and a shot 2 m beyond each end, its records 1 s long
# at 1 kHz: the mode 0 of 4 m at 150 m/s over a half-space at 300 m/s, from 5 to 80 Hz, its shot
# DELAY_S after a record's start.
GROUND = layered((4.0, 0.0), (150.0, 300.0), (300.0, 600.0), (1_800.0, 2_000.0))
RECEIVER_POSITIONS_M = np.arange(36.0)
SHOT_POSITIONS_M = {"1.mseed": -2.0, "2.mseed": 37.0}
SAMPLING_FREQUENCY_HZ = 1_000.0
MIN_FREQUENCY_HZ, MAX_FREQUENCY_HZ = 5.0, 80.0
DELAY_S = 0.05


def _noise_records(folder: Path) -> None:
    rng = np.random.default_rng(0)
    folder.mkdir()
    for number in range(1, 5):
        amplitudes = rng.standard_normal((7, NOISE_SAMPLE_COUNT)).astype(np.float32)
        stream = Stream(
            amplitudes=amplitudes,
            times_s=np.arange(NOISE_SAMPLE_COUNT) / NOISE_SAMPLING_FREQUENCY_HZ,
            sampling_frequency_hz=NOISE_SAMPLING_FREQUENCY_HZ,
            acquisition=None,
        )
        write_stream(stream, folder / f"file{number}.mseed")


def _shot(source_position_m: float, rng: np.random.Generator) -> Stream:
    """A shot's record: GROUND's mode 0 from `source_position_m` (m), each frequency at its phase
    velocity and spreading as 1/√r, over a faint noise."""
    sample_count = int(SAMPLING_FREQUENCY_HZ)
    frequencies_hz = np.fft.rfftfreq(sample_count, 1 / SAMPLING_FREQUENCY_HZ)
    band = (frequencies_hz >= MIN_FREQUENCY_HZ) & (frequencies_hz <= MAX_FREQUENCY_HZ)
    (velocities_m_per_s,) = mode_velocities(
        GROUND, frequencies_hz[band], wave_type="rayleigh", velocity_type="phase", mode_count=1
    )
    distances_m = np.abs(RECEIVER_POSITIONS_M - source_position_m)
    spectra = np.zeros((distances_m.size, frequencies_hz.size), dtype=complex)
    rise = (frequencies_hz[band] - MIN_FREQUENCY_HZ) / (MAX_FREQUENCY_HZ - MIN_FREQUENCY_HZ)
    delays_s = distances_m[:, None] / velocities_m_per_s + DELAY_S
    spectra[:, band] = np.sin(np.pi * rise) ** 2 * np.exp(
        -2j * np.pi * frequencies_hz[band] * delays_s
    )
    amplitudes = np.fft.irfft(spectra, sample_count) / np.sqrt(distances_m)[:, None]
    amplitudes += 1e-4 * rng.standard_normal(amplitudes.shape)
    return Stream(
        amplitudes=amplitudes.astype(np.float32),
        times_s=np.arange(sample_count) / SAMPLING_FREQUENCY_HZ,
        sampling_frequency_hz=SAMPLING_FREQUENCY_HZ,
        acquisition=LinearAcquisition(
            source=Coordinate(x_m=source_position_m, y_m=0.0, z_m=0.0),
            receivers=tuple(
                Coordinate(x_m=float(position_m), y_m=0.0, z_m=0.0)
                for position_m in RECEIVER_POSITIONS_M
            ),
        ),
    )


# The pipeline's block images up to 2 MHz, as the worked example does: above these records' top
# frequency, where the phase shift stops, saying so.
@pytest.mark.filterwarnings("ignore:max_frequency_hz .* is past the records' top:UserWarning")
def test_the_readmes_python_blocks_run_as_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocks = PYTHON_BLOCK.findall(README.read_text(encoding="utf-8"))
    assert len(blocks) == 2
    assert blocks[1].count("Sampling()") == 1
    blocks[1] = blocks[1].replace("Sampling()", CHEAP_SAMPLING)
    _noise_records(tmp_path / "records")
    rng = np.random.default_rng(0)
    write_profile(
        tmp_path / "data" / "records" / "active_p1",
        {name: _shot(position_m, rng) for name, position_m in SHOT_POSITIONS_M.items()},
    )
    shutil.copy(PROCESSINGS / "active.yaml", tmp_path / "active.yaml")
    monkeypatch.chdir(tmp_path)
    namespaces: list[dict[str, object]] = []
    for number, block in enumerate(blocks, start=1):
        namespace: dict[str, object] = {"__name__": "__main__"}
        exec(compile(block, f"README.md, block {number}", "exec"), namespace)
        namespaces.append(namespace)

    # The pipeline's block: what Plot and Save wrote, and the pipeline read back the same.
    results = tmp_path / "results"
    assert Pipeline.load(results / "pipeline.yaml") == namespaces[0]["pipeline"]
    assert sorted(path.name for path in results.glob("DispersionCurves_*")) == [
        "DispersionCurves_0000.json",
        "DispersionCurves_0000.png",
    ]
    # The profile's block: a run whose two windows were picked and inverted, and the profile's
    # section.
    processing_folder = tmp_path / "data" / "processing"
    (run,) = list_runs(processing_folder)
    run_folder = processing_folder / run
    manifest = RunManifest.load(run_folder / MANIFEST_FILE)
    assert manifest.ended == "completed"
    assert [window.status for window in manifest.windows] == ["succeeded", "succeeded"]
    assert all((run_folder / window.folder / RESULT_FILE).exists() for window in manifest.windows)
    assert (run_folder / SECTION_FIGURE).exists()


# A profile description's sections, each the model its keys are.
SECTIONS: dict[str, type[Model]] = {
    "ground": ColumnGround,
    "receivers": Receivers,
    "shots": Shots,
    "record": Recording,
    "source": ShotSource,
    "noise": ProfileNoise,
    "specfem2d": Specfem2D,
}


def test_the_specfem2d_guides_profile_gives_every_key_and_is_modeled_as_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, specfem_runs: list[Run]
) -> None:
    guide = SPECFEM2D_GUIDE.read_text(encoding="utf-8")
    (profile_file,) = YAML_BLOCK.findall(guide)
    (block,) = PYTHON_BLOCK.findall(guide)
    # Its calls guarded, as a script's must be: their meshing's worker processes import it again.
    assert 'if __name__ == "__main__":' in block
    keys = yaml.safe_load(profile_file)
    assert set(keys) == set(ProfileDescription.model_fields)
    assert {name: set(keys[name]) for name in SECTIONS} == {
        name: set(model.model_fields) for name, model in SECTIONS.items()
    }

    (tmp_path / "profile.yaml").write_text(profile_file, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    exec(compile(block, "docs/specfem2d.md", "exec"), {"__name__": "__main__"})

    profile = read_profile(tmp_path / "profiles" / "my_profile")
    assert len(profile.receivers) == keys["receivers"]["count"]
    assert len(profile.records) == 2  # the two end shots
    assert specfem_runs  # SPECFEM2D asked
