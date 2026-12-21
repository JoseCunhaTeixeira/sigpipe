# sigpipe - Signal processing pipeline

[![CI](https://github.com/JoseCunhaTeixeira/sigpipe/actions/workflows/ci.yml/badge.svg)](https://github.com/JoseCunhaTeixeira/sigpipe/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.14+](https://img.shields.io/badge/python-3.14%2B-blue.svg)](pyproject.toml)

A Python pipeline for processing seismic/acoustic signals, for both active-source and passive acquisitions.

Raw waveforms go in; dispersion curves and inverted velocity models come out. Each processing step is one function's settings, chained into a `Pipeline` written and read as YAML.

## Features

- **Loading** — active/passive shot-gathers, generic streams, dispersion images/curves, velocity models, beamforming results.
- **Stream pre-processing** — detrending, padding, muting, flipping, time shifting (to a record's trigger, as its file says it), normalization, spectral whitening, apodization, IIR filtering, slicing into segments and keeping those whose f-k energy runs one way (`SelectionFK`); the surface waves' cone a mute keeps, from the traces' envelope peaks (`surface_wave_cone`), and the energy arriving faster than it (`fast_fraction`).
- **Correlation & stacking** — cross-correlation, active-shot correlation (each shot's gather on its true geometry), linear/root/phase-weighted stacking, a stack for each geometry (the records whose traces lie at the same distances from their sources).
- **Beamforming** — cross-beamforming.
- **Dispersion analysis** — phase-shift and FTAN dispersion imaging, images stacked (linearly, by root or by their ridges' entropy); curve picking within a box a mode (`PickBox`), inside a lasso (`PickLasso`) or automatically, mode after mode (`PickModes`), each pick with its uncertainty.
- **Seismic inversion** — Bayesian inversion (MCMC) of dispersion curves into 1D Vs profiles: Rayleigh or Love waves, phase or group velocities, any mode, each curve with its uncertainties (a curve without them is refused), each model's curves computed by surf96 (Herrmann's Computer Programs in Seismology). The number of layers is chosen by the data (reversible-jump MCMC with parallel tempering) or given (DREAM(ZS)); the picks' noise is estimated with the model. The samplers and their forward model run in sigpipe's compiled core, [`sigpipe-core`](core/README.md) (Rust), as does the phase shift's sum. See [References](#references).
- **Petrophysical inversion** — AI inversion of Rayleigh-wave dispersion curves to 1D soil models (via [`silex`](https://github.com/josecunhateixeira/silex)). A Silex model is one site's: every new site needs its own training and model, which gives its whole ground to the training (`Generation` has no site's defaults). A model is a folder of its network, card and vocabulary, and `check_silex_model` says what is missing or wrong in one. What a network takes and writes is stated once, in `sigpipe.objects.inversion.silex`, for silex's training and sigpipe's prediction: a generation's vocabulary, a soil column's sentence and back, a curve's velocities scaled by a card. A curve short of the model's band by a fifth of it at most, at either end, is extended to it, by how much its measures say; one further off, or too slow or too fast for the model, is refused (`range_gaps`).
- **Forward modeling** — a layered ground's surface waves: every mode's phase velocities of Rayleigh or Love waves, by surf96's period equations as disba solves them, and their group velocities, exact from each mode's energy integrals; Rayleigh waves' ellipticities, each mode's eigenfunctions, energy integrals and sensitivity kernels, and what a vertical force at the surface excites of each Rayleigh mode; soil models through their rock physics (van Genuchten's saturation, Hill's grains, Wood's pore fluid, Hertz-Mindlin's frame and Biot-Gassmann's velocities, on Carsel and Parrish's ten soil types or a soil's own properties); a column's curve by the `ModeCurve` step, a soil column's through `ElasticColumn`.
- **Synthetic records** — a ground's active shot gathers by the full wave field of SPECFEM2D's spectral elements, sigpipe's one waveform forward model, active shots only (axisymmetric or in plane strain, on the CPU or an NVIDIA GPU), the force the wavelet's causal half-integral (a band's, a Ricker, an Ormsby, a Klauder, a sinusoid or a user's file of two columns), the records downward positive; each shot and receiver on the surface or at its depth below it (a buried shot, a borehole), a receiver at the shot's point, where the waves are singular, left out of that shot's record. The ground is one column, a section's or a grid's columns, a section drawn by hand (`Drawing`: interfaces making its layers, the last one's half-space below them, and shapes over them hiding what they cover: outlines, circles, ellipses or rectangles; soils under a water table, over a grid's or a section's ground), its mesh following every boundary, or a profile's two columns and the change between them (`ProfileGround`); a profile adds its noises (white or band-limited noise, bursts and spikes, bad traces, trigger errors). `FullWaveShots` turns a profile's acquisitions into its records, and `model_profile` a whole profile from its description (a YAML file: the ground and its quality factor, receivers, shots, record, source, noise, SPECFEM2D's settings and a seed) into the records, what it drew and its runs' meshes, on the cores given (a run split over them with Open MPI; `check_profile` checks its meshes and says how long it takes, before modeling it), which `write_modeled_profile` writes as a profile sigpipe reads, with the description, the ground's and the wavelet's files and each run's mesh (a picture and Gmsh's file, `gmsh <file>` to look at it) beside it: a folder holding all that models the profile again. Each run's waves over its section, frame by frame, come with the profile where asked (`model_profile`'s `frame_count` and `on_waves`), or with one shot's run modeled alone (`shot_run_waves`); a shot's are its run's at its place and time (`shot_waves`). SPECFEM2D installs by one command ([Installation](#installation)). How the shots are modeled, a profile's file key by key, what each setting does and how they were validated: [docs/specfem2d.md](docs/specfem2d.md).
- **I/O & figures** — saving/loading for every data type above; their figures, `sigpipe.figures`, a module per domain: the `Plot` step draws records, spectra, an f-k selection, a beam, a dispersion image, curves, elastic and soil columns and an inversion's result, by their kind; a function each draws the others (sections and pseudo-sections along a profile, a run's mesh).
- **MASW on a profile** — a profile's records to its velocity section, in the same layers: profiles and windows, a profile's processing (the records' steps, a record's own where it has them, and each window's, saved as YAML), runs over a profile into folders (`run_profile`), picks, the inversion of each window and the sections of the profile, and the measures of their quality (a shot's first breaks by Maeda's AIC, its time from those nearest it). [PAC](https://github.com/JoseCunhaTeixeira/PAC) (the web application) and [PACo](https://github.com/JoseCunhaTeixeira/PACo) are built on it.
- **Configs** — a pipeline is a model: written to YAML and read back (`Pipeline.save`, `Pipeline.load`), each mistake in a file said on a line of its own.

## Project structure

```
src/sigpipe/
├── objects/       # The data, an object per concept, each a Model (its file JSON, or HDF5 for
│                  # large arrays, written whole or not at all), by domain
├── io/            # The world's formats read into objects: raw seismic files, a profile's
│                  # folder, text a person writes
├── algorithms/    # An object made of others, by domain, then by what is computed, a file per
│                  # method; forward/ and inversion/ mirror each other
├── figures/       # Each object's figure, a module per domain
├── pipelines/     # The algorithms as typed steps (steps/, a module per domain; Save, Plot),
│                  # chained in a Pipeline written and read as YAML
├── running/       # The way to run: a stop between tasks, threads and worker processes, staged
│                  # writes committed or undone, a cache, file locks
├── applications/  # The core's steps applied to one use, by code: profile/, a profile's runs and
│                  # its modeling
├── specfem2d.py   # python -m sigpipe.specfem2d: SPECFEM2D built (install) and found (check)
└── silex.py       # python -m sigpipe.silex: the Silex models sigpipe bundles, copied from silex's (bundle)

core/              # sigpipe-core, the compiled core (Rust): the surface waves' curves and
                   # eigenfunctions, the inversion's samplers, the phase shift's sum; its own
                   # package, prebuilt wheels
experiments/       # example.py, a worked example pipeline
run.py             # Runs experiments/example.py
```

Every layer is sorted by the same domains, the data a part works on, in import order:
acquisition, records, dispersion, beams, grounds, forward, inversion and measures. Each module's
docstring says what it holds and what to call in it, a package's what it is; each name has one
import path, its file's. The layers import one way, as `tests/test_homogeneity.py` checks:

- `objects` import objects; `io` and `figures` import objects; `running` imports the objects'
  base alone.
- `algorithms` import objects, `running` and the compiled core, and the algorithms of their own
  domain or of the domains before it.
- `pipelines` import objects, `running`, `algorithms` and `figures`.
- `applications` import the core and never one another; the core never imports them. An
  application computes nothing and draws nothing: `applications.profile` runs a profile's
  processing into a run's folder (`run_profile`), picks its windows and labels its modes, inverts
  them (`invert_window`, `invert_profile`), saves the profile's products (its sections and
  comparisons) and models a profile from its description (`model_profile`,
  `write_modeled_profile`), each by the core's algorithms and figures.

## Installation

Requires Python 3.14, [uv](https://docs.astral.sh/uv/) and Git:

```bash
git clone https://github.com/JoseCunhaTeixeira/sigpipe.git
cd sigpipe
uv sync --all-extras
```

`uv sync` installs sigpipe and its dev tools (pytest, ruff, pyright, pre-commit) in `.venv`, where `uv run <command>` runs a command. The extras are optional, each pulled in only where needed (importing `sigpipe.algorithms`/`sigpipe.pipelines` doesn't require any of them). `uv sync` installs exactly the extras it is given: name every one you want at once (`uv sync --extra silex --extra fullwave`), or take them all (`--all-extras`).

- `silex`: petrophysical inversion (`InversionSilex(model_folder=…)`, a site's model);
- `fullwave`: SPECFEM2D's meshes (Gmsh: the mesh that follows every boundary of a ground);
- `beamforming`: beamforming (`BeamformCross`).

torch, which `silex` and `beamforming` need, comes from PyTorch's CPU index on Linux, where PyPI's is the CUDA build (`[tool.uv.sources]` in `pyproject.toml`): the Silex model runs on the CPU. sigpipe chooses no device for it: a program sets `KERAS_TORCH_DEVICE` (`cpu`, `cuda`) before Silex is first imported, or keras takes a GPU torch finds.

The Silex model sigpipe bundles (the Grand Est model, `grand_est_15-50hz_193-415mps`) has its one home in [silex](https://github.com/josecunhateixeira/silex)'s `models/[202407170928]`: sigpipe's git holds no copy. Copy it once on a machine (CI does, checking silex out), into `~/.local/share/sigpipe/silex` or the folder `SIGPIPE_SILEX_MODELS` names: every copy of sigpipe there finds it, whatever installs it again (a virtual environment synced).

```bash
uv run python -m sigpipe.silex bundle ../silex   # the folder of a silex checkout
```

The tests that need it say so when it is missing.

SPECFEM2D, sigpipe's one waveform forward model, is built by sigpipe's command, its tested release v8.1.0 by default:

```bash
uv run python -m sigpipe.specfem2d install                      # built into ~/.local/share/sigpipe/specfem2d/8.1.0
uv run python -m sigpipe.specfem2d install --docker             # or as an image built here, sigpipe-specfem2d:8.1.0
uv run python -m sigpipe.specfem2d install --cuda               # for this machine's NVIDIA GPU (with --docker too)
uv run python -m sigpipe.specfem2d install --cuda cuda12        # for that generation of GPUs, asking for none (as a Docker build)
uv run python -m sigpipe.specfem2d install --folder ~/specfem2d  # into a folder of one's own (not with --docker)
uv run python -m sigpipe.specfem2d check                        # which SPECFEM2D sigpipe finds, where, CPU or GPU, MPI
```

sigpipe finds a folder of one's own where `SIGPIPE_SPECFEM2D` names its `bin` (`~/specfem2d/bin`), as the command says. Another release, untested, goes only into a folder of one's own (the install command's folder and images are v8.1.0's): `--version <tag or branch> --commit <its commit> --folder <folder>`, the build checking the release is at the commit.

The build needs git, make, gfortran and a C and a C++ compiler (and NVIDIA's CUDA toolkit for `--cuda`); it installs no system package and says how to get what it misses, on Linux, on macOS with Homebrew's gfortran and on Windows in WSL. Where Open MPI's Fortran compiler (`mpif90`) is found, SPECFEM2D is built with it and a run can share the cores it is given (Debian and Ubuntu: `sudo apt install libopenmpi-dev openmpi-bin`; Fedora: `sudo dnf install openmpi-devel`, then `module load mpi/openmpi`; Arch: `sudo pacman -S openmpi`; macOS: `brew install open-mpi`; the image holds it); without it, or where SPECFEM2D does not build with it, a run takes one core, and installing it then running the install again shares them. `check` says which. The build fixes SPECFEM2D's C-PML under attenuation, whose edges read relaxation rates it never set (its record says so, and `check` says where a build lacks the fix): a run of a build without it can stop at its start, often split over cores. A run split over cores that stops at its start twice is modeled on one process, warned with its log's last lines; one on one process that stops fails. On a GPU, SPECFEM2D v8.1.0 runs only plane-strain runs without C-PML (`Specfem2D(absorbing_boundary="stacey")` or `"none"`, free edges); the others, the default C-PML's too, run on the CPU. sigpipe looks for SPECFEM2D in the folder `SIGPIPE_SPECFEM2D` names (a build of one's own, another release warned as untested), then the install command's folder, the PATH and the image. It keeps the runs in `~/.cache/sigpipe/specfem2d` (or `SIGPIPE_SPECFEM2D_CACHE`), each read again rather than run twice; the tests that need SPECFEM2D skip without it.

`sigpipe-core`, sigpipe's compiled core, comes as prebuilt wheels (CPython 3.14 on Linux x86_64 and aarch64, Windows x64, macOS) from its index, which `pyproject.toml` names: no Rust toolchain needed, for sigpipe as for PAC, PACo and silex, which install it through sigpipe. Elsewhere it builds from source with Rust ([rustup.rs](https://rustup.rs)). How it is released: [core/README.md](core/README.md).

## Usage

A pipeline is a list of steps, each one function's settings, named as it in CamelCase; run on a list of objects, written and read as YAML:

```python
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
    DetrendLinear,
    FilterIIR,
    NormalizeOnebit,
    SliceSegments,
    StackPhaseWeighted,
    WhitenOnebitApodized,
)

# The profile's 7 receivers, 1 m apart; a passive record's source stands at the first.
receivers = tuple(Coordinate(x_m=x, y_m=0, z_m=0) for x in range(7))
acquisition = LinearAcquisition(source=receivers[0], receivers=receivers)
file_paths = sorted(Path("records").glob("*.mseed"))  # its records, in any format ObsPy reads
saving_folder = Path("results")

pipeline = Pipeline(
    steps=(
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
        DispersionPhaseShift(
            wave_type="rayleigh",
            min_frequency_hz=0,
            max_frequency_hz=2_000_000,
            min_velocity_m_per_s=1,
            max_velocity_m_per_s=7_000,
        ),
        PickBox(boxes=[Box(mode=0, min_frequency_hz=20_000, max_frequency_hz=200_000)]),
        Plot(),
        Save(),
    )
)

streams = read_streams(file_paths, [acquisition] * len(file_paths), by_offset=True)
pipeline.run(streams, saving_folder)  # Plot and Save write into saving_folder
pipeline.save(saving_folder / "pipeline.yaml")  # read back by Pipeline.load
```

See [experiments/example.py](experiments/example.py) for a complete worked example.

### One pattern: a function and its step

Every processing step follows the same pattern, so that a new method is a function and its step:

1. **An algorithm** is a plain function of one data object and keyword parameters, e.g. `mute(stream, *, min_time_s, max_time_s, min_velocity_m_per_s, max_velocity_m_per_s, pulse_duration_s, taper_sample_count)`.
2. **A step** is a model of that function's settings, named as it in CamelCase (`sigpipe.pipelines.steps`), each field one of its parameters with the same default, its bounds and unit: `Mute(min_velocity_m_per_s=80, max_velocity_m_per_s=1_500, taper_sample_count=50)`. Called on one object it is its function (`Mute(...)(stream)`); in a pipeline it runs on each. A value the data give (a filter's top at 0.95 of the Nyquist frequency, a mute's pulse of one sample) is left to None and computed when the step runs.
3. **A pipeline** is a list of steps, one union tagged by each step's name (`step: Mute`), written and read as YAML: a form validates the same fields, with the same names, that the functions take, and a misspelled step or setting is refused with the name it likely means. Run, it refuses, before a step runs, an object the step does not take (its `TAKES`) and a file another step already wrote.
4. **An algorithm with many or nested parameters** takes them as objects: the tracking picker its `Picking` (from `sigpipe.objects.dispersion.picking`), the MCMC inversion its prior (`FreeLayers`, the layers the data choose, or `FixedLayers`, those given, each a `LayerPrior`, both with the Vs drop allowed and the Vp/Vs ratio) and its chains' effort (`Sampling`), from `sigpipe.objects.inversion.inversion`. The step holds the same objects: `InversionMCMC(prior=FreeLayers(max_layer_count=6), sampling=Sampling(iteration_count=50_000))`, and a form sends the same fields as JSON.

Data (streams, dispersion images, curves, models), parameters, settings, steps and records written to disk are all models on one base, `sigpipe.objects.model.Model` (frozen pydantic models).

To add a method, for instance a CNN dispersion picker: write `pick_cnn(image, *, model_path, ...) -> DispersionCurves | None` (the curves it picks) in a module of its own, `algorithms/dispersion/picking/cnn.py`, and its step `PickCNN(model_path=...)` in `pipelines/steps/dispersion.py` (an `EachStep[DispersionImage, DispersionCurves | None]`, which says what it takes), added to sigpipe's steps (`SigpipeStep`, in `pipelines/pipeline.py`): it runs in any pipeline. A step whose function runs long tasks takes its workers, progress and stop as its caller set them (`sigpipe.running.tasks.running`), no field of its own. Outside sigpipe, a step of a lab's own (a `Step` whose `step` field is a literal of its name) runs in the lab's pipelines, `Pipeline[SigpipeStep | PickCNN]`, read and written as sigpipe's.

A program's own object is a `Model` as sigpipe's are: `HDF5 = True` (a class variable) for one of large arrays, written as HDF5 rather than JSON. `Save` writes it as any object, and `Plot` draws it once its figure is registered: `figure.register(MyObject, plot_my_object)` (`sigpipe.pipelines.steps.files.figure`; the function takes the object and returns a matplotlib `Figure`).

## MASW on a profile

A profile's records to its velocity section, the way PAC processes them. A **profile** is a folder of records with a `receiver_positions.yaml` (each trace's receiver, in the records' trace order, in any order of x: `read_profile` sorts the receivers by x and keeps each one's trace, `Profile.trace_indices`, `read_stream` puts a record's traces in that order, and `read_record` reads a record as the profile does) and, for shots, a `source_positions.yaml`. A **run** writes `<processing folder>/<profile>/<run_id>/`: its manifest (`run.json`), each record's folder under `records/` and one `xmid_<x>/` folder per window. Its manifest grows with it, written as it starts, once its records are done and as each window finishes; how it ended (completed, stopped or failed, with its error) is None until it ends. While it runs, its runner holds its lock (`being_computed` says so); `list_runs` lists every run, one whose process was killed with the windows it finished.

```python
from pathlib import Path

from sigpipe.algorithms.dispersion.picking.tracking.modes import pick_modes
from sigpipe.applications.profile.folder import find_run, load_image
from sigpipe.applications.profile.inversion import invert_profile
from sigpipe.applications.profile.picking import save_pick
from sigpipe.applications.profile.processing import ProfileProcessing
from sigpipe.applications.profile.products import save_profile_figures, save_profile_products
from sigpipe.applications.profile.runner import run_profile
from sigpipe.io.profile_folder import read_profile
from sigpipe.objects.acquisition.window import Windowing
from sigpipe.objects.dispersion.picking import Picking
from sigpipe.objects.inversion.inversion import FreeLayers, Sampling

records_folder = Path("data/records")
processing_folder = Path("data/processing")

if __name__ == "__main__":  # the run's worker processes need this guard
    # Process a profile by a processing written as YAML, in windows of its own.
    processing = ProfileProcessing.load(Path("active.yaml")).replace(
        windowing=Windowing(receiver_count=24, receiver_step=12)
    )
    folder = records_folder / "active_p1"
    profile = read_profile(folder)  # named by its folder
    manifest = run_profile(processing, profile, folder, processing_folder / profile.name, workers=4)
    run_folder = find_run(manifest.run_id, processing_folder)

    picked = []
    for window in manifest.windows:
        if window.status == "succeeded":
            image = load_image(run_folder / window.folder)
            curves = pick_modes(image, Picking())  # the automatic picker: its modes' curves
            if curves is not None and curves.curves[0].mode == 0:  # from mode 0 up
                save_pick(run_folder / window.folder, image, curves.curves[0])
                picked.append(window.folder)
    invert_profile(run_folder, picked, FreeLayers(), Sampling(), modes=(0,), workers=4)
    # Its sections, pseudo-sections and comparisons, and their figures.
    save_profile_figures(run_folder, save_profile_products(run_folder))
```

## Development

The installation above brings the dev tools (pytest, ruff, pyright, pre-commit):

```bash
uv run pytest                                     # the tests
uv run ruff check && uv run ruff format --check   # lint and format
uv run pyright                                    # types: src, tests, experiments, run.py and core/scripts
uv run pre-commit install                         # ruff, pyright and hygiene checks on every commit
```

CI runs the lint, format, types and test checks on every push and pull request ([ci.yml](.github/workflows/ci.yml)), on this checkout's core, built there, with the Silex models copied in from silex. `tests/test_docs.py` runs this README's Python blocks and the SPECFEM2D guide's profile.

Working on the core takes Rust: `uv pip install ./core` puts this checkout's over the released one, and `uv run --no-sync pytest` keeps it (a plain `uv run`, the commit hook's pyright too, puts the released one back). Its wheels are built and published by [core-wheels.yml](.github/workflows/core-wheels.yml) on a tag `core-v<version>` ([core/README.md](core/README.md)).

## References

The seismic inversion's samplers (`sigpipe/algorithms/inversion/dispersion/seismic/`):

- **DREAM(ZS)**, the layers given (`dream.py`):
  - ter Braak, C. J. F., & Vrugt, J. A. (2008). Differential Evolution Markov Chain with snooker updater and fewer chains. *Statistics and Computing*, 18(4), 435–446. https://doi.org/10.1007/s11222-008-9104-9
  - Vrugt, J. A., ter Braak, C. J. F., Diks, C. G. H., Robinson, B. A., Hyman, J. M., & Higdon, D. (2009). Accelerating Markov chain Monte Carlo simulation by differential evolution with self-adaptive randomized subspace sampling. *International Journal of Nonlinear Sciences and Numerical Simulation*, 10(3), 273–290. https://doi.org/10.1515/IJNSNS.2009.10.3.273
  - Vrugt, J. A. (2016). Markov chain Monte Carlo simulation using the DREAM software package: Theory, concepts, and MATLAB implementation. *Environmental Modelling & Software*, 75, 273–316. https://doi.org/10.1016/j.envsoft.2015.08.013
- **Reversible-jump MCMC with parallel tempering**, the layers chosen by the data (`transdimensional.py`):
  - Green, P. J. (1995). Reversible jump Markov chain Monte Carlo computation and Bayesian model determination. *Biometrika*, 82(4), 711–732. https://doi.org/10.1093/biomet/82.4.711
  - Bodin, T., Sambridge, M., Tkalčić, H., Arroucau, P., Gallagher, K., & Rawlinson, N. (2012). Transdimensional inversion of receiver functions and surface wave dispersion. *Journal of Geophysical Research: Solid Earth*, 117, B02301. https://doi.org/10.1029/2011JB008560 (also the noise level sampled with the model: hierarchical Bayes)
  - Earl, D. J., & Deem, M. W. (2005). Parallel tempering: Theory, applications, and new perspectives. *Physical Chemistry Chemical Physics*, 7(23), 3910–3916. https://doi.org/10.1039/B509983H

Their forward model, the curves of layered models (`core/src/surf96.rs`):

- Herrmann, R. B. (2013). Computer programs in seismology: An evolving tool for instruction and research. *Seismological Research Letters*, 84(6), 1081–1088. https://doi.org/10.1785/0220110096 (surf96)
- Dunkin, J. W. (1965). Computation of modal solutions in layered, elastic media at high frequencies. *Bulletin of the Seismological Society of America*, 55(2), 335–358. https://doi.org/10.1785/BSSA0550020335 (the Rayleigh waves' compound matrices)
- Dowell, M., & Jarratt, P. (1971). A modified regula falsi method for computing the root of an equation. *BIT Numerical Mathematics*, 11(2), 168–174. https://doi.org/10.1007/BF01934364 (the Illinois method, which refines the roots)

The forward models (`sigpipe/algorithms/forward/`):

- Aki, K., & Richards, P. G. (2002). *Quantitative Seismology* (2nd ed.). University Science Books. (§7.4: the modes' energy integrals, the group velocities they give, what a point force excites of each mode)
- Komatitsch, D., & Vilotte, J.-P. (1998). The spectral element method: An efficient tool to simulate the seismic response of 2D and 3D geological structures. *Bulletin of the Seismological Society of America*, 88(2), 368–392. https://doi.org/10.1785/BSSA0880020368 (SPECFEM2D's method; its code: https://github.com/SPECFEM/specfem2d)

## License

[MIT](LICENSE); in `sigpipe-core`, the surf96 forward model (`core/src/surf96.rs`) is under the [BSD 3-Clause License](core/LICENSE-BSD-3-Clause) of the code it derives from. SPECFEM2D, which sigpipe builds and runs for its full-wave records, is under the GPL-3.0: sigpipe holds none of its source.
