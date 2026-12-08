# sigpipe - Signal processing pipeline

[![CI](https://github.com/JoseCunhaTeixeira/sigpipe/actions/workflows/ci.yml/badge.svg)](https://github.com/JoseCunhaTeixeira/sigpipe/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.14+](https://img.shields.io/badge/python-3.14%2B-blue.svg)](pyproject.toml)

A Python pipeline for processing seismic/acoustic signals, for both active-source and passive acquisitions.

Raw waveforms go in; dispersion curves and inverted velocity models come out. Each processing step is one function's settings, chained into a `Pipeline` written and read as YAML.

## Features

- **Loading** — active/passive shot-gathers, generic streams, dispersion images/curves, velocity models, beamforming results.
- **Stream pre-processing** — detrending, padding, muting, flipping, time shifting (a trigger's delay), normalization, spectral whitening, apodization, IIR filtering, slicing.
- **Correlation & stacking** — cross-correlation, active-shot correlation, linear/root/phase-weighted stacking.
- **Beamforming** — cross-beamforming and f-k based receiver selection.
- **Dispersion analysis** — phase-shift and FTAN dispersion imaging; curve picking within bounds (`PickBox`), inside a hand-drawn polygon (`PickLasso`) or automatically, mode after mode (`PickModes`).
- **Seismic inversion** — Bayesian inversion (MCMC) of Rayleigh-wave dispersion curves into 1D Vs profiles, each model's curve computed by surf96 (Herrmann's Computer Programs in Seismology). The number of layers is chosen by the data (reversible-jump MCMC with parallel tempering) or given (DREAM(ZS)); the picks' noise is estimated with the model. The samplers and their forward model run in sigpipe's compiled core, [`sigpipe-core`](core/README.md) (Rust), as does the phase shift's sum. See [References](#references).
- **Petrophysical inversion** — AI inversion of Rayleigh-wave dispersion curves to 1D soil models (via [`silex`](https://github.com/josecunhateixeira/silex)). A Silex model is one site's: every new site needs its own training and model.
- **Forward modeling** — a layered ground's surface waves as disba computes them: every mode's phase or group velocities of Rayleigh or Love waves, Rayleigh waves' ellipticities, each mode's eigenfunctions, energy integrals and sensitivity kernels, and what a vertical force at the surface excites of each Rayleigh mode; soil models through their rock physics (van Genuchten's saturation, Hill's grains, Wood's pore fluid, Hertz-Mindlin's frame and Biot-Gassmann's velocities, on Carsel and Parrish's ten soil types or a soil's own properties); a column's curve by the `ModeCurve` step, a soil column's through `ElasticColumn`.
- **Synthetic records** — a ground's shot gathers and passive records, each with its truth, by two methods: the modal model (fast: the surface waves summed mode by mode, each mode as a vertical force at the surface excites it, under one constant Q, the body waves and the air wave at their arrival times; a noise field's and a passing vehicle's passive records) and the full wave field of SPECFEM2D's spectral elements (axisymmetric or in plane strain, on the CPU or an NVIDIA GPU), the same force in both, the records downward positive. The ground is one column, a section's or a grid's columns, or a line's two columns and the change between them (`LineGround`), drawn at random by family for synthetic lines; a line adds its noises (white or band-limited noise, bursts, traffic, bad traces). `ModalShots`, `FullWaveShots` and `ModalPassiveRecords` turn a line's acquisitions into its records. SPECFEM2D installs by one command ([Installation](#installation)).
- **I/O & figures** — saving/loading for every data type above; their figures, `sigpipe.pipelines.figures` (`figure` draws any of them by its kind, as the `Plot` step does), plus section views across multiple acquisitions.
- **MASW on a line** — a line's records to its velocity section, in the same layers: profiles and windows, a line's processing (each record's steps and each window's, sigpipe's presets saved as YAML, one a mode), runs over a line into folders (`run_line`), picks, the inversion of each window and the sections of the line, and the measures of their quality. [PAC](https://github.com/JoseCunhaTeixeira/PAC) (the web application) and [PACo](https://github.com/JoseCunhaTeixeira/PACo) are built on it.
- **Configs** — a pipeline is a model: written to YAML and read back (`Pipeline.save`, `Pipeline.load`), each mistake in a file said on a line of its own.

## Project structure

```
src/sigpipe/
├── objects/       # The objects, each a Model (its file JSON, or HDF5 for large arrays, written
│                  # whole or not at all): Coordinate; the acquisitions (Acquisition,
│                  # PlanarAcquisition, LinearAcquisition); the seismic ground (Elastic,
│                  # VelocityModel, VelocitySection, VelocityGrid) and a line's (Ground,
│                  # LineGround, Variation, LateralChange); the soil ground (Soil, PetroModel,
│                  # PetroSection, PetroGrid) and its rock physics (RockPhysics,
│                  # RockPhysicsProfile); dispersion (DispersionImage, WaveType, VelocityType,
│                  # DispersionCurve, DispersionCurves, Eigenfunctions, EnergyIntegrals,
│                  # DispersionSection, PseudoSection); signals (Stream, Arrival, Beam) and sources
│                  # (BandWavelet, Ricker, Ormsby, Klauder, SampledWavelet); a line (Profile,
│                  # Record) and the folder of its files (read_profile); the raw seismic files read
│                  # into streams (read_streams); windows (Windowing, Window, Exclusions); modeling
│                  # (ShotContent, ModeExcitation, ShotTruth, PassiveField, Specfem2D); the seismic
│                  # inversion (LayerPrior, FreeLayers, FixedLayers, Sampling, KeptModels,
│                  # InversionResult, Chains); Silex (Generation, SilexCard, Vocabulary); a run's
│                  # line products (LineProduct, InversionSection...); the pickers' settings
│                  # (Picking, LineRules); a unit's report (Measure, SignalReport, ImageReport,
│                  # CurveReport, ModelReport, SoilReport, saved beside its unit: report_path,
│                  # reported) and the limits its measures are judged against (SignalLimits,
│                  # ImageLimits, PickLimits, CurveLimits, ModelLimits, SoilLimits); validation
│                  # errors explained to whoever wrote the values (explaining)
├── algorithms/    # Pure algorithm implementations by what they compute, then by method (a
│                  # family of one method a file, of several a folder of a file each):
│                  # processing/ (what is done to a line's records, the noises they get),
│                  # imaging/ (their images), picking/ (curves and arrivals: a box, a lasso,
│                  # the line's modes, the tracker), inversion/ (seismic/, an elastic column
│                  # sampled; petro/, a soil column by Silex), measures/ (a file by what is
│                  # measured: signal, traces, image, pick, curve, model, soil), forward/
│                  # (the forward models by kind: dispersion, rock physics, the ground
│                  # families; waveform/, a ground's records: modal/, fullwave/), the
│                  # windows of a line; sections/ (a line's models as a section and its
│                  # grid, smoothed along the line or not); resolution.py, what an
│                  # acquisition resolves; tasks.py, a stop requested and tasks run in
│                  # threads
├── pipelines/     # A step per algorithm (steps/: its function's settings, named as it in
│                  # CamelCase; the modelling steps and noises of synthetic lines; Save, Plot),
│                  # chained in a Pipeline written and read as YAML; presets/, a line's
│                  # processing a mode; line/, a line run into a folder: its processing
│                  # checked, its records and windows in worker processes, cached, stoppable,
│                  # measured; its windows inverted, its products; figures/, every figure of
│                  # sigpipe, a module a kind of object, `figure` drawing any by its kind
├── dataio/        # What reads and writes a run's folder: a run found by its ID, a window's
│                  # picks and inversions, the line's sections
└── specfem2d.py   # python -m sigpipe.specfem2d: SPECFEM2D built (install) and found (check)

core/              # sigpipe-core, the compiled core (Rust): the inversion's forward model and
                   # samplers, the phase shift's sum; its own package, prebuilt wheels
experiments/       # example.py, a worked example pipeline
run.py             # Runs experiments/example.py
```

## Installation

Requires Python 3.14+. Dependencies are managed with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

Optional extras, each pulled in only where needed (importing `sigpipe.algorithms`/`sigpipe.pipelines` doesn't require any of them):

```bash
uv sync --extra silex        # petrophysical inversion (InversionSilex(model_dir=…), a site's model)
uv sync --extra beamforming  # beamforming (BeamformCross)
```

SPECFEM2D, for the full-wave records only (the modal ones need nothing more), is built by sigpipe's command, its tested release v8.1.0 alone:

```bash
python -m sigpipe.specfem2d install           # built into ~/.local/share/sigpipe/specfem2d/8.1.0
python -m sigpipe.specfem2d install --docker  # or as an image built here, sigpipe-specfem2d:8.1.0
python -m sigpipe.specfem2d install --cuda    # for this machine's NVIDIA GPU (with --docker too)
python -m sigpipe.specfem2d check             # which SPECFEM2D sigpipe finds, where, CPU or GPU
```

The build needs git, make, gfortran and a C and a C++ compiler (and NVIDIA's CUDA toolkit for `--cuda`); it installs no system package and says how to get what it misses, on Linux, on macOS with Homebrew's gfortran and on Windows in WSL. On a GPU, SPECFEM2D v8.1.0 runs only plane-strain runs with Stacey's boundaries (`Specfem2D(absorbing_boundary="stacey")`); the others, the default C-PML's too, run on the CPU. sigpipe looks for SPECFEM2D in the folder `SIGPIPE_SPECFEM2D` names (a build of one's own, another release warned as untested), then the install command's folder, the PATH and the image. It keeps the runs in `~/.cache/sigpipe/specfem2d` (or `SIGPIPE_SPECFEM2D_CACHE`), each read again rather than run twice; the tests that need SPECFEM2D skip without it.

`sigpipe-core`, sigpipe's compiled core, comes as prebuilt wheels (CPython 3.14 on Linux x86_64 and aarch64, Windows x64, macOS) from its index, which `pyproject.toml` names: no Rust toolchain needed, for sigpipe as for PAC and PACo, which install it through sigpipe. Elsewhere it builds from source with Rust ([rustup.rs](https://rustup.rs)). How it is released: [core/README.md](core/README.md).

## Usage

A pipeline is a list of steps, each one function's settings, named as it in CamelCase; run on a list of objects, written and read as YAML:

```python
from pathlib import Path

from sigpipe.objects.seismic_files import read_streams
from sigpipe.pipelines.pipeline import Pipeline
from sigpipe.pipelines.steps.files import Plot, Save
from sigpipe.pipelines.steps.imaging import DispersionPhaseShift
from sigpipe.pipelines.steps.picking import PickBox
from sigpipe.pipelines.steps.processing import (
    ApodizeHanning,
    CorrelateCross,
    DetrendLinear,
    FilterIIR,
    NormalizeOnebit,
    SliceSegments,
    StackPhaseWeighted,
    WhitenOnebitApodized,
)

pipeline = Pipeline(
    steps=(
        DetrendLinear(),
        FilterIIR(min_frequency=10_000, max_frequency=20_000, order=4),
        SliceSegments(segment_duration=0.002, segment_step=0.002),
        WhitenOnebitApodized(min_frequency=10_000, max_frequency=20_000, taper_bandwidth=1_000),
        NormalizeOnebit(),
        ApodizeHanning(taper_fraction=0.1),
        CorrelateCross(virtual_source_index=0),
        StackPhaseWeighted(coherence_power=2),
        DispersionPhaseShift(
            wave_type="rayleigh",
            min_frequency=0,
            max_frequency=2_000_000,
            min_velocity=1,
            max_velocity=7_000,
        ),
        PickBox(modes=[0], min_frequencies=[20_000], max_frequencies=[200_000]),
        Plot(),
        Save(),
    )
)

streams = read_streams(file_paths, [acquisition] * len(file_paths), by_offset=True)
pipeline.run(streams, saving_dir)  # Plot and Save write into saving_dir
pipeline.save(saving_dir / "pipeline.yaml")  # read back by Pipeline.load
```

See [experiments/example.py](experiments/example.py) for a complete worked example.

### One pattern: a function and its step

Every processing step follows the same pattern, so that a new method is a function and its step:

1. **An algorithm** is a plain function of one data object and keyword parameters, e.g. `mute(stream, *, min_time, max_time, min_velocity, max_velocity, pulse_duration, taper_sample_count)`.
2. **A step** is a model of that function's settings, named as it in CamelCase (`sigpipe.pipelines.steps`), each field one of its parameters with the same default, its bounds and unit: `Mute(min_velocity=80, max_velocity=1_500, taper_sample_count=50)`. Called on one object it is its function (`Mute(...)(stream)`); in a pipeline it runs on each. A value the data give (a filter's top at 0.95 of the Nyquist frequency, a mute's pulse of one sample) is left to None and computed when the step runs.
3. **A pipeline** is a list of steps, one union tagged by each step's name (`step: Mute`), written and read as YAML: a form validates the same fields, with the same names, that the functions take, and a misspelled step or setting is refused with the name it likely means.
4. **An algorithm with many or nested parameters** takes them as objects: the tracking picker its `Picking` (from `sigpipe.objects.picking`), the MCMC inversion its prior (`FreeLayers`, the layers the data choose, or `FixedLayers`, those given, each a `LayerPrior`, both with the Vs drop allowed and the Vp/Vs ratio) and its chains' effort (`Sampling`), from `sigpipe.objects.inversion`. The step holds the same objects: `InversionMCMC(prior=FreeLayers(max_layer_count=6), sampling=Sampling(iteration_count=50_000))`, and a form sends the same fields as JSON.

Data (streams, dispersion images, curves, models), parameters, settings, steps and records written to disk are all models on one base, `sigpipe.objects.model.Model` (frozen pydantic models).

To add a method, for instance a CNN dispersion picker: write `pick_cnn(image, *, model_path, ...) -> DispersionCurves | None` (the curves it picks) in a module of its own, `algorithms/picking/cnn.py`, and its step `PickCNN(model_path=...)` in `pipelines/steps/picking.py`, added to the pipeline's union: it runs in any pipeline.

## MASW on a line

A line's records to its velocity section, the way PAC processes them. A **profile** is a folder of records with a `receiver_positions.yaml` and, for shots, a `source_positions.yaml`; a **run** writes `<output>/<profile>/<run_id>/`, one `xmid_<x>/` folder per window.

```python
from pathlib import Path

from sigpipe.algorithms.picking.tracking.modes import pick_modes
from sigpipe.dataio.dispersion.picks import save_pick
from sigpipe.dataio.inversion.line import save_section
from sigpipe.dataio.inversion.window import invert_window
from sigpipe.dataio.run import find_run, load_image
from sigpipe.objects.inversion import FreeLayers, Sampling
from sigpipe.objects.picking import Picking
from sigpipe.objects.profile import ProcessingMode
from sigpipe.objects.profile_folder import read_profile
from sigpipe.objects.window import Windowing
from sigpipe.pipelines.line.processing import preset
from sigpipe.pipelines.line.runner import run_line

input_folder, output_folder = Path("data/input"), Path("data/output")

if __name__ == "__main__":  # the run's worker processes need this guard
    # Process a profile in one of its modes, from its preset, in windows of its own.
    processing = preset(ProcessingMode.ACTIVE).replace(windowing=Windowing(length=24, step=12))
    folder = input_folder / "active_p1"
    profile = read_profile(folder)  # named by its folder
    runs = output_folder / profile.name
    manifest = run_line(processing, profile, folder, runs, workers=4)
    run_folder = find_run(manifest.run_id, output_folder)

    units = [window.folder for window in manifest.windows if window.status == "succeeded"]
    for unit in units:
        image = load_image(run_folder / unit)
        picked = pick_modes(image, Picking())  # the automatic picker: its modes' curves
        if picked is not None and picked.curves[0].mode == 0:  # from mode 0 up
            save_pick(run_folder / unit, image, picked.curves[0])  # in the run's layout
            invert_window(run_folder / unit, FreeLayers(), Sampling(), modes=(0,))  # the form's defaults

    save_section(run_folder, units)  # the smooth median's Vs(x, z)
```

Each part sits in its layer:

- `objects`: a profile and its records (`profile`), each record named by its file in the profile's folder, which `read_profile` reads (`profile_folder`: `profile_names` lists an input folder's); the raw seismic files read into streams (`seismic_files`: `read_streams`, `read_seismic_header`, gero's `read_gero_passive` and `read_gero_active`); a unit's report beside it (`report`: `report_path`, `reported`); a window's chains (`chains`); the line's products, each saved at the run's root (`products`: `LineProduct`, the sections and comparisons).
- `algorithms`: `windowing`, the windows along a line (`build_windows`) and the records and traces a run leaves out; `picking`, the pickers (`box`, `lasso`, the line's modes labelled together: `line`, the ridge tracker: `tracking`) and what they share (`peaks`), their settings in `objects.picking`; `resolution`, what an acquisition resolves (its wavelengths, its phase-shift images' noise floor, a perfect plane wave's columns); `sections`, a line's models as a section on a grid, smoothed along the line or not (`smoothing`, `velocity`, `petro`, and `comparison`, the picked curves against a model's); `measures`, a file by what is measured (a record's signal and its traces, a dispersion image, mode 0's curve on its image, a picked curve, an inverted model, a soil column), each measure judged against its limit (`objects.limits`) and gathered in the unit's report (`objects.report`); `forward`, the forward models (`dispersion`, a layered ground's curves of every mode, Rayleigh or Love waves, phase or group velocities, its ellipticities, eigenfunctions, energy integrals and sensitivity kernels, and what a vertical force at the surface excites of each Rayleigh mode; `rock_physics`, a soil column's rock physics, its elastic column and that column's curve; `families`, grounds drawn at random for synthetic lines; `waveform`, a ground's records by method: `modal`, its shots (`modal_shot`) and passive records (`passive_record`, `vehicle_record`), and `fullwave`, SPECFEM2D's shots (`synthesize_shots`), its meshes, runs, programs and build); `processing.noises`, the noises a line's records get; `inversion`, the inversions (a ground from its curves: `seismic`, its samplers, their prior and sampling objects in `objects.inversion`, and what its chains sampled, `chains`; `petro`, Silex, what its model was trained on and the words it writes in `objects.silex`); what a window's models say is measured with the rest, in `measures.model`.
- `pipelines`: a step per algorithm, its function's settings and named as it in CamelCase (`pipelines.steps`: `processing`, `imaging`, `picking`, `forward`, `inversion`; `modeling`, a line's acquisitions to its records, `ModalShots`, `FullWaveShots`, `ModalPassiveRecords`; `noises`, what a line adds to them, `WhiteNoise`, `Bursts`, `Traffic`, `BadTraces`, each part drawing from a stream of its own, `seeds`; `files`, `Save` and `Plot`), chained in a `Pipeline` written and read as YAML (`pipelines.pipeline`); `presets`, sigpipe's line processings, a YAML file a mode (`preset`); `line`, a line's work: its processing (`processing`: `LineProcessing`, its mode, its windows, each record's steps and each window's; `check_line`, the rules it must meet on a profile, every problem said), the line run into a run folder (`runner`: `run_line`, each record's steps then each window's in worker processes, a failing record or window kept with its error, stoppable), the run's manifest (`manifest`: `RunManifest`) and folder (`folder`), each unit measured as it is made (`measuring`), the images' cache (`caching`), work in parts on one pool of workers (`scheduling`: a line's windows' chains, each on whichever worker is free), stopping between items (`stopping`), the line's products (`products`) and its petrophysical inversion (`petro`); `figures`, every figure of sigpipe, a module a kind of object (`stream`, `spectra`, `selection`, `beam`, `dispersion`, `velocity`, `petro`, `inversion`, `sections`, and `style`, what they share), `figure` drawing any object by its kind (what `Plot` calls).
- `dataio`: what reads and writes a run's folder, until it moves into `pipelines/line`: a run's folder (`run`: `find_run(run_id, output_folder)`, `load_image`, each window's history, the curves' origin, locks and atomic writes); a window's curves (`dispersion.picks`) and the line's modes (`dispersion.modes`); a window's inversion and its files (`inversion.window`: `invert_window`, or `window_parts`, then `finish_window` on the chains' outputs, for a caller that runs the chains itself), their measures (`inversion.measuring`) and the line's sections, read from the windows' files and drawn (`inversion.line`); the same for the petrophysical inversion (`petro_model.window`, `.measuring`, `.line`: a Silex model predicts the soils, their N values and the water table from the fundamental mode; sigpipe's rock physics (`algorithms/forward/rock_physics.py`) gives Vs and the shear modulus with depth; the model needs the `silex` extra, the bundled models' catalog (`algorithms/inversion/petro/catalog.py`) and the rock physics none).

## Development

```bash
uv sync                     # the project and its dev tools (pytest, ruff, pre-commit)
uv run pytest               # the tests
uv run pre-commit install   # ruff and hygiene checks on every commit
```

CI runs the lint, format and test checks on every push and pull request to `main` ([ci.yml](.github/workflows/ci.yml)), on this checkout's core, built there.

Working on the core takes Rust: `uv pip install ./core` puts this checkout's over the released one, and `uv run --no-sync pytest` keeps it (a plain `uv run` puts the released one back). Its wheels are built and published by [core-wheels.yml](.github/workflows/core-wheels.yml) on a tag `core-v<version>` ([core/README.md](core/README.md)).

## References

The seismic inversion's samplers (`sigpipe/algorithms/inversion/seismic/`):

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

The records' forward models (`sigpipe/algorithms/forward/waveform/`):

- Aki, K., & Richards, P. G. (2002). *Quantitative Seismology* (2nd ed.). University Science Books. (§7.4: the modes' energy integrals, what a point force excites of each mode, the modes' Green's function)
- Kjartansson, E. (1979). Constant Q-wave propagation and attenuation. *Journal of Geophysical Research*, 84(B9), 4737–4748. https://doi.org/10.1029/JB084iB09p04737 (the modal model's constant Q)
- Komatitsch, D., & Vilotte, J.-P. (1998). The spectral element method: An efficient tool to simulate the seismic response of 2D and 3D geological structures. *Bulletin of the Seismological Society of America*, 88(2), 368–392. https://doi.org/10.1785/BSSA0880020368 (SPECFEM2D's method; its code: https://github.com/SPECFEM/specfem2d)

## License

[MIT](LICENSE); in `sigpipe-core`, the surf96 forward model (`core/src/surf96.rs`) is under the [BSD 3-Clause License](core/LICENSE-BSD-3-Clause) of the code it derives from. SPECFEM2D, which sigpipe builds and runs for its full-wave records, is under the GPL-3.0: sigpipe holds none of its source.
