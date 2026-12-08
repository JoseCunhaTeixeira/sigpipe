# sigpipe, the SDK: its objects, algorithms and transformers, and the repos around it

Replaces `2026-12-05-everything-on-sigpipe-design.md` and its plan 3, which moved the repos' own shapes into sigpipe and kept their files' forms alive with adapters.

## Why

The user, 2026-12-05 (typos fixed):

- "think about every object seismic processing, inversion, signal, petro uses and voila you got sigpipe, then you add the algorithms that serve to convert objects to others with physics and then transformers to write easy pipelines, that is all. pac then is the gui, synthlines the modeling tool, silex the training tool for petro inversion, paco the agent interfaced also on pac"
- "do not try to glue the repos to sigpipe, go from sigpipe, a simple straightforward repo with very clear objects and then build repos around it using its objects"
- "make a unified way to do everything. no text way to describe the layers for gpdc (gpdc is not even used anymore anyway)"
- "synthlines is actually another 2 forward models (elastic -> signals) other than surf96 in core for seismic (elastic -> disp) and santiludo (soil -> elastic -> disp with surf96) for petrophysics. maybe it should go to sigpipe, and keep only the gui like pac is the gui for masw"; asked whether the training should go too: "this i think may be bad?". My answer: the forward models go (they convert objects with physics; SPECFEM2D stays an outside program sigpipe calls), the training stays in silex (an experiment with TensorFlow and GPUs, not a conversion; sigpipe holds what it uses and produces).

Earlier and still binding: petro and seismic separate and symmetric, a soil column converted to an elastic one; no workflow or agent in sigpipe; one kind of data class; minimal, plain code; santiludo gone.

## Goals

- sigpipe is three layers and nothing else:
  1. **objects**: every object seismic processing, signals, inversion, petrophysics and modeling use, one class per concept;
  2. **algorithms**: the physics that turns objects into other objects;
  3. **pipelines**: one typed step per algorithm, chained in pipelines (the user's "transformers to write easy pipelines").
- Each object is clear: plainly named fields in SI units (s, Hz, m, m/s, kg/m³, Pa), numbers in read-only numpy arrays, and one way to save and load it.
- Every name in full (the user, 2026-12-06): an array in the plural with its quantity (frequencies, wavelengths, velocities, shear_velocities, energies, depths, thicknesses…), a single value in the singular, a spread `<quantity>_stds`; no abbreviation (fs, vs, vs_err, fv_map, lambdas, rho). "Etc for everything, so things become clear and explicit." The fields, the functions' parameters and the variables alike, in every repo, PAC's API and its frontend: "find and do the rest of variables that should be more explicit too" (the user, 2026-12-06, on `VelocityModel.vs`). The names, below.
- The repos only use sigpipe:
  - PAC, the GUI of MASW;
  - synthlines, the GUI of modeling;
  - silex, the training tool of the petrophysical network;
  - PACo, the agent, also used inside PAC.
- Every result stays the same number.

## Non-goals

- Training in sigpipe.
- New physics, but for the dispersion forward models made generalist (the user, below).
- PACo's new workflow steps and the agent's design (they come after, on this sigpipe).

## Anti-goals

- Any copy of a sigpipe object in a repo, any conversion between a repo's object and sigpipe's, any second form of an object (CSV beside the object's file, GPDC text, "Saved" twins, a dict of params beside typed settings).
- An adapter that keeps an old file form loading. Old files are converted once by a script outside the SDK, and the script is deleted after.
- A workflow, a GUI, jobs, an agent or a training loop in sigpipe.

## Layout

```
sigpipe/
  objects/        the objects any acquisition uses, each with its file form (save, load)
  algorithms/     the physics: functions from objects to objects
  pipelines/      the steps, Pipeline, the figures
  line/           everything specific to a line, in the same three layers:
    objects/        its profile and records, its windows, its picker's rules, its products
    algorithms/     its windows built, its modes picked together, its sections
    pipelines/      a line modelled into a profile folder, run, picked, inverted (seismic,
                    petro), measured, its products; its run folder, scheduling, stopping, caching
  workers.py, locking.py, text.py, specfem2d.py    the utilities
```

`base`, `dataio`, `runs` and `transformers` dissolve into these three: an object's file into the object, its figure and the running of pipelines into the pipelines. sigpipe-core (surf96, the samplers) stays the compiled part.

sigpipe stands alone, with no GUI: every processing a repo does can be done by code in sigpipe, the repos adding their GUIs and extending it (the user, 2026-12-08: "I need sigpipe to be a standalone repo without the guis that are the other repos. So every processing I do in a repo I need to be able to do it by code in sigpipe. The repos add gui and extend sigpipe with other stuff"). It is not only for lines ("Sigpipe is not necessarily for lines / For example we also have planar acquisitions"): the core (`objects/`, `algorithms/`, `pipelines/`) holds what any acquisition uses, linear or planar (`PlanarAcquisition`, beamforming), and never imports `line/`; `line/` holds everything specific to a line, in the core's three layers and under their rules (the user, 2026-12-08, by survey: "Core + a line folder", "Three layers, as the core"). A 2D ground and its forward models (a section along x: the grounds, the modal and full-wave records) stay the core's, the physics any section's modelling uses. Planar arrays get `planar/` beside `line/` once they have runs of their own.

`algorithms/` by what each part computes (the user, 2026-12-06: "everything that belongs to forward and inversion in separate folders… do not hesitate to find better architectures, same for picking"):

```
algorithms/
  processing/   Stream → Stream, a module a family: apodization, correlation, detrending,
                filtering, flipping, muting, normalization, padding, residual_phase,
                segmentation, selection, shifting, stacking, whitening
  imaging/      Stream → an image: phase_shift, ftan, beamforming; stacking (of images)
  picking/      an image → its curves: peaks (what every picker shares: a column's peaks,
                their width and the spread it gives, a curve resampled by wavelength),
                box, lasso, tracking/ (one image's modes);
                arrivals (a stream's)
  resolution.py what an acquisition resolves: the shortest and longest wavelengths
  forward/      a ground → what it gives: dispersion.py (VelocityModel → DispersionCurve, its
                ellipticity, eigenfunctions and kernels), rock_physics.py (PetroModel →
                VelocityModel); waveform/ (a ground → records) by method: modal/ (shots.py,
                passive.py, modes.py, paths.py), fullwave/ (SPECFEM2D today: shots.py, mesh.py,
                runs.py, programs.py, installing.py; passive.py with its passive records)
  inversion/    curves → a ground: seismic/ (parameters, priors, the samplers), petro/ (Silex)
  measures/     an object → its report: signal, image, pick, curve, model, soil
```

A line's own algorithms are `line/algorithms/`'s: `windowing.py` (a profile → its windows), `picking.py` (a line's modes at once), `sections/` (models along a line → a section → its grid).

- Every folder sorted as `forward/` is (the user, 2026-12-07: "the way you sorted forward, do the same for inversion and the rest"): by what it computes, then by method, a folder for a method of several files (`waveform/modal/`, `waveform/fullwave/`; `inversion/seismic/` and `inversion/petro/` by their methods so too), a file per method otherwise, holding its functions; each folder's `__init__.py` says in its docstring which files it holds and what to call in each. There are no package exports: a function has one import path (the user, 2026-12-07, by survey, on "it is not clear where to find the endpoints"; `sigpipe.algorithms` kept as the second level, not the domains right under `sigpipe`).
- The records' methods apart, each with its shots and its passive records (the user, 2026-12-07: "isnt the passive also modal ? because late we could do passive specfem records"). The full-wave folder is named for its method, not for its modeler (the user: "maybe do not call the folder specfem2d but fullwave if some day i chose to change to another modeler"); a step names its method (`ModalShots`, `ModalPassiveRecords`, `FullWaveShots`), and what is SPECFEM2D's own keeps its name (its settings `Specfem2D`, its install command, its programs, its saved runs).
- Today the forward models sit in `inversion/rayleigh/{seismic,petro}/forward.py` and are registered with the inversions; a forward model is not an inversion, and the MCMC and the measures call it as anyone does.
- Today what the pickers share lives in one picker's module (`picking/dispersion/curve.py`, the box picker), which the other pickers, the measures and the inversion import, and the measures read the tracker's internals; the shared part becomes its own module, each picker one module, a measure reads curves and images.
- The two places measuring an inversion (`inversion/measuring.py`, `quality/model.py`) become one, `measures/model.py`.
- The registries and presets go with plan 4 (the pipelines).

## The objects

Field names are mine unless they exist today and read well. Each plan settles its domain's fields against the code.

| | object | holds | replaces |
|---|---|---|---|
| geometry | `Coordinate` | x, y, z | |
| | `LinearAcquisition`, `PlanarAcquisition` | a source and the receivers, along a line or over a plane | |
| signals | `Stream` | traces (receiver × time), time, sampling rate, acquisition, each trace's arrivals | `xt`, `ts`, `sampling_freq`, `TraceArrivals` |
| | `Arrival` | label, time, amplitude, residual phase | |
| | `Record`, `Profile` | a line's records (name, source, trigger, duration, rate) and receivers | `ProfileSummary` (its numbers become the profile's properties) |
| | `Beam` | a beamforming map | |
| | `Wavelet` (`Ricker`, `Ormsby`, `Klauder`, band, sinusoid, a file's) | a source's time function | synthlines' wavelets |
| windows | `Windowing` | length, step, offset range | `MASWParameters` |
| | `Window` | its middle, its receivers, the records it uses and the receivers each gives | `MASWWindow` (no file paths) |
| | `Exclusions` | records and traces left out | |
| dispersion | `DispersionImage` | energies by frequency and velocity, its wave and its velocity type (phase, or group: FTAN's), acquisition | `fv_map`, `fs`, `vs`; its curves field |
| | `WaveType`, `VelocityType` | which wave an image or a curve holds (`"rayleigh"`, `"love"`) and which of its velocities (`"phase"`, `"group"`), named in full as disba names them: whoever makes one says it (the user, 2026-12-06: "people should give the good type of wave to their dispersion curve and images, like phase and group"); a wave sigpipe models later (Lamb, Scholte) one more name. A mode is a number, 0 the fundamental mode (the user: "not let people give a letter for the modes… only a number then the curve type give the other half of the info"), named with its wave by `mode_name`: rayleigh_0, love_1 (the user: "why not f"{wave_type}_{mode}" ? M does not make sense anymore") | `Mode` and its labels (M0, R0, L0) |
| | `DispersionCurve` | frequencies, velocities and their spread (picked phase velocities: their Lorentzian uncertainty; group velocities: none until a function computes one, the user: "The lorentzian error is true only for phase velocities"), its wave and velocity type, its mode (a number), acquisition: one class for both (the user, 2026-12-06: "a single DispersionCurve for both would be better since nothing is different between both except the parameters names"), as disba's and evodcinv's curves | `fs`, `vs`, `vs_err`; the inversion's `Curve` |
| | `DispersionCurves` | a window's modes, of one wave and one velocity type | `DispersionCurvesImage` |
| | `DispersionSection`, `PseudoSection` | a mode's curves along a line; on grids by frequency and by wavelength | `DispersionCurvesSection` |
| seismic ground | `Elastic` | shear_velocity, compressional_velocity, density | synthlines' `Elastic` |
| | `VelocityModel` | thicknesses, shear_velocities, compressional_velocities, densities (and shear_velocity_stds when inverted), a layer each, the top layer first, the last the half-space; position | `vs_s`, `vs_p`, `rhos`, `thicknesses`; `UnderLayer`; GPDC text; synthlines' `Layers` and columns |
| | `VelocitySection`, `VelocityGrid` | models along a line; on a grid (also a drawn or gridded ground for modeling) | `VelocityModels(Section)` |
| petro ground | `SoilType`, `SoilProperties`, `Soil` | a soil type or its own properties, its N, its share of contacts that do not slip | synthlines' `Soil` |
| | `PetroModel` | thicknesses, soils, coordination_numbers, non_slipping_fractions, a layer each, the top layer first; water table; the elastic column under it; position | `soils`, `thicknesses`, `Ns` |
| | `PetroSection`, `PetroGrid` | models along a line; on a grid | `PetroModels(Section)` |
| | `RockPhysics`, `RockPhysicsProfile` | the constants; the profile with depth, fields named for what they hold | `GrainProperties`, `FluidProperties`, `RockPhysicsResult`'s abbreviations; silex's `RockPhysicsConstants` |
| modeling | `Modal`, `Specfem2D`, `PassiveField`, the noises | each generator's settings | synthlines' |
| seismic inversion | `FreeLayers`, `FixedLayers` (of `LayerPrior`) | the prior: layers the data choose, or given | `VsLayer` with `ThicknessLayer`, `InversionParameters`, `SavedInversionParameters` |
| | `Sampling` | iterations, burn-in, chains | |
| | `InversionResult` | its models (best, median, ensemble, smoothed), the kept models, misfits, predicted curves, the chains' diagnostics | |
| petro inversion | `GenerationConfig`, `SilexCard`, `Vocab`, `SilexModel` | how the training data were made (its under layers a `VelocityModel`, its `RockPhysics`); the card; the vocabulary; the trained network | silex's `GenerationConfig`, `RockPhysicsConstants`, vocab classes; the card's GPDC text |
| picking | `Picking`, `LineRules` | the picker's settings; a line's | `PickingParameters`; `PickedMode` (a `DispersionCurve` and its measures) |
| measures | `Report`: `SignalReport`, `ImageReport`, `CurveReport`, `ModelReport` (with its `InversionMeasures`), `SoilReport` (with its `PetroMeasures`) | a unit's measures, each with its verdict at the limits used, and the numbers they were made of | |

The two grounds are symmetric (a material and a column each, built alike). A soil column becomes an elastic one by the rock physics, and every forward and modeling algorithm takes elastic grounds only. A new way to describe a ground adds its conversion to an elastic one.

Floats (the user, 2026-12-06: "If you believe float64 is better or to not precise that do it homogenous everywhere. Only the places it is really needed let it"; "Or maybe not wrote float64 but let python deal with it alone?"; "if float64 is not strictly required float32 everywhere was ok to use less ram"): an object's field says its type, the one place a type is written. float32 for the values sampled in time or on a grid, where the memory goes, measured below float32's precision: a record's amplitudes (and its envelope, phase and spectra), an image's energies, a beam's powers, a section's grids. float64 for everything else, their axes included: kilobytes, where float64 spares the algorithms their casts. The algorithms write none (numpy's default is float64), but where they allocate such values, or compute on them where precision matters (`dtype=float`), in their object's type; sigpipe-core takes any float array; the networks' tensors stay float32 (Silex, the beamforming on a GPU).

Defaults (the user, 2026-12-06: "Required. And look for other defaults that should instead have a required value"): no default says what the data or the ground are, or which of them a function works on. A wave type, a velocity type, a mode, a column's position, a soil's grains, a record's shot time, the Vp/Vs ratio a forward model takes, a measure's unit: whoever makes the object or calls the function says it, sigpipe refusing it unsaid. One default the user chose (2026-12-06, "With its current value as the default"): the inversion's Vp/Vs ratio, one of its parameters, 1.77, above √2 (a positive Poisson's ratio, as an elastic material's; the user asked "Why 1.15" of 2/√3); above 2.25, the highest ratio its forward model is checked at (none of 40,000 grounds drawn as its samplers draw them misidentified a mode there, at any Vs drop; mode 2 from 2.5, modes 1 and 2 from 2.75 at an 80 % drop, mode 0 never up to 5), sigpipe warns, and PAC's inversion page puts a sign in the field whose click says, that modes may be misidentified (in a few words, as the other fields' texts: the user, "make it simple and short as the other params"). A default only tunes how a computation runs (a step, a count, a tolerance, threads, a prior's bounds, a figure's options), or is a universal constant (the minerals' moduli, gravity), or is None for "not known".

## Names

The rule (Goals): every name in full, an array in the plural with its quantity, a single value in the singular, a spread `<quantity>_stds`, a bound `min_<quantity>` and `max_<quantity>`, a count `<thing>_count`. An acronym the field writes as one stays one (`snr`, `rms`, `ess`, `rhat`, `fk`); a quantity's abbreviation does not. Kept: `xmid`, the user's word and the run folders' (`xmid_5.00`); a coordinate's `x`, `y`, `z`; `i`, `j` and `_` as loop indices.

| old | new |
|---|---|
| `fs`, `freqs`, `f0s`; `f` | `frequencies`; `frequency` |
| a curve's or an image's `vs`, `vs_err`, `type` | `velocities`, `velocity_stds`, `velocity_type` ("phase" or "group") |
| a ground's `vs`, `vp`, `rho`, `thickness`; `vs_std` | `shear_velocities`, `compressional_velocities`, `densities`, `thicknesses`; `shear_velocity_stds` |
| `Elastic`'s `vs`, `vp`, `rho` | `shear_velocity`, `compressional_velocity`, `density` |
| `vp_vs` | `compressional_to_shear_ratio` |
| a soil's `n`, `frac`, `vg_alpha`, `vg_n`; a column's `soil` | `coordination_number(s)`, `non_slipping_fraction(s)`, `van_genuchten_alpha`, `van_genuchten_n`; `soils` |
| `fv_map`; a beam's `xy_map` | `energies`; `powers` |
| `xt`, `ts`, `t`, `sampling_freq`, `dt` | `amplitudes`, `times`, `time`, `sampling_frequency`, `time_step` |
| `nt`, `nx`, `nf`, `n_freqs`, `nv`, `nz` | `sample_count`, `trace_count`, `frequency_count`, `frequency_count`, `velocity_count`, `depth_count` |
| `xs`, `ys`, `zs` | `positions` (`x_positions`, `y_positions` on a plane), `depths` or `elevations` |
| `dz`, `dx` | `depth_step`, `receiver_spacing` |
| `fmin`, `fmax`, `vmin`, `vmax`, `vs_min`, `depth_max`, `distance_min`… | `min_frequency`, `max_frequency`, `min_velocity`, `max_velocity`, `min_shear_velocity`, `max_depth`, `min_distance`… |
| `lambdas`, `lam`, `wl`; `k`; `omega` | `wavelengths`; `wavenumbers`; `angular_frequencies` |
| `dc`, `disp`, `img`, `obs`, `pred`, `corr`, `seg`, `src`, `rec`, `dist`, `amp`, `pos`, `idx` | `curve`, `image`, `observed`, `predicted`, `correlation`, `segment`, `source`, `receiver`, `distance`, `amplitude`, `position`, `index` |
| `params`, `cfg`, `arr`, `val`, `tmp`, `res`, `info` | `parameters`, `config`, or a name for what it holds |
| `fig`, `ax` | `figure`, `axes` |

Each plan names its domain in full as it moves it: the fields of its objects, the parameters of its functions and the variables in them; their files and the user's runs converted by the script for people.

## The algorithms

- **Processing**, `Stream` → `Stream`: detrend, filter, whiten, normalize, pad, mute, shift, slice, flip, apodize, stack, correlate, select; the noises (white, bursts, traffic, bad traces).
- **Imaging**: `Stream` → `DispersionImage` of phase velocities (phase shift), of group velocities a trace each (FTAN); `Stream` → `Beam`.
- **Picking**: `DispersionImage` → `DispersionCurves` (the tracker, the lasso); a line's images → its sections.
- **Windowing**: `Profile` → `Window`s.
- **Forward models**:
  - `VelocityModel` → dispersion, generalist as disba is (the user, 2026-12-06: "Do the forward models able us to model phase and group velocities as disba would, and Rayleigh and Love waves? Make them generalist"):
    - one function, `dispersion(model, frequencies, wave_type, velocity_type, mode_count)`: Rayleigh or Love waves, phase or group velocities (`DispersionCurve`, its velocity type saying which), every mode; a group velocity differentiated at its own frequency, from the phase velocities at f(1 ± h), as surf96 and disba do, not along the frequency grid;
    - Rayleigh waves' ellipticity (H/V); each mode's eigenfunctions (displacement and stress with depth), in sigpipe-core as CPS computes them (sregn96, slegn96); the sensitivity kernels of phase and group velocities to each layer's shear and compressional velocities, density and thickness;
    - checked against disba's numbers, saved once as reference values (disba is no dependency);
    - sigpipe-core's root count (no mode skipped where modes crowd) and its thin-layer method stay the two ways to the roots;
  - `PetroModel` → `VelocityModel`: the rock physics, `elastic`; a soil column's dispersion is that conversion, then the one dispersion function (no forward of its own);
  - elastic ground, acquisition and wavelet → `Stream`: modal summation;
  - the same → `Stream`: SPECFEM2D, an outside program (below), needed only when called;
  - passive records: the modal model's (a noise field, a passing vehicle), SPECFEM2D's later, the field described once (`PassiveField`).
- **Inversions**:
  - `DispersionCurves` → `InversionResult`: the MCMC, layers fixed or free, on curves of either wave and either velocity type, each predicted as its own kind (the user, 2026-12-06: "Add also the possibility to invert them all so everything is general"); a picked curve's wave and velocity type its image's. PAC deals with Rayleigh waves only, its users knowing it (the user, 2026-12-06: "pac will only deal with rayleigh, we suppose users know it"): a person picks a mode by its number, and nothing asks for a wave;
  - `DispersionCurve` → `PetroModel`: the Silex network, with the optional `silex` extra.
- **Sections**: models → section → grid.
- **Measures**: `Stream` → `SignalReport`, `DispersionImage` → `ImageReport`, `DispersionCurve` → `CurveReport`, `InversionResult` → `InversionMeasures`.

## The pipelines (the transformers, renamed)

The user, 2026-12-05, asked whether the transformers make sigpipe easier or more complicated, and for a more professional way. Today one filter is written four times: the function (`filter_iir(stream, *, fmin, fmax, order)`), a registry of names (`{"iir": filter_iir}`), a transformer taking a method's name and a dict of params checked by reading the function's signature (`Filter(method="iir", params={...})`), and the presets (models generated from the signatures, stages, resolving). The registries and presets sit in `algorithms/` and serve the transformers; the composites in `transformers/` hold processing.

- **The functions are the API**, called alone in a notebook or a script: `bandpass(stream, fmin=5, fmax=50)`, `phase_shift(stream, ...)`, `dispersion(model, fs)`.
- **A step is a small typed model**: its fields are its function's parameters, and calling it applies the function (`Bandpass(fmin=5, fmax=50)(stream)`).
  - pydantic checks it, an editor completes it, and its JSON schema is a GUI's form.
  - There are no registries, method names, dicts of params, signature reading or "none" methods.
  - A family with several methods has a step per method.
- **`Pipeline` is a list of steps**, run in order and written and read as YAML through each step's name (a union tagged by it).
  - A preset is a saved pipeline (active, passive, passive-active), so the presets' machinery goes. The presets are each repo's own (the user, 2026-12-08, by survey, on "Sigpipe has all general atomic code and utilities, the other repos build their own specific pipelines, tools etc"): PAC keeps its forms' defaults, PACo its workflow's starting point, copies that may drift; sigpipe keeps the line's processing (`LineProcessing`), its YAML file and its checks, and its tests write their own.
  - A value that comes from the data (a band up to the Nyquist) is the step's own default, computed when it runs.
- **The figures:** each object's figure is a function, and a `Plot` step draws it.
- **The line runner** (`line/pipelines/`): a pipeline over a profile's windows into a folder: the windows in parallel, cached and stoppable, each result in its object's file. A GUI's bookkeeping on top (who changed or picked what, changes by hand, the run's lock for several programs, jobs) is PAC's: sigpipe is code, with no UI, and records none of it (the user, 2026-12-08), not even which curves its own picker made. The line runner is a utility, holding no app choice: its caller passes the pipelines, the prior and the rules (the user, 2026-12-08, by survey, on "Sigpipe has all general atomic code and utilities, the other repos build their own specific pipelines, tools etc").
- **A line modelled** (`line/pipelines/modeling.py`): a synthetic line's description (sigpipe's object: its ground, receivers, shots, records, generator and noises, what synthlines' line file holds today) modelled into a profile folder that `read_profile` and `run_line` read, its truth beside it, on the line runner's scheduling and stopping. synthlines' GUI and PACo call it, their recipes (default grounds and settings) their own (the user, 2026-12-08).
- **The utilities:** what the repos build their own tools on, beside the objects' files: the workers' threads (`workers.py`), text a person writes (`text.py`), a file locked against other processes (`locking.py`: PAC's run lock is built on it, in PAC (the user, 2026-12-08, by survey, on "Sigpipe has all general atomic code and utilities, the other repos build their own specific pipelines, tools etc")).
- **The name:** the package is `sigpipe.pipelines` (the steps and `Pipeline`). "Transformer" names silex's network in these repos, and the layer exists for pipelines.

## Files

- `save(obj, path)` and `load(path)` save and load every object.
  - Settings and small objects are written as their JSON; a pipeline as YAML, since people write it.
  - Objects of large arrays (`Stream`, `DispersionImage`, grids, `InversionResult`) are written as HDF5: the arrays as datasets, the rest as the object's JSON.
- Raw seismic files (SEG-2, SEG-Y, MiniSEED…) are read into `Stream`s.
- No CSV, GPDC or other text form of an object.

## Saved, never computed on view

The user, 2026-12-05: "all checks should be saved, Visualisation should do 0 computing, make it uniform for all checks at all steps, no weird stuff alike that anywhere in all repos."

- A unit is one thing a run's folder holds: a record (preprocessed), a window's stacked correlations, its image, its curves, its inversion, its soil column. Each has one report: sigpipe's measures of it, each with its verdict at the limits used, and the numbers they were made of.
- The sigpipe function that writes a unit writes its report beside it: `<Kind>_Report_<index>.json` (`Stream_0000.hdf5`, `Stream_Report_0000.json`). A check that needs the whole line (its reach) is made by the function that writes the line's records. A report older than its unit is no report.
- The line's products (sections, pseudo-sections, their comparisons) are saved by the function that changes what they are made of. Each records the window files it was made of, with their times: one made of other files than the windows hold now is no product, as a report older than its unit is none (a result set aside and put back keeps its old time, which a newer-than check misses).
- Readers only read: PAC's views, PACo's workflow and agent, scripts. No view measures, builds or draws; nothing is measured in two places. A run from before shows its units as not measured, and a job measures it.
- The user, the same day: "Computing should mostly only be done in sigpipe. PAC and synthlines are only GUI and PACo is the workflow and agent logic (maybe needs computing inside to make decisions) and silex the training." PAC's computing moves into sigpipe; PACo decides on sigpipe's reports, computing only what a decision needs.
- The limits stay sigpipe's settings objects with their defaults (`SignalLimits`, `ImageLimits`, `CurveLimits`, `ModelLimits`, `SoilLimits`); each report keeps the thresholds it was judged at. (My call, in place of this design's first "their limits and verdicts go to PACo": a report is written where its unit is, and every repo writes its units through sigpipe.)

## SPECFEM2D's programs

The user, 2026-12-07, in place of a wheel (`sigpipe-specfem2d`) and published Docker images: "No wheel (sigpipe-specfem2d), no published Docker images, no AMD/HIP: only NVIDIA CUDA for the GPU that is already supported."

- **One version:** SPECFEM2D's tested release, v8.1.0 (commit dc4b653; serial, gfortran, no MPI: the build synthlines was validated on), written once in sigpipe and built by both ways below, never the latest.
  - Another version is one's own build, pointed to by `SIGPIPE_SPECFEM2D` and warned as untested.
  - A newer version comes only when the user asks, after it is validated again.
- **One command, two ways to install it:** `python -m sigpipe.specfem2d install [--docker] [--cuda]`. Each user takes what suits their OS, and one recipe builds both (the Dockerfile runs the script):
  - **a local build:** a script compiles SPECFEM2D on one's own system into a fixed folder (`~/.local/share/sigpipe/specfem2d/8.1.0`, my call). It works on Linux, on macOS with Homebrew's gfortran, and on Windows through WSL. It checks the compiler (gfortran; nvcc with `--cuda`) and says how to get one, installing no system package.
  - **an image built locally** (`--docker`): `sigpipe-specfem2d:8.1.0` from sigpipe's Dockerfile, CPU, or CUDA with `--cuda`. It is never pulled or published.
  - **GPU:** NVIDIA CUDA alone, as SPECFEM2D supports it. No HIP.
- **The check:** `python -m sigpipe.specfem2d check` says which SPECFEM2D sigpipe found, where, its version, and whether it runs on CPU or GPU.
- **Finding it**, in sigpipe alone (PAC, PACo and synthlines never look for it):
  1. `SIGPIPE_SPECFEM2D`: a folder of one's own build, a CUDA one say;
  2. else the script's folder;
  3. else the PATH;
  4. else the built image: sigpipe runs the mesher and the solver in it, on the run's folder.

  Failing all four, sigpipe errors and says how to install it.
- **Its license:** GPL-3.0, as SPECFEM2D's. sigpipe (MIT) builds and runs the programs and exchanges files with them. It holds none of SPECFEM2D's source, so it stays MIT. sigpipe-core keeps no GPL part.
- **Tests:** sigpipe's skip without SPECFEM2D. Records from two builds (another gfortran, the image, a GPU) may differ in the last bits, so they are compared by value.
- **synthlines:** its docker compose serves its GUI with sigpipe and SPECFEM2D inside, compiled by sigpipe's script (CPU by default, CUDA by an option).
  - Without its image: install synthlines (sigpipe comes with it), then SPECFEM2D by sigpipe's command. Its README and its page say so.
  - Modal lines need no SPECFEM2D.
- **PAC:** nothing about SPECFEM2D, which it does not use.

## Around sigpipe

- **PAC, the GUI of MASW**:
  - its API answers with sigpipe's objects (its `*Out` copies go);
  - its runs are the line runner's folders, with its bookkeeping;
  - it computes nothing: its views read saved results, its previews call sigpipe (records read through sigpipe, not obspy; a gather decimated and scaled by sigpipe; a curve's wavelengths the curve's own, not `vs / fs` written in each repo);
  - the chat stays.
- **synthlines, the GUI of modeling**:
  - drawing a ground (its shapes become a `VelocityGrid` or `PetroGrid` through sigpipe) and a survey;
  - running sigpipe's line modelling (`model_line`) and viewing the records;
  - its recipes (default grounds and settings) are its own; a line it saves is sigpipe's description, which runs without the GUI.
  - Its generators, grounds, wavelets, noises, meshes and SPECFEM2D runs move to sigpipe, and with them, by the 2026-12-08 rule, whatever it still computes: a line's modelling and its folder (`make_line`, `write_run`), a drawn section painted onto its grid (`Shapes`), the meshes' checks. The ground families of the evaluation library go to PACo (my call: only the library uses them).
- **silex, the training tool**:
  - the dataset from sigpipe's `GenerationConfig`, rock physics and forward;
  - the network, its training and evaluation;
  - the card it writes is sigpipe's `SilexCard`.
- **PACo, the agent**:
  - the workflow and the agent on sigpipe, used inside PAC by PAC, computing only what a decision needs, on sigpipe's reports;
  - its evaluation library and the choices its yardstick scores; its measures against a line's truth (`scoring`) are sigpipe's, moved at the workflow step, and its synthetic lines are sigpipe's `model_line`'s, not synthlines';
  - The old workflow and agent (`qc`, `autonomous`, `evaluation`, `inversion`, `choices`, the old server; PAC's quality views) are deleted, not ported. The chat and its model settings stay.

## Checks

- The P2 baseline was made before any change (`~/tmp/p3/before`). It is made again after each step that changes a computation (the user, 2026-12-07, to go faster: "it is taking to much time"): 3's algorithms, and the SDK's end. 2b's records are checked against synthlines' instead, by value.
  - Curves, images, models, sections and soil models are equal by value.
  - PAC's old P2 runs are converted once and load. Until plan 1d they were converted at each plan; since 2026-12-07, once, at the SDK's end.
- Every repo's suite green, pyright 0 and ruff clean after each task.
- Inversions, sections and lines within 5 % of their time today, timed on those steps.

## Order, a plan each, sigpipe first and its users moved in the same plan

0. The old workflow and agent deleted.
   - 0b. Checks saved: every unit's report written by its writer; PAC's views and PACo read them.
   - 0c. The line's products saved: sections, pseudo-sections and their comparisons; PAC's views read them.
1. Objects and files, by domain: grounds; dispersion; signals and windows; inversion and Silex; measures.
   - 1b+ (after 1b, before 1c): the grounds named in full (their fields, the parameters and variables of the code that holds them; their files converted), and the forward models (`algorithms/forward/`) and the inversions (`algorithms/inversion/`) apart.
2. The forward models, into `algorithms/forward/`:
   - 2a (after 1b+): dispersion generalist (Rayleigh and Love, phase and group velocities, ellipticity, eigenfunctions, sensitivity kernels) and the rock physics; the MCMC inverting every kind of curve; the images' and curves' wave named in full, a mode a number (`Mode` and its letters gone, PAC's picks by number, the runs' files converted); the floats' rule (The objects); every name of the code it moves in full (the user: "do not forget to rename the variables compression_velocities, shear_velocities etc"), sigpipe-core's API with them, in m, m/s and kg/m3; the inversion's saved settings and results (their files) named with 1d;
   - 2b (after 1c): the records' forward models, modal and SPECFEM2D moved from synthlines, and the passive records; SPECFEM2D's install command, its check and its finder (SPECFEM2D's programs); the modal generator takes its modes' amplitudes from the eigenfunctions (each mode as a surface source excites it, at each frequency), times a factor per mode the line may set, 1 by default (the user, 2026-12-07, by survey: the library may still vary the mix for what a 1D ground does not model); every synthetic record changes, and PACo's scores are made again at the synthetic-data stage.
3. Processing, imaging, picking, the inversions and the measures on the new objects, in their folders (`processing/`, `imaging/`, `picking/`, `inversion/`, `measures/`), named in full.
4. Pipelines: typed steps, presets as saved pipelines, figures, the line runner.
5. The repos: PAC; synthlines' GUI; silex; PACo.

Since 2026-12-07 (the user, to go faster), after plan 1d, four plans are left, in this order:
1. 2b;
2. 1e with 3: the measures' objects and files with every algorithm's move and names, one pass over each file;
3. 4 with 5: the pipelines and the repos on them, ending with the user's runs converted (the script for people's last step);
4. the installs and CI.

## Left to the builder

- The fields of each object, and the parameters and variables of each function, within this design and its names, after reading its code.
- Where a step's results move by a float's rounding (a column now float64): the check is by value at that rounding, and the reason goes into the plan.
- The conversion scripts' form, and when each old file kind is converted.
