# sigpipe's architecture

2026-12-08, approved by your survey (below) and done by plan 4; kept to the code since (2026-12-10). It replaces the SDK design's "Layout" (2026-12-05) and Task 5b of plan 4.

## What you asked

- "the core sigpipe is the rust and python algos, and objects, and io, and atomic steps to construct pipelines, and the way to run / Then we have applications that build pipelines in several ways to their applications"
- "I do not want to need to correct for example picking in sigpipe/algorithms and then also in line"
- "stacking for dispersion images is next to beamforming that does not even work with dispersion images"
- "sigpipe is the core repo and must stay the core and sdk"
- "redo a better architecture that classifies stuff, and optimizes and is industrial"
- "Also inversion and forward should be symmetrical of what we are inverting from and what we are modeling"; "records i would neme it waveform for the forward"

My stopped move (5b, uncommitted) gave the line objects and algorithms of its own. That put picking in two places. This design undoes it.

## The rules

1. **sigpipe is the core plus its applications.**
   - **The core** is everything that holds data, computes, draws, reads or writes:
     - objects, io, algorithms (Python, and the Rust crate);
     - figures, steps and `Pipeline`;
     - the way to run: threads, workers, scheduling, stopping, caching, file locks.

     It serves any acquisition. A linear one is the core's too: `LinearAcquisition`, the windows along a line, the sections.
   - **An application** (`applications/line/` today, a planar one later) applies the core's steps to one use, by code. It holds:
     - what its processing is made of;
     - the folder a run writes;
     - the run's record;
     - its stages in order.

     It computes nothing, draws nothing and reads no format itself. A function that does is the core's, even when one application alone calls it.
   - **The repos** are the programs people use: PAC (the GUI, modeling's included), PACo (the agent), silex (training). They hold:
     - the choices: presets, defaults, recipes;
     - the bookkeeping of people: who picked what, their writes held off a run being computed (the lock the line runner holds while it computes is sigpipe's: `RUN_LOCK`, `being_computed`).

     A repo adds no step and no algorithm: a missing one goes into sigpipe.
2. **Every layer is sorted by the same domains.** A domain is the data a part works on. Inside a domain, parts are sorted by what they compute, then a file per method:
   - images are stacked in `dispersion/`;
   - traces are stacked in `records/`;
   - beams are formed in `beams/`.

   Forward and inversion mirror each other:
   - first by what is modeled or inverted: dispersion, waveforms;
   - then by the ground modeled from or inverted into: seismic (an elastic column) or petro (a soil column);
   - or, for waveforms, by method: full-wave (SPECFEM2D's).

   So `forward/dispersion/seismic.py` faces `inversion/dispersion/seismic/`, and `forward/dispersion/petro.py` faces `inversion/dispersion/petro/`. `inversion/waveform/` comes when waveforms are inverted.
3. **Imports go one way, and a test checks them:**
   - Objects import objects only.
   - `running` imports only the objects' base (`objects/model.py`).
   - `io` imports objects.
   - Algorithms import:
     - objects, `running` and the Rust crate;
     - from other algorithms, only their own domain's and the domains listed above theirs.
   - Figures import objects.
   - Steps import objects, `running`, algorithms and figures.
   - Applications import the core and never each other.
   - The core never imports `applications/`.

## The domains

They are listed in import order:

| Domain | Works on | Its objects | Its algorithms |
|---|---|---|---|
| `acquisition` | where the data were recorded | `Acquisition` (any, planar, linear), `Profile`, `Windowing`, `Window` | windows built along a line, a line's receivers and shots placed |
| `records` | seismic records | `Stream`, `Arrival`, `TraceSpectra`, `Selection` | processing (`Stream` → `Stream`), spectra, arrivals picked |
| `dispersion` | dispersion images and curves | `DispersionImage`, `DispersionCurve(s)`, `Eigenfunctions`, pseudo-sections, `Picking`, `Box`, `LineRules` | imaging (phase shift, FTAN), images stacked, curves picked (on one image, along a whole line), resolution, pseudo-sections |
| `beams` | beams | `Beam` | beamforming |
| `grounds` | elastic and soil columns, grounds along a line, their sections, a section drawn | `VelocityModel`, `PetroModel`, `RockPhysics`, `Ground`, the sections' grids, a drawn section's regions, the boundaries a mesh follows | rock physics (soil → elastic), a drawn section painted on a grid, a ground's boundaries and regions, a column smoothed with depth, sections along a line |
| `forward` | grounds → data | what the generators are given and give back (SPECFEM2D's settings, a run's mesh, a shot's wavefield, a bad trace), wavelets | dispersion (a seismic column's curves, eigenfunctions, kernels; a petro column's through its seismic one), waveforms (SPECFEM2D's active shots, their noises, the checks of their meshes) |
| `inversion` | data → grounds, forward's mirror | priors, sampling, results, chains, Silex's card, vocabulary and codec (a soil column's sentence, a curve scaled) | dispersion into a seismic column (the MCMC, its posterior summaries), into a petro column (Silex) |
| `measures` | any unit → its report | reports, limits | each unit's measures |

The import order means that the inversion uses the forward models, and the measures use every domain. A measure is taken once, beside its unit: what needs one (a line's section, its windows' depth informed and interfaces) reuses it as measured, never measures again.

## The tree

Each `←` gives the file's place before the move (2026-12-08). A file without one stayed where it was, or came since.

```
sigpipe/
  core/                          the Rust crate sigpipe-core: phase shift, surf96 and thin layers,
                                 eigenfunctions, DREAM and transdimensional chains
  src/sigpipe/
    running/                     the way to run, on the objects' base alone
      tasks.py                   a stop between tasks, tasks in threads     ← algorithms/tasks.py
      workers.py                 one thread a worker                        ← workers.py
      scheduling.py              parts shared by a pool's workers           ← pipelines/line/scheduling.py
      stopping.py                staged writes committed or undone          ← pipelines/line/stopping.py (its generic part)
      caching.py                 a cache keyed by content and code version  ← pipelines/line/caching.py (its generic part)
      locking.py                 a file locked across processes             ← locking.py
    objects/
      model.py, explaining.py, coordinate.py     the base
      acquisition/   acquisition.py, profile.py, window.py                  ← objects/
      records/       stream.py, spectra.py, selection.py                    ← objects/
      dispersion/    dispersion.py (images, curves, a mode's eigenfunctions) ← objects/dispersion.py
                     sections.py (curves along a line, pseudo-sections, picked against modeled)
                                                                            ← objects/dispersion.py, ComparisonGrids from objects/products.py
                     picking.py (Picking, Box, LineRules)                   ← objects/picking.py
      beams/         beam.py                                                ← objects/beam.py
      grounds/       velocity_model.py, petro_model.py, rock_physics.py, ground.py   ← objects/
                     drawing.py (a drawn section: its regions, curves and materials)  ← synthlines' app/shapes.py
                     boundaries.py (the curves a full-wave mesh follows)
                     sections.py (a line's section as drawn: AlongLine, SectionWindow,
                     LineSection, RockPhysicsGrid)                          ← objects/products.py
      forward/       modeling.py, wavelet.py                                ← objects/
                     noises.py (a bad trace: its kind and what it draws)
                     mesh.py (a run's mesh, placed along the line; a shot's domain)
                     wavefield.py (a shot's waves over the section, frame by frame)
                     checks.py (what a check of a mesh or a grid found)      ← synthlines' app/meshes.py
      inversion/     inversion.py, chains.py, silex.py (and Silex's codec)  ← objects/
      measures/      report.py, limits.py                                   ← objects/
    io/                          the world's formats read into objects
      seismic_files.py           SEG-2, SEG-Y, MiniSEED, gero, read; MiniSEED written  ← objects/seismic_files.py
      profile_folder.py          a profile read from its folder, or written into one  ← objects/profile_folder.py
      text.py                    text a person wrote                        ← text.py
    algorithms/
      acquisition/   windowing.py                                           ← algorithms/windowing.py
                     receivers.py, shots.py (a line's receivers and shots placed)  ← synthlines' lines.py
      records/       processing/ (a file a family, Stream → Stream)         ← algorithms/processing/ (noises.py out)
                     spectra.py                                             ← algorithms/imaging/spectra.py
                     arrivals.py                                            ← algorithms/picking/arrivals.py
      dispersion/    imaging/ (phase_shift.py, ftan.py)                     ← algorithms/imaging/
                     stacking/ (linear, root, entropy, stacked)             ← algorithms/imaging/stacking/
                     picking/ (peaks, box, lasso, tracking/, line.py)       ← algorithms/picking/
                     resolution.py                                          ← algorithms/resolution.py
                     sections.py (pseudo-sections, picked against modeled) ← algorithms/sections/comparison.py, pseudo_section() from objects/dispersion.py
      beams/         beamforming.py                                         ← algorithms/imaging/beamforming.py
      grounds/       rock_physics.py                                        ← algorithms/forward/rock_physics.py
                     drawing.py (a drawn section painted, the drawings a line begins from)  ← synthlines' app/shapes.py
                     regions.py (a ground's boundaries, the region of a point and its material)
                     rasters.py (a grid read as a raster, by the point)
                     surface.py (a ground's surface at a position, a place's depth below it)  ← synthlines' lines.py
                     columns/ (smoothing.py: a column smoothed with depth)
                     sections/ (velocity.py, petro.py, smoothing.py)        ← algorithms/sections/
      forward/       by what is modeled, then from which ground or by which method
                     dispersion/ seismic.py (curves, eigenfunctions, kernels)  ← algorithms/forward/dispersion.py
                                 petro.py (a soil column's, through its elastic one)  ← soil_dispersion from rock_physics.py
                     waveform/   fullwave/ (SPECFEM2D's shots, their meshes and the checks of them,
                                 a shot's wavefield)
                                 noises.py                                  ← algorithms/processing/noises.py
                                 seeds.py (a synthetic line's random streams) ← pipelines/steps/seeds.py
      inversion/     by what is inverted, then into which ground: forward's mirror
                     dispersion/ seismic/ (mcmc, dream, transdimensional, curves, chains,
                                 posterior.py: the kept models summarised)  ← algorithms/inversion/seismic/, posterior summaries from measures/model.py
                                 petro/ (silex.py, catalog.py, bundled/)    ← algorithms/inversion/petro/, bundled/ from sigpipe/models/silex/
      measures/      signal, traces, image, pick, curve, model, soil
    figures/                     each object's figure, objects in, a figure out
      style.py, sections.py      what the figures share (sections: panels along a line)
      records.py                                                            ← figures/stream, spectra, selection (+ a gather as a person sees it)
      forward.py                 a run's mesh along the line (plot_run_mesh)
      dispersion.py                                                         ← figures/dispersion (+ the line's comparison figure)
      beams.py                                                              ← figures/beam
      grounds.py                                                            ← figures/velocity, petro (+ the line's section, soil and rock-physics figures, a drawn grid as a picture)
      inversion.py                                                          ← figures/inversion (+ the petro window's fit)
    pipelines/
      step.py, pipeline.py       a step, Pipeline (YAML)
      steps/                     one file a domain, the steps of its algorithms
        records.py               ← steps/processing.py, PickArrivals
        dispersion.py            ← steps/imaging.py (images, stacks), steps/picking.py
        beams.py                 ← BeamformCross
        grounds.py               ← ElasticColumn
        forward.py               ← ModeCurve, steps/modeling.py, steps/noises.py
        inversion.py
        files.py                 Save, Plot and `figure`, which draws the objects it knows by kind (the
                                 figures' dispatcher: it imports every domain's figures, so it sits
                                 beside the step that calls it)  ← figures/__init__.py's `figure`
    applications/
      line/                      a line processed or modeled by code: no computing, no drawing
        processing.py            LineProcessing, check_line                 ← pipelines/line/processing.py
        folder.py                a run's folder, each stage's files, a stage set aside, the lock of a
                                 run being computed, an error's log
                                                                            ← pipelines/line/folder.py, stopping's set_aside
        manifest.py              the run's record, written as the run goes  ← pipelines/line/manifest.py
        runner.py                run_line, a window's cache key             ← pipelines/line/runner.py, caching's window_key
        picking.py, inversion.py, petro.py
                                 a stage each: its windows' work, then the line's products
                                 it makes (Task 5b2)                        ← pipelines/line/, its *_products.py
        measuring.py                                                        ← pipelines/line/
        products.py              the line's products (LineProduct) made of its windows'
                                 files, saved and read                      ← pipelines/line/, objects/products.py
        modeling.py              a line's description, model_line, write_line, read_line_files,
                                 shot_wavefield                             ← synthlines' config.py, make_line, write_run
    specfem2d.py                 the command: python -m sigpipe.specfem2d install, check
    silex.py                     the command: python -m sigpipe.silex bundle
```

Some code moved into the core because it computes or draws:
- the posterior summaries the MCMC uses (`sampled_values`, the spreads), out of `measures/model.py`;
- `pseudo_section()`, out of `objects/dispersion.py`;
- `depth_of`, to the chains' objects;
- the grid steps, to the objects they grid;
- from the line's modules:
  - the figures they build (`section_figure`, `petro_figure`, `rock_physics_figure`, now `plot_line_section`, `plot_petro_grid`, `plot_rock_physics_grids`; the comparisons' drawing, `plot_comparison_grids`);
  - what they compute (`predicted_curve`, `mode_curves`, the records' `common_band`).

## Your earlier words that conflict, and how this design settles them

| You said | Against | Settled |
|---|---|---|
| "put everything for lines in a folder"; by survey "three layers, as the core" | "I do not want to correct picking in algorithms and then also in line" | Every algorithm, object and figure lives in the core, by its domain, even when only the line uses it. For example, `label_line` lives in `dispersion/picking/`, the windows in `acquisition/`, the sections in `grounds/` and `dispersion/`. The line holds only how a run applies them. |
| by survey, `runs/` as the line's top folder | the line now holds nothing but runs | `applications/line/` is the runs, without a `runs/` level (your call: question 2) |
| by survey, the line's section figures in the line's figures | figures beside the algorithms | Every figure lives in the core's `figures/`. The line saves its figures into its run. |
| "line … into sigpipe/applications/" | "sigpipe must stay the core and SDK" | No conflict once an application holds code only: no GUI, no choices, no bookkeeping. It is the SDK running a whole line. The repos stay the programs people use. |
| "the repos build their own specific pipelines" | "every processing … doable by code in sigpipe" | A repo's pipelines are choices written with sigpipe's steps (YAML presets, defaults). sigpipe runs them. |
| "algorithms by what they compute, then by method" (2026-12-06) | "stacking for dispersion images next to beamforming" | One more level comes first: the data they work on (the domain). Then what they compute, then a file per method. |

## Industrial

- **Architecture checked by a test.** `test_homogeneity.py` checks:
  - the layers' imports and the domains' order, so that no two domains import each other;
  - that the core never imports `applications/`.
- **One import path per name.** No re-exports: a package holds its docstring alone.
- **Each fact written once (Task 5b2).** A module's docstring says what it holds and what to call in it; a package's says what it is, without listing its files.
- **One rule for objects and algorithms (Task 5b2).** An object holds its data, its checks, its own file and its answers about itself by its own definition: a column's velocities at elevations, a ground's column at a position, a wavelet's samples. A new object made by a method with choices of its own is an algorithm: a grid's steps, a smoothing. A figure takes the computed object.
- **Not known is empty (Task 5b2).** A value the data do not give is None, never made up by a relation: an inversion's columns hold no densities (a curve tells their ratios at most), and what depends on the densities themselves (eigenfunctions, excitations, density kernels, shots) refuses such a column.
- **A program's own steps (Task 5b2).** A pipeline holds sigpipe's steps (`SigpipeStep`); a program's own steps join them in its own pipelines, `Pipeline[SigpipeStep | Mine]`, with no registry. The line application runs sigpipe's steps.
- **Heavy libraries only where used:**
  - torch (the `beamforming` extra), keras (the `silex` extra), Gmsh (the `fullwave` extra) and obspy (`io/`) are imported in the module that needs them, lazily;
  - SPECFEM2D is an outside program, installed by sigpipe's command;
  - a test imports the whole core without the extras, so a run that doesn't use them starts its workers without them.
- **The Rust crate holds the hot kernels.** Python holds the API, the checks and the rest. Code moves to Rust once a profile of a real run shows it dominates and the algorithm is settled.
- **Optimised by computing once:**
  - images are cached by content and code version;
  - measures are saved once beside their unit, and views read files;
  - records and windows run in parallel processes, one BLAS thread each;
  - records are float32.
- **Files:**
  - each object saves and loads itself (HDF5 arrays, JSON or YAML settings), written atomically, unknown keys refused;
  - a run records the versions of sigpipe and of its libraries.
- **Tests mirror the source tree.** For example, `tests/algorithms/dispersion/picking/test_peaks.py` tests `algorithms/dispersion/picking/peaks.py`.
  - Reference numbers are saved once (disba's).
  - One suite (SPECFEM2D's own runs left out unless `--slow`), pyright with 0 errors, ruff; the README's code and the SPECFEM2D guide's line run by `tests/test_docs.py`.

## What each repo keeps

It replaces the SDK design's "Around sigpipe", synthlines folded into PAC's Modeling page (the user, 2026-12-09):
- **PAC:** the GUI of MASW and of modeling (its Modeling page, which calls `applications/line/modeling.py`), its forms' presets and a new line's recipe, its bookkeeping (history, the curves' origin, changes, its writes' hold on a run's lock), its jobs, the chat; its image, which holds SPECFEM2D built by sigpipe's command.
- **PACo:** the workflow and the agent, its starting presets, its evaluation library: the synthetic lines' families and their truth (the curves with Q's effect), the scoring and the yardstick, what only tunes PACo. It decides from sigpipe's reports.
- **silex:** the training. It writes sigpipe's `SilexCard`.

## Approaches considered

- **Layers first, domains inside (this design).**
  - It is what you described: algos, objects, io, steps, the way to run.
  - It keeps today's layers, so each layer has one rule.
- **Domains first** (`sigpipe/dispersion/{objects, algorithms, figures, steps}`).
  - A domain's code would sit together.
  - But objects cross domains everywhere (an inversion's result holds velocity models and curves), so the domains would import each other anyway, and every import would change twice as much.
- **Only the algorithms re-sorted, objects flat.**
  - The least change.
  - But the layers would be sorted differently, and objects would stay unsorted.

## How we got there (done, 2026-12-08 and 2026-12-09)

- **5b, redone:**
  - every module moved to its place in the tree, by one script, with every repo's imports rewritten together;
  - then the moves of computing and drawing listed under the tree;
  - then the architecture test extended;
  - one commit per repo, the six suites green.
- **5c:** a line modeled by sigpipe (`model_line`, from synthlines' `make_line` and `write_run`). synthlines and PACo moved onto it.
- **5d:** synthlines computed nothing. A drawn section is painted by `grounds/`, and the meshes are checked by `forward/waveform/fullwave/`. synthlines was then folded into PAC's Modeling page (2026-12-09).
- **Then tasks 6–9 as planned.** The SDK design's "Layout" and the plan's tasks 5b–5d are rewritten from this document.

## Decided (your survey, 2026-12-08)

1. **Objects are sorted by domain**, like the other layers (`objects/records/stream.py`).
2. **The line's runs sit directly in `applications/line/`**, with no `runs/` level.
3. **My stopped move is set aside:** `git stash` in sigpipe, PAC, PACo and synthlines, and the upgrade script's imports put back. The move is redone from Task 5's commits.
4. **The 12 P2 curves** that PAC counted as hand-picked only because no picker was known are yours: 6 of mode 0 in `active_p2/20261130-211201-3e6e`, 6 of mode 1 in `passive_p2/20261130-213242-5f11` and `-213942-eb59`. Since Task 5, PAC counts a curve without a recorded change by hand as automatic. When your runs are converted (Task 8), the conversion records these 12 as changed by you, so they stay yours.
