# SPECFEM2D's shots

A ground's active shots are made by SPECFEM2D, the spectral-element code (viscoelastic P-SV),
sigpipe's one waveform forward model. The code is `algorithms.forward.waveform.fullwave`: `shots` (a
line's shots), `mesh` (their meshes, by Gmsh), `runs` (SPECFEM2D's runs, kept), `wavefields` (a
shot's waves over the section), `checks` (a drawing's grid and a shot's mesh checked), `programs`
and `installing` (SPECFEM2D found and built). The step is `pipelines.steps.forward.FullWaveShots`,
the settings `objects.forward.modeling.Specfem2D` (a line description's `specfem2d` section), and
each module's docstring says what it does. Installing SPECFEM2D (the tested release or another;
into the install command's folder, one's own or an image; for the CPU or a generation of NVIDIA's
GPUs), what its GPU runs and its cache: the README's Installation.

## A line from its file

A line's file (YAML, a `LineDescription`: its ground, receivers, shots, record, source, noise and
SPECFEM2D's settings, every key given) is made into a profile by three calls, as PAC's Modelling
page makes its lines:

```python
from pathlib import Path

from sigpipe.applications.line.modelling import model_line, read_description, write_line

description = read_description(Path("line.yaml"))  # the files it names read beside it
line = model_line(description, workers=4)  # each shot SPECFEM2D's, 4 runs at once
write_line(line, Path("lines/my_line"))  # a new or empty folder
```

The folder holds the profile its records make (`read_profile` reads it), the description, a copy
of each file it names and each run's mesh (`meshes/`): all that makes the line again. `model_line`
takes `on_progress` (told the runs done of their total) and `stop` (an event that stops it).

A run's key is the digest of every file it reads. A run kept is read, not run again, by a build of
its release and commit on its device (cpu or gpu): a rebuild of a release keeps its runs; another
release, another commit or the GPU runs them again; two builds of one release share them, so
comparing two such builds takes a cache each. A kept run is read through a build found: without
SPECFEM2D, nothing is read.

## The two geometries

`geometry` and `source_type` say what the data are: both are required, neither has a default.

- `plane_strain`: each shot is one run over the section around it, a line force across it. The
  section is the line's, lateral changes and all, and the records are a line source's: its body
  waves spread as 1/√r (a point source's as 1/r) and its surface waves not at all, falling by
  attenuation alone.
- `axisymmetric`: a ground the same all along the line, a vertical point force on the axis, the
  ground at distance r taken as rings around the shot: a point source's spreading, exact on a
  ground that is one column. A ground that changes along the line is refused (it is run in plane
  strain), and SPECFEM2D runs neither Stacey's condition nor a moment tensor there: an
  axisymmetric run takes a vertical force and C-PML.

A ground that is one column all along the line is run once for the shots at each depth: one run
holds every distance and depth their receivers need, a receiver read by its distance from the
shot, either side, the motion across the shot its mirror's as the source's waves mirror. A
drawing the same all along is run on itself, its lines where they are drawn.

## The other settings

- `absorbing_boundary`: the sides and bottom by C-PML (the default), or by Stacey's condition at
  the mesh's outer edges (plane strain only), the PML's elements then plain ones: faster, its
  edges sending back more (Validation), and the only boundaries a GPU runs.
- The attenuation is the line's, a medium's property: one quality factor, the shear Q of every
  layer. Viscoelastic where it is given, Qμ that Q and Qκ `bulk_quality_factor` (None: that Q
  too), by `standard_linear_solid_count` standard linear solids (3; 1 to 5) centred on 10 Hz (the
  source's f0); elastic where it is None, every Q SPECFEM2D's none (9999), a bulk one refused.
- `source_type`: a vertical force, or in plane strain a horizontal one or an explosion (the moment
  tensor Mxx = Mzz = 1).
- The places: each shot and receiver on the surface or at its depth below it (a line's
  `depths_m`): SPECFEM2D's source at its elevation (`source_surf = .false.`, `zs`), its stations at
  theirs, the source's elements no longer than its nearest station's distance.
- The record's quantity: SPECFEM2D records the vertical displacement, and a velocity or
  acceleration record is its derivative, taken on the run's record (its spectrum times (i2πf)^n):
  one run serves every quantity. SPECFEM2D's own velocity and acceleration are written a sample
  every few time steps, unfiltered, and what of them lies past the record's Nyquist frequency
  folds back into it.
- `par_file_entries`: any other Par_file entry, passed through as given; one the runs write
  themselves (`GPU_MODE` too: they set it from the build found) is refused where a run is
  prepared, one given twice when the settings are made.

## The records

A shot's force is the wavelet's causal half-integral and the record the ground's vertical
displacement, downward positive (SPECFEM2D's vertical force pushes down, its Uz points up), its
amplitude SPECFEM2D's own for a force of 1 N. A zero-phase wavelet (a Ricker, an Ormsby, a Klauder
or a sinusoid) runs from its onset, its `lead_time_s` before its time zero, its peak, and its
record is moved back by that lead: the shot's time is its peak's. A file's wavelet has its time
zero at t = 0, its samples before it its lead.

A run lasts the record's length from the time zero, then a tenth of that more (64 samples at
least) over which it tapers out, so that its waves end at 0 before they are differentiated and
delayed; the record is 0 after them.

## The mesh

Quads of 5 by 5 GLL points, made by Gmsh on the ground's own boundaries (a column's interfaces, a
section's steps, a drawing's regions, surface and water table), each element inside one region,
an element 5 points for each S wavelength at the wavelet's top frequency
(`points_per_wavelength`): `mesh`'s docstring says which boundaries it follows, how its elements
coarsen with depth and where its absorbing layers lie. SPECFEM2D reads the ground by the point
(`MODEL = gll`), each GLL point its region's density, Vp and Vs there (and Qκ, Qμ), so a graded
ground is meshed by its slowest S wave, not by its steps. A line written (`write_line`) holds each
run's mesh in `meshes/`: a picture of its elements by their Vs, and Gmsh's file (`gmsh
meshes/<run>.msh` opens it).

The time step is the mesh's stable one, 0.8 of its critical one (`STABLE_FRACTION`), or
`time_step_s` (refused above it). The C-PML is damped for the ground's slowest S wave, vpmax/vs_min
times less than SPECFEM2D's own (2 at least; or `pml_damping`): damped for its fastest P wave, it
grows without bound where the S waves are far slower. A run that grows at its end (its last tenth
twice as loud as each of the three before) is refused and never kept. Beside the axis, SPECFEM2D's
own axisymmetric C-PML grows weakly where its bottom C-PML meets the axis, in a column of equal
elements (about 4 % a period): the rows of an axisymmetric mesh's bottom C-PML are graded, from 0.6
to 1.4 of their mean, which holds it at 4 and 5 C-PML elements (at 6 it still grows, 8 times over
1.5 s). A plane-strain run, with no axis, dies away there.

A run costs about 3 µs per element and time step on one core (2.6 axisymmetric, 3.0 in plane
strain, on the validation's layer): the checks' `ELEMENT_STEP_COST_S`.

## A shot's waves

`shot_wavefield` runs the run that makes a shot's record, dumping its wavefield `frame_count`
times (SPECFEM2D's `output_wavefield_dumps`, of the record's quantity), its points' motion read
onto a regular grid, with the shot's record as the line's runs make it. Such a run is the shot's
own, never kept.

## Validation

`tests/algorithms/forward/waveform/fullwave/test_forward_fullwave_physics.py` (slow), the wavelet
5 to 50 Hz, Q 30, the three runs (axisymmetric, plane strain under C-PML and under Stacey's
condition), and `tests/applications/line/test_modelling_fullwave.py` (a small line's image,
axisymmetric). The truth is sigpipe's dispersion forward, exact for an elastic column. Measured on
2026-12-09, on Gmsh's meshes:

| | axisymmetric | plane strain | Stacey |
|---|---|---|---|
| **Layer** (5 m of Vs 150 over Vs 450), elastic, 48 receivers from 5 m: frequencies of 55 (14 to 50 Hz, three wavelengths fit) where the image's ridge is more than 2 % off the column's mode 0 | 0 | 2 | 2 |
| the largest deviation | 0.6 % | 21 % | 21 % |
| the largest deviation, attenuated (Q 30), from mode 0 with Q's effect (Kjartansson's constant Q) | 0.7 % | 0.8 % | 0.8 % |
| a mesh of 8 points a wavelength, twice as deep, attenuated: change of a trace (median) | 1.4 % | 4.5 % | 15 % |

The two frequencies plane strain misses (39.3 and 40 Hz; elsewhere it is within 1 %) are where a
sidelobe of the image, which weighs a plane-strain record's far traces as its near ones, clears
the picker's floor. The test holds the ridge to the share of frequencies `ridge_error` allows, one
bar for every geometry (5 %: 0, 2 and 2 of the 55 measured, 3.6 % at most) and the mesh change to
3 %, 5 % and 15 %.

Every run must die away however long it lasts: the layer and a thin stiff crust over a soft layer
to 2 s and 3 s, and the layer under a gentle hill (2 m high, 8 m wide), each tenth of the run's
RMS under the one before from the fourth, the last under 1e-3, 2e-3 and 1.5e-2 of the first's
(axisymmetric, plane strain, Stacey): its first-order condition sends back some of what reaches
the edges aslant, so Stacey's runs fall slower and a deeper mesh moves their bottom's echo. C-PML
stays the default; Stacey's condition is for a quick look.
