# SPECFEM2D's shots

A ground's active shots are modeled by SPECFEM2D, the spectral-element code (viscoelastic P-SV),
sigpipe's one waveform forward model. The code is `algorithms.forward.waveform.fullwave`: `shots` (a
profile's shots), `mesh` (their meshes, free-form by Gmsh or in rows), `runs` (SPECFEM2D's runs,
kept), `wavefields` (a shot's waves over the section), `checks` (a drawing's grid, a shot's mesh and
the profile's cost checked), `programs` and `installing` (SPECFEM2D found and built). The step is
`pipelines.steps.forward.FullWaveShots`, the settings `objects.forward.modeling.Specfem2D` (a
profile description's `specfem2d` section), and each module's docstring says what it does.
Installing SPECFEM2D (the tested release or another; into the install command's folder, one's own or
an image; for the CPU or a generation of NVIDIA's GPUs), what its GPU runs and its cache: the
README's Installation.

## A profile from its file

A profile's file is YAML, a `ProfileDescription` (`applications.profile.modeling`): every section
but `noise` and `seed` is required, and in a section the keys the comments say; the others take the
values written here. This one, a column of three layers under 24 receivers, gives every key:

```yaml
ground:                       # one of five kinds, by its kind
  kind: column                # one column under every position
  column:                     # a VelocityModel, the top layer first, the half-space last (its
                              # thickness ignored): m, m/s and kg/m³
    thicknesses_m: [2.0, 3.5, 0.0]
    shear_velocities_m_per_s: [150.0, 250.0, 450.0]
    compressional_velocities_m_per_s: [300.0, 500.0, 900.0]
    densities_kg_per_m3: [1_800.0, 1_900.0, 2_000.0]
    position: {x_m: 0.0, y_m: 0.0, z_m: 0.0}
  # kind: changing, a ground that changes along the profile: its `ground`, a ProfileGround (its two
  #   columns, left and right, the change between them, none, varying, fault or channel, from
  #   change_start_m to change_end_m, and its smooth variation)
  # kind: grid (a VelocityGrid's HDF5 file), section (a VelocitySection's JSON) or drawing (a
  #   Drawing's JSON: its surface, interfaces, layers, shapes and water table, meshed as drawn):
  #   its `path`,
  #   relative to this file or absolute
quality_factor: 30.0          # required: the shear Q of every layer, which SPECFEM2D's standard
                              # linear solids model at 10 Hz; null: an elastic profile
receivers:                    # positions_m, or count and spacing_m; null: none placed yet (the
                              # profile described, not modeled)
  positions_m: null           # each receiver's x (m), increasing
  count: 24                   # or this many, spacing_m apart from x = 0
  spacing_m: 2.0              # (m) placed: their gaps' median unless given (the end shots' unit)
  depths_m: null              # each one's depth below the surface where it stands (m); null: on it
shots:                        # the two end shots, always, and
  every: null                 # a shot each `every` receivers inside the profile
  between: false              # or every shot between receivers, half-way through their gap
  end_spacing_count: null     # the end shots this many spacings out (between receivers, half a
                              # spacing less); null: 1 to 10, drawn for each end
  positions_m: null           # or each shot's x (m), in order ([]: none placed yet)
  times_s: null               # each shot's time in its record (s); null: its trigger error
  depths_m: null              # with positions_m, each shot's depth below the surface (m); null:
                              # each on it
record:                       # every key required
  duration_s: 1.5             # (s), from time 0
  sampling_frequency_hz: 1_000.0
  quantity: displacement      # the ground's vertical displacement, velocity or acceleration
source:
  wavelet: {kind: band, min_frequency_hz: 4.0, max_frequency_hz: 80.0}
  # a blow's band (Hz), its arrivals at its onset; or zero phase, its arrivals at its peak:
  # {kind: ricker, peak_frequency_hz: 30.0}
  # {kind: ormsby, rise_start_frequency_hz: 4.0, rise_end_frequency_hz: 8.0,
  #  fall_start_frequency_hz: 60.0, fall_end_frequency_hz: 80.0, pulse_duration_s: 0.4}
  # {kind: klauder, start_frequency_hz: 4.0, end_frequency_hz: 80.0, sweep_duration_s: 8.0,
  #  taper_duration_s: 0.25, pulse_duration_s: 0.4}, a sweep's correlation
  # {kind: sinusoid, frequency_hz: 30.0, cycle_count: 3.0}, under a Hann window
  # {kind: file, path: wavelet.txt}, two columns, time (s) and amplitude, its time zero t = 0
noise:                        # nothing unless it says
  snr_db: 20.0                # white noise this far under each record's level (dB); null: none
  min_frequency_hz: null      # or in this band (Hz): both or neither, with snr_db
  max_frequency_hz: null
  burst_count: 0              # in each record
  spike_count: 0
  bad_traces: []              # [kind, receiver from 0] each: ringing, reversed, clipped or dead
  min_trigger_error_s: 0.0    # the range each shot's trigger error is drawn in (s)
  max_trigger_error_s: 0.0
  clean: false                # true: none of these, every shot at time 0 (the profile's clean twin)
  draw: 0                     # another number draws the noise, bursts and spikes anew
specfem2d:                    # SPECFEM2D's settings (Specfem2D: the geometries, the other settings)
  geometry: plane_strain      # required: plane_strain or axisymmetric
  source_type: vertical       # required: vertical, or in plane strain horizontal or explosion
  absorbing_boundary: c-pml   # or stacey, in plane strain; or none (free edges)
  bulk_quality_factor: null   # Qκ; null: the profile's Q
  standard_linear_solid_count: 3
  points_per_wavelength: 5.0
  meshing: free               # or rows, in plane strain (The mesh)
  time_step_s: null           # (s) null: the mesh's stable one
  pml_element_count: 4
  max_pml_stretching: 5.0
  pml_damping: null           # null: vpmax/vs_min times less than SPECFEM2D's, 2 at least
  par_file_entries: []        # any other Par_file entry, [name, value] each
seed: 0                       # every random part draws from it
```

Its profile is modeled by three calls, as PAC's Modeling page models its profiles:

```python
from pathlib import Path

from sigpipe.applications.profile.modeling import (
    check_profile,
    model_profile,
    read_description,
    write_modeled_profile,
)

if __name__ == "__main__":  # the meshing's worker processes need this guard
    description = read_description(Path("profile.yaml"))  # the files it names read beside it
    for check in check_profile(description, workers=4).checks:  # its meshes, its time on 4 cores
        print(f"{check.name} {check.verdict}: {check.found}")
    profile = model_profile(description, workers=4)  # each shot SPECFEM2D's, on 4 cores
    write_modeled_profile(profile, Path("profiles/my_profile"))  # a new or empty folder
```

The folder holds the profile its records make (`read_profile` reads it), the description
(`profile.yaml`), what the profile drew (`drawn.json`: each shot's record, place, time and receivers
left out, each bad trace), a copy of each file the description names (`model/`) and each run's mesh
(`meshes/`): all that models the profile again. `model_profile`
takes `on_progress` (told the runs done of their total) and `stop` (an event that stops it).

A profile's runs share the cores given (`workers`): its shots are meshed that many at once, and its
runs modeled a core each, as many at once as cores, in rounds. Where SPECFEM2D is built with Open
MPI (`python -m sigpipe.specfem2d check` says it), the runs past the last full round are split over
the cores instead, each on its share of them (13 runs on 11 cores: 11 a core each, then two runs on
6 and 5; 6 runs on 11 cores: five on 2, one on 1): fewer runs than cores still take every core.
sigpipe's build fixes SPECFEM2D's C-PML under attenuation (`build.sh` says how): its edge points
read relaxation rates it sets at the corners alone, unset where an edge comes first (on sigpipe's
meshes too), a NaN among them stopping the run at its start. A split run that stops at its start (a
build without the fix) is run again, then on one core, warned. A split run's records and waves are
one process's but for float32's rounding, summed in another order (within 1e-5 of their peak; its
waves' velocity within 4e-4, which shows the time steps' rounding more). `check_profile` checks a
profile before `model_profile` models it (a `ProfileCheck`): a drawing's grid first (every cell
under its surface holds ground; where one does not, nothing more), then every run meshed as
`model_profile` meshes it, its resolution, its elements' shapes, its time step and its edges
checked, each check holding, warning or failing and naming the shots of the runs it fails in; then,
where `timed`, how long `model_profile` takes on the cores given: each round's layout tried for a
few hundred steps, reading SPECFEM2D's own clock, the runs kept left out (`ModelingTime`: the
meshing's time, each round's, the whole, and whether Open MPI split its runs), warning past an hour
(`LONG_MODELING_S`), how its runs share the cores and how long their meshing took said in the
check's `details`; where the time step fails, the runs would be unstable: not tried, the time not
measured. It tells its progress twice, each the done of a total: its runs meshed (`on_progress`),
then its trials (`on_timing`).

A run's key is the digest of every file it reads. A run kept is read, not run again, by a build of
its release and commit on its device (cpu or gpu): a rebuild of a release keeps its runs; another
release, another commit or the GPU runs them again; two builds of one release share them, so
comparing two such builds takes a cache each. A kept run is read through a build found: without
SPECFEM2D, nothing is read.

## The two geometries

`geometry` and `source_type` say what the data are: both are required, neither has a default.

- `plane_strain`: each shot is one run over the section around it, a line force across it. The
  section is the profile's, lateral changes and all, and the records are a line source's: its body
  waves spread as 1/√r (a point source's as 1/r) and its surface waves not at all, falling by
  attenuation alone.
- `axisymmetric`: a ground the same all along the profile, a vertical point force on the axis, the
  ground at distance r taken as rings around the shot: a point source's spreading, exact on a
  ground that is one column. A ground that changes along the profile is refused (it is run in plane
  strain), and SPECFEM2D runs neither Stacey's condition nor a moment tensor there: an
  axisymmetric run takes a vertical force, and C-PML or free edges.

A ground along the whole profile that is one column all along is run once for the shots at each
depth: one run holds every distance and depth their receivers need, a receiver read by its
distance from the shot, either side, the motion across the shot its mirror's as the source's waves
mirror. A drawing is the model the user framed: in plane strain each of its shots is one run over
the frame whole, its absorbing layers at the frame's sides and bottom, the ground the same all
along or not. Spun about its shots (axisymmetric), a drawing the same all along is run once for the
shots at each depth, out to the frame's end farthest from any of them, on itself, its lines where
they are drawn.

## The other settings

- `absorbing_boundary`: the sides and bottom by C-PML (the default), a layer past them, or by
  Stacey's condition on them (plane strain only), with no layer: faster, its edges sending back
  more (Validation); or none, free edges, which reflect every wave that reaches them (in either
  geometry). Without C-PML, the domain ends where its layer would begin: a drawing's model's
  sides, the depth the waves need. Its shots are then each a run in plane strain (a folded run's
  other side is C-PML's layer, from an element past its shot), and spun about them, free edges
  stand at the model's end farthest from each shot, the shots as far from it sharing a run. A
  GPU runs Stacey's and free edges, in plane strain.
- The attenuation is the profile's, a medium's property: one quality factor, the shear Q of every
  layer. Viscoelastic where it is given, Qμ that Q and Qκ `bulk_quality_factor` (None: that Q
  too), by `standard_linear_solid_count` standard linear solids (3; 1 to 5) centred on 10 Hz (the
  source's f0); elastic where it is None, every Q SPECFEM2D's none (9999), a bulk one refused.
- `source_type`: a vertical force, or in plane strain a horizontal one or an explosion (the moment
  tensor Mxx = Mzz = 1).
- The places: each shot and receiver on the surface or at its depth below it (a profile's
  `depths_m`): SPECFEM2D's source at its elevation (`source_surf = .false.`, `zs`), its stations at
  theirs, the source's elements no longer than its nearest station's distance. A receiver at a
  shot's point (its place and depth, each within `POSITION_MARGIN_M`: `mesh.at_source_point`),
  where the waves are singular, is left out of that shot's record: its trace there zeros, the
  drawn shot saying so (`DrawnShot.left_out_receiver_indices`). One straight above or below a
  buried shot records in plane strain; the axisymmetric mesh refuses it, its axis holding no
  station.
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

Quads of 5 by 5 GLL points on the ground's own boundaries (a column's interfaces, a section's
steps, a drawing's surface, its interfaces where no shape covers them, its shapes' outlines and
its water table), each element on one side of every boundary, an element 5 points for each S
wavelength at the wavelet's top frequency (`points_per_wavelength`), meshed one of two ways
(`meshing`):

- `free` (the default): free-form, by Gmsh, which follows any boundary: a drawn shape, a circle, a
  lens, a layer that pinches out.
- `rows`, in plane strain only: straight columns, each element's sides upright, its rows along
  the boundaries, which must each run across the ground one under the other (layers, faults,
  channels, a section's columns); a closed one, one that folds back, or two that meet are refused,
  the free-form mesh named. Its elements are as long as the points a wavelength allow (Gmsh's
  mostly shorter) and no more aslant than its boundaries: most often several times cheaper to run
  (1.7 to 8.2 times on the tests' grounds, 2.9 the median; 3.6 times over PACo's library of 180
  profiles), as accurate on what was measured (Validation). A column is as narrow as the narrowest
  place it crosses needs and a band's rows as thin as its thinnest place: a tightly bent boundary
  (12 columns to a full turn) or a layer that thins narrows them all along, and such grounds can
  cost more in rows (12 of the library's profiles, up to 6 times). The profile's cost check tells
  both. An axisymmetric run is meshed free-form: in rows, the source's column, as narrow as the
  nearest station is near, would run straight down the axis into the bottom C-PML, where SPECFEM2D's
  axisymmetric C-PML grows (below).

`mesh`'s docstring says which boundaries each follows, how its elements coarsen with depth and
where its absorbing layers lie. SPECFEM2D reads the ground by the point
(`MODEL = gll`), each GLL point its region's density, Vp and Vs there (and Qκ, Qμ), so a graded
ground is meshed by its slowest S wave, not by its steps. A profile written
(`write_modeled_profile`) holds each run's mesh in `meshes/`: the run's mesh itself
(`MeshedRun.load("meshes/<run>.hdf5")` reads it), a picture of its elements by their Vs, and Gmsh's
file (`gmsh meshes/<run>.msh` opens it).

The time step is the mesh's stable one, 0.8 of its critical one (`STABLE_FRACTION`), or
`time_step_s` (refused above it). The C-PML is damped for the ground's slowest S wave, vpmax/vs_min
times less than SPECFEM2D's own (2 at least; or `pml_damping`): damped for its fastest P wave, it
grows without bound where the S waves are far slower. A run that grows at its end (its last tenth
twice as loud as each of the three before) is refused and never kept. Beside the axis, SPECFEM2D's
own axisymmetric C-PML grows weakly where its bottom C-PML meets the axis, in a column of equal
elements (about 4 % a period): the rows of an axisymmetric mesh's bottom C-PML are graded, from 0.6
to 1.4 of their mean, which holds it at 4 and 5 C-PML elements (at 6 it still grows, 8 times over
1.5 s). A narrower column grows the faster: meshed in rows, a stiff crust's run (stations from 1 m,
the column on the axis 1 m wide) grew 47 times over 3 s, and faster with thinner C-PML rows (77
times with 8 rows, blown up with 16); its stations from 2 m (a column 1.5 m wide), it died away, as
free-form's (3 m). A plane-strain run, with no axis, dies away there.

What a run costs on one core is its elements' cost at each time step (`checks.run_cost_s`, the costs
`ELEMENT_STEP_COSTS_S`): with attenuation, 0.95 µs a plain element and 6.0 µs a C-PML element, which
updates memory variables of its own too; elastic (no quality factor, SPECFEM2D's attenuation off),
0.55 and 1.9 µs. Under Stacey's condition or with free edges, no element is C-PML's. Timed on
seven of the library's profiles (their first runs, each alone at two lengths, its fixed cost a few
seconds at most; three standard linear solids), with their Q, elastic and with Stacey's edges,
these costs give each plane-strain run within 3.5 %, where one cost of 3 µs an element was 29 %
under to 6 % over; axisymmetric runs take 5 to 12 % more. Where a profile's modeling warns, its
first run is meshed the other way too (in plane strain; `checks.other_meshing_speedup`): what a
record's sample costs each mesh says how many times faster that meshing would make each run, told
where it is 1.1 times faster at least, not where it cannot mesh the ground.

## A shot's waves

`model_profile` given a `frame_count` and `on_waves` makes each run dump its wavefield that many
times (SPECFEM2D's `output_wavefield_dumps`, of the record's quantity) and hands each run's waves to
`on_waves` with its mesh once the runs are done: its points' motion read onto a regular grid over
its section from its shot (a run that models the shots at a depth: its one side, joined to its
mirror), at their times from the run's start (`run_wavefield`). A shot's waves are its run's at its
place and its time in its record (`shot_waves`): the shots a run models share them. The dumps change
no record, but a run with them reads other files than one without: asked with waves, a profile's
runs are run once more. A run with waves is kept with its dumps (`<key>.frames.npz` beside its
seismograms); the dumps kept are trimmed to 2 GiB after each call (`MAX_KEPT_FRAMES_BYTES`), the
least recently used first, their runs with them. `shot_run_waves` runs one shot's run alone
with its waves, as the profile's modeling runs it: for a profile modeled without them.

## Validation

`tests/algorithms/forward/waveform/fullwave/test_forward_fullwave_physics.py` (slow), the wavelet 5
to 50 Hz, Q 30, the three runs (axisymmetric, plane strain under C-PML and under Stacey's condition)
and plane strain in rows, and `tests/applications/profile/test_modeling_fullwave.py` (a small
profile's image, axisymmetric). The truth is sigpipe's dispersion forward, exact for an elastic
column. Measured on 2026-12-09, on Gmsh's meshes (Stacey's on 2026-12-13, its profile drawn as its
model, 20 m past its shot and its last receiver: its edges on the model's sides, where a finer mesh
leaves them):

| | axisymmetric | plane strain | Stacey |
|---|---|---|---|
| **Layer** (5 m of Vs 150 over Vs 450), elastic, 48 receivers from 5 m: frequencies of 55 (14 to 50 Hz, three wavelengths fit) where the image's ridge is more than 2 % off the column's mode 0 | 0 | 2 | 2 |
| the largest deviation | 0.6 % | 21 % | 21 % |
| the largest deviation, attenuated (Q 30), from mode 0 with Q's effect (Kjartansson's constant Q) | 0.7 % | 0.8 % | 0.8 % |
| a mesh of 8 points a wavelength, twice as deep, attenuated: change of a trace (median) | 1.4 % | 4.5 % | 0.4 % |

The two frequencies plane strain misses (39.3 and 40 Hz; elsewhere it is within 1 %) are where a
sidelobe of the image, which weighs a plane-strain record's far traces as its near ones, clears
the picker's floor. The test holds the fraction of the frequencies whose ridge is off
(`tests/ridges.py`'s `ridge_error`) to 5 %, one bar for every geometry (0, 2 and 2 of the 55
measured, 3.6 % at most), and the mesh change to 3 % axisymmetric and 5 % in plane strain. On the
layer itself, no model drawn, Stacey's edges stand an element past the profile's ends and their
echoes reach the near traces: 4 of the 55 frequencies off, and the finer mesh, which moves those
edges, changes the nearest trace by a fifth of the record's peak (the bar a tenth).

Meshed in rows at the same 5 points a wavelength, in plane strain, the layer's image is as near
its mode as free-form's (2 frequencies off, at the sidelobe), a finer, deeper mesh moves its
records as much (4.5 % the median trace, 2.8 % of the record's peak at most), and a library
profile's images lie within 0.4 % of free-form's at every frequency, its traces within 2 % of the
record's peak.

Soils under a water table (`tests/algorithms/forward/waveform/fullwave/test_forward_fullwave_soil_drawing.py`,
slow): 6 m of sigpipe's sand over a rock of Vs 800, the table level 2 m down, the sand's Vp from
520 m/s over it to 1,670 m/s under it, each element graded by the rock physics at its points. In
plane strain, the image's ridge lies within 2 % of the drawing's exact column's mode 0 at all 32
frequencies where three wavelengths fit, and off the same sand's dry curve at 15 of them: SPECFEM2D
images the table. Axisymmetric, SPECFEM2D's C-PML grew on this wet sand: the record died away until
1.15 s, then grew 13 times by 1.5 s at every station, and was refused as a run that grows is.

Every run must die away however long it lasts: the layer and a thin stiff crust over a soft layer
to 2 s and 3 s, and the layer under a gentle hill (2 m high, 8 m wide), each tenth of the run's
RMS under the one before from the fourth, the last under 1e-3, 2e-3 and 1.5e-2 of the first's
(axisymmetric, plane strain, Stacey): its first-order condition sends back some of what reaches
the edges aslant, so Stacey's runs fall slower. C-PML stays the default; Stacey's condition is for
a quick look.
