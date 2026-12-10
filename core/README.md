# sigpipe-core

sigpipe's compiled core, in Rust:

- Rayleigh- and Love-wave dispersion curves of layered models, their phase and group velocities:
  surf96's period equations (Computer Programs in Seismology, R. B. Herrmann), their roots
  counted up from the bottom at each period, root n being mode n, and refined by Illinois'
  regula falsi (`mode_curves`), or on request bisected until no float lies between its bounds (a
  sensitivity kernel's precision); the samplers' forward model (`predicted_velocities`, each curve
  its own wave's mode, its phase or group velocities, on `located_curves`) locates each root from
  those at the period before instead: the same below the half-space's shear velocity but
  where a Rayleigh mode's branch folds back, which took a high Vp/Vs with a deep drop of the
  shear velocity (the seismic inversion's Vp follows Vs by 1.77), and a higher mode may differ at
  or above a slower half-space's shear velocity. A group velocity is exact, from the mode's
  energy integrals at its root (Aki and Richards §7.4), for solid layers, none where the mode is
  not below the half-space's shear velocity;
- each mode's eigenfunctions at a period, as CPS's sregn96 and slegn96 compute them
  (`eigenfunctions`): its displacements and stresses at each layer's top, for solid layers; and
  its energy integrals (`energy_integrals`), each layer the motion reaches integrated by
  Gauss-Legendre's points, the half-space in closed form;
- the same curves by the thin-layer method (Kausel's matrices, every mode at once by the inertia
  of a banded symmetric matrix, `thin_layer_curves`): a check of that count, blind as any count of
  the modes below a velocity to a pair of roots where a mode's branch folds back;
- the seismic inversion's two samplers, on curves of every kind, one of each wave, velocity type
  and mode: reversible-jump chains with parallel tempering, and DREAM(ZS);
- the phase-shift transform's delay and sum.

The dispersion functions take, compute in and give SI units (m, m/s and kg/m³, periods in s),
each quantity named with its unit (`thicknesses_m`, `shear_velocities_m_per_s`,
`densities_kg_per_m3`, `periods_s`), on any float array, each kind named (`wave_type="rayleigh"`
or `"love"`, `velocity_type="phase"` or `"group"`). `sigpipe_core.pyi` says what each takes.
sigpipe's algorithms call it: `forward/dispersion/seismic.py` (a soil column's curves through it
too), `inversion/dispersion/seismic/`'s `mcmc.py`, `transdimensional.py` and `dream.py`, and
`dispersion/imaging/phase_shift.py`.

## Installing

Prebuilt wheels, built on Python's stable ABI: one per platform for CPython 3.10 and later, on
Linux (x86_64, aarch64), Windows (x64) and macOS (Apple Silicon, Intel). They are published on
sigpipe's index, which sigpipe's `pyproject.toml` names; uv reads it from there when PAC, PACo or
silex install sigpipe from git, so no Rust toolchain is needed. Elsewhere pip and uv
build the source distribution, which needs Rust (rustup.rs).

## Releasing

`.github/workflows/core-wheels.yml` builds the wheels when a tag `core-v<version>` is pushed,
the version being that of `Cargo.toml` and `pyproject.toml`:

```
git tag core-v0.1.0 && git push origin core-v0.1.0
```

They go to a GitHub Release and to the PEP 503 index on sigpipe's GitHub Pages
(https://josecunhateixeira.github.io/sigpipe/simple/, from the `gh-pages` branch). sigpipe's
`pyproject.toml` then asks for that version, and `uv lock` takes it.

## Developing

With a Rust toolchain, from sigpipe's folder:

```
uv sync
uv pip install ./core          # this checkout's core, over the released one
uv run --no-sync pytest        # --no-sync keeps this checkout's core
cargo test --manifest-path core/Cargo.toml   # the core's own tests
```

## License

MIT ([LICENSE](LICENSE)), except `src/surf96.rs`, under the BSD 3-Clause License of the code it
derives from ([LICENSE-BSD-3-Clause](LICENSE-BSD-3-Clause)).
