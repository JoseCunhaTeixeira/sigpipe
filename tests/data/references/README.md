# The modal shots' references

Two clean shots of each of five short lines, on the grounds and shots of PACo's first modal
generator (`paco.synthetic`, PACo commit 75e641f). They were the first generator's own shots, which
the rewrite was held to, until sigpipe's modal generator made them again once each mode's
amplitude came from its eigenfunctions (plan 2b, Task 5); the four lines that vary were made again
once a varying line kept each layer's drawn density (plan 4, Task 5b2), and `unchanged`'s traces
once the core computed in SI (plan 4, Task 5b3: its roots, each within the core's TOLERANCE, moved
them by up to 1.6e-6 of their peak, the surface windows and arrivals the same). The modal shots
are held to them (`test_forward_modal_shots.py`): the same traces within 1e-6 of their peak (kept
as float32), the same surface windows and the same arrivals. The arrivals are still the first
generator's.

- `shots.json`: each line's ground (its drawn `LineGround`, kept as numbers), receiver positions,
  shots (their positions and times), path step, sampling frequency, duration, wavelet and shot
  content.
- `<name>.npz`: each shot's `traces`, `surface_window` and `arrivals/<kind>`, under its record's
  name.
- `specs.json`: the first generator's specs (its own keys) and each receiver's column, which the
  drawn grounds are held to (`test_forward_families.py`: each column drawn again within 1e-12);
  a varying line's densities its layers' own as drawn, where the first generator scaled them with
  the velocities to the power 1/4. Its mode 0 under three spans, re-pinned with them, is
  synthlines' to check (its `tests/data/references`, the same file).

The lines: `varying` (a smoothly varying gradient under a water table, every wave), `fault` (steps
across a fault), `channel` (a stiff crust with a channel), `unchanged` (an inversion, unchanged
along the line) and `clean` (`varying`'s twin).
