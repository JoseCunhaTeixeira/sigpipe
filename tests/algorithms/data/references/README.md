# The modal shots' references

Two clean shots of each of five short lines, on the grounds and shots of PACo's first modal
generator (`paco.synthetic`, PACo commit 75e641f), made again by sigpipe's modal generator once
each mode's amplitude came from its eigenfunctions (plan 2b, Task 5). Until then they were the
first generator's own shots, which the rewrite was held to. The modal shots are held to them
(`test_forward_modal_shots.py`): the same traces within 1e-6 of their peak (kept as float32), the
same surface windows and the same arrivals. The arrivals are still the first generator's.

- `shots.json`: each line's ground (its drawn `LineGround`, kept as numbers), receiver positions,
  shots (their positions and times), path step, sampling frequency, duration, wavelet and shot
  content.
- `<name>.npz`: each shot's `traces`, `surface_window` and `arrivals/<kind>`, under its record's
  name.
- `specs.json`: the first generator's specs (its own keys) and each receiver's column, which the
  drawn grounds are held to (`test_forward_families.py`: each column drawn again within 1e-12).

The lines: `varying` (a smoothly varying gradient under a water table, every wave), `fault` (steps
across a fault), `channel` (a stiff crust with a channel), `unchanged` (an inversion, unchanged
along the line) and `clean` (`varying`'s twin).
