# The old generator's shot references

Two clean shots of each of five short lines, made by PACo's first modal generator (`paco.synthetic`,
PACo commit 75e641f) before it was rewritten in synthlines and then moved here. The modal shots are held
to them (`test_forward_modal_shots.py`): the same traces within 1e-6 of their peak, the same surface windows
and the same arrivals.

- `shots.json`: each line's ground (its drawn `LineGround`, kept as numbers), receiver positions, shots
  (their positions and times), path step, sampling frequency, duration, wavelet and shot content.
- `<name>.npz`: each shot's `traces`, `surface_window` and `arrivals/<kind>`, under its record's name.
- `specs.json`: the old generator's specs (its own keys) and each receiver's column, which the drawn
  grounds are held to (`test_forward_families.py`: each column drawn again within 1e-12).

The lines: `varying` (a smoothly varying gradient under a water table, every wave), `fault` (steps across
a fault), `channel` (a stiff crust with a channel), `unchanged` (an inversion, unchanged along the line)
and `clean` (`varying`'s twin).
