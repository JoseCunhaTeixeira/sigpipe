"""The forward models: what a ground gives, by what is modelled, then from which ground or by
which method; inversion/ mirrors them. A file per method: each function is imported from its file.

- dispersion/: a column's surface waves: its curves, eigenfunctions and kernels.
- waveform/: a ground's records, by method, and what a line adds to them.
- families.py: grounds drawn at random for synthetic lines, each with its fundamental mode on
  the modal grid: a layered ground of a family (Family, draw_ground), a smooth variation along a
  line (draw_variation) and a line's ground along it, unchanged, varying, with a fault or a
  channel, under a water table or dry (draw_line_ground).
"""
