"""The petrophysical inversion: a soil column from mode 0's curve, by a Silex network.

- silex.py: a Silex model (SilexModel: its card, vocabulary and network, keras: the silex
  extra) and the inversion by it (inversion_silex).
- catalog.py: the Silex models bundled with sigpipe and what each was trained on, read without
  keras: a model chosen, and a curve checked against it, before one is loaded.
- bundled/: the Silex models bundled with sigpipe, a folder each.
"""
