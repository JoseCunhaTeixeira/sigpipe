"""sigpipe's pipelines: its algorithms as typed steps, chained.

- step.py: Step and EachStep, the bases of the steps.
- steps/: a step per algorithm, by what it computes: processing.py, imaging.py, picking.py,
  forward.py, inversion.py, modeling.py and noises.py (a line's records made and perturbed),
  seeds.py (their random draws), files.py (Save, Plot).
- pipeline.py: Pipeline, steps run in order, written and read as YAML; AnyStep, every step.
- presets/: sigpipe's line processings, a YAML file a mode (active, passive-active, passive).
- line/: a line's work, a profile run through a line's processing into a run's folder.
- figures/: every figure of sigpipe, a module a kind of object, and `figure`, which draws any of
  them by its kind (what the Plot step calls).
"""
