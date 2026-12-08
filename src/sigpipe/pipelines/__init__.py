"""sigpipe's pipelines: its algorithms as typed steps, chained.

- step.py: Step and EachStep, the bases of the steps.
- steps/: a step per algorithm, a module per domain; files.py's Save and Plot.
- pipeline.py: Pipeline, steps run in order, written and read as YAML; AnyStep, every step.
- seeds.py: the random draws of a line's parts, a stream each.
"""
