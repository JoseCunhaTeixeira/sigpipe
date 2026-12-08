"""sigpipe: seismic objects, the algorithms that make one from another, their figures and files,
the steps that chain them into pipelines and the way to run them (the core), and the
applications that apply them to one use by code. Every layer is sorted by the same domains, in
import order: acquisition, records, dispersion, beams, grounds, forward, inversion, measures.

- objects/: the data, an object per concept, each saving and loading itself.
- io/: the world's formats read into objects: seismic files, a profile's folder, text people
  write.
- algorithms/: an object made of others, by domain, then by what is computed, a file per method
  (sigpipe-core's Rust kernels beneath).
- figures/: each object's figure, by domain.
- pipelines/: the algorithms as typed steps, chained into a Pipeline written as YAML.
- running/: the way to run: a stop between tasks, threads and workers, work shared by a pool,
  staged writes committed or undone, a cache, file locks.
- applications/: the core's steps applied to one use, by code: a line's runs.
- specfem2d.py: SPECFEM2D installed and checked on the command line
  (python -m sigpipe.specfem2d).
"""
