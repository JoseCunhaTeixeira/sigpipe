"""sigpipe's figures: each object's figure, objects in, a figure out (what the Plot step draws),
by domain, and what they share.

- records.py: a gather, each trace a wiggle at its receiver's position; each trace's amplitude
  spectrum by its receiver's position; a passive window's segments by their f-k ratio, kept or
  not.
- dispersion.py: a dispersion image with the curves picked and modelled over it; curves alone; a
  line's curves as a pseudo-section; the picked curves against those a model gives back.
- beams.py: a beam's powers over its plane and stations.
- grounds.py: shear velocity profiles; soil columns; a line's section of a quantity of its
  models, its velocity section, its soils and coordination numbers, its rock physics.
- inversion.py: an inversion's fit and kept models; a window's figure of it; its chains and the
  kept models' marginals; the line's inversions at a glance; a window's picked curve and its
  soil column.
- sections.py: a line's sections stacked over position and elevation (SectionPanel).
- style.py: what the figures share: sizes, colours, labels, and `save_figure`.
"""
