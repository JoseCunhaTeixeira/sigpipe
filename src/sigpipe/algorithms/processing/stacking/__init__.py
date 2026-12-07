"""Records stacked into one, sample by sample, a file per method.

- linear.py: their mean; call stack_linear.
- phase_weighted.py: their mean weighted by their phases' coherence (Schimmel and Paulssen,
  1997); call stack_phase_weighted, or stack_phase_weighted_given with the phases made before.
- root.py: their root stack (Schimmel and Paulssen, 1997); call stack_root."""
