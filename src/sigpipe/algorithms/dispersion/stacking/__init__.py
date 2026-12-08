"""Dispersion images stacked into one, a file per method, on the axes, the wave and the velocity
type they share.

- entropy.py: their energies weighted by how sharp each image's ridge is; call
  stack_images_ridge_entropy (stack_ridge_entropy: with each image's weight and entropy).
- linear.py: their energies' mean; call stack_images_linear.
- root.py: their energies' root mean; call stack_images_root.
- stacked.py: what every stack is made on: the first image, each checked to stack with it
  (stack_reference), and the stack of given energies (stacked_image)."""
