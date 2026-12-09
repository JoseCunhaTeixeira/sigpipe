"""A window's dispersion images stacked into one: their energies weighted by how sharp each
image's ridge is; call stack_images_ridge_entropy (stack_ridge_entropy: with each image's weight
and entropy)."""

import numpy as np

from sigpipe.algorithms.dispersion.stacking.stacked import stack_reference, stacked_image
from sigpipe.objects.dispersion.dispersion import DispersionImage

# Added to a probability inside its log: log(0) avoided for an exactly-empty bin, no other moved.
LOG_EPSILON = 1e-12
# A column is empty under this fraction of its image's largest energy (outside the band its
# acquisition excites): left out of the image's mean entropy.
EMPTY_COLUMN_FRACTION = 1e-9
# Ridge entropies closer than this are equal (float noise): the batch's spread (its median
# absolute deviation) is floored by it before the entropies are standardized against it.
ENTROPY_MARGIN = 1e-12


def stack_ridge_entropy(
    images: list[DispersionImage],
    *,
    weight_sharpness: float = 5.0,
) -> tuple[DispersionImage, np.ndarray, np.ndarray]:
    r"""Stack images' `energies` with weights favoring images whose energy, at each
    frequency, sits in a sharp, well-defined ridge over velocity rather
    than smeared broadly across it -- a proxy for "how confidently does
    this image see a dispersion curve" that doesn't need to know the
    curve itself. Companion to `stack_images_linear`/`stack_images_root` in this same
    package: those combine energies with a fixed formula, this estimates a
    per-image quality first and stacks with weights favoring the better
    ones.

    Per image, per frequency column f (after clipping negatives to 0):

        p(v|f) = I(v,f) / sum_v I(v,f)
        H(f)   = -sum_v p(v|f) * log(p(v|f) + eps)
        H_norm(f) = H(f) / log(Nv)                    (Nv = len(vs))

    A column with no energy at all has no defined p(v|f) (0/0) and is
    *excluded* from the per-image average rather than folded in at
    maximum entropy -- see "Deviations from the literal spec" below.
    The per-image ridge entropy is the mean of H_norm(f) over the
    remaining (non-empty) columns:

        H_ridge = mean_{f: column f non-empty} H_norm(f)

    Weights are then a softmax-like function of H_ridge -- see
    "Deviations" for why this isn't literally `exp(-weight_sharpness * H_ridge)` --
    normalized to sum to 1, and the stack is their weighted sum of the
    *original* (unclipped) energies:

        stack = sum_i w_i * energies_i

    Returns `(stacked_image, weights, ridge_entropies)`: `weights` and
    `ridge_entropies` are 1D arrays parallel to `images`, for
    diagnostics (which images the stack effectively leaned on, and why).
    `stack_images_ridge_entropy` below discards these two and returns just
    the `DispersionImage`, as `stack_images_linear` and `stack_images_root`
    do: the stack a pipeline's step gives.

    Deviations from the literal ridge-entropy-weighting spec, and why
    ----------------------------------------------------------------
    1. Empty frequency columns are *excluded* from H_ridge's average,
       not forced to H_norm=1 (maximum entropy). A column can be
       genuinely empty just because it sits outside the excitation
       bandwidth of a particular acquisition -- that says nothing about
       how *sharp* the image's real ridge is within the band it does
       have energy in. Forcing empty columns to maximum entropy would
       penalize an image for having a narrower excited band than another
       image in the same stack, which has nothing to do with the ridge
       quality this is meant to weight. "Empty" is judged relative to the
       image's own peak amplitude (`EMPTY_COLUMN_FRACTION`), not an absolute
       threshold, since the `energies` scale isn't fixed across
       acquisitions.

    2. Weights are computed from H_ridge *standardized against the
       batch being stacked* -- `z_i = (H_ridge_i - median) / (MAD + ENTROPY_MARGIN)`
       (median/MAD, not mean/std, for robustness to one unusually
       good-or-bad image skewing the reference scale) -- then
       `w_i = exp(-weight_sharpness * z_i)`, instead of `exp(-weight_sharpness * H_ridge_i)` on
       the raw, un-standardized value. The raw version makes `weight_sharpness`'s
       effect depend on where H_norm's absolute values happen to fall for
       a particular rig/geometry/noise floor -- the same weight_sharpness could be
       nearly a no-op for one dataset and nearly winner-take-all for
       another, with no way to tell from weight_sharpness alone. Standardizing first
       makes weight_sharpness control *relative* separation between better- and
       worse-than-typical images in the current batch specifically, which
       is the only thing it can be sensibly tuned against without
       re-deriving a good weight_sharpness per dataset.

    Critical review -- biases and weaknesses of ridge entropy itself
    -----------------------------------------------------------------
    - Multi-mode bias: a frequency where two modes (e.g. Rayleigh modes 0
      and 1) both carry real energy has its energy legitimately split
      across two velocities, which *raises* H(f) relative to a
      single-mode column -- even though the multi-mode image may be the
      more physically complete one. Ridge entropy alone can't distinguish
      "confidently split between two real modes" from "confused/noisy,"
      and will systematically down-weight images that resolve more modes.
    - Spike sensitivity: Shannon entropy of a *single* dominant bin is 0
      regardless of whether that bin is a genuine, well-supported ridge
      or an isolated single-pixel artifact (e.g. a sensor glitch). A
      one-bin spike looks maximally "sharp" and gets the highest possible
      weight, which is exactly backwards if it's spurious. A real ridge,
      by contrast, is smeared across a few adjacent velocity bins by
      finite frequency/velocity resolution -- a numerical improvement
      worth considering (not implemented here, to avoid adding a tunable)
      is smoothing each column slightly along velocity before computing
      p(v|f), so an isolated spike registers as *less* confident than a
      resolution-consistent ridge, not more.
    - Batch-size sensitivity: median/MAD standardization is well-defined
      but uninformative for very few images (at n=2, MAD is just half
      the gap between the two H_ridge values, so z is always +/-1
      regardless of how similar or different they actually are) --
      quality weighting is most meaningful with enough images that
      "typical" is a real distribution, not a description of 2-3 points.
    """
    reference = stack_reference(images)

    velocity_count = reference.energies.shape[1]
    energies = np.stack(
        [np.clip(np.asarray(image.energies, dtype=float), 0, None) for image in images],
        axis=0,
    )  # (images, frequencies, velocities)

    image_maxima = energies.max(axis=(1, 2), keepdims=True)  # (images, 1, 1)
    column_sums = energies.sum(axis=2, keepdims=True)  # (images, frequencies, 1)
    filled = column_sums[..., 0] > (EMPTY_COLUMN_FRACTION * image_maxima[..., 0])

    probabilities = np.divide(
        energies, column_sums, out=np.zeros_like(energies), where=column_sums > 0
    )
    column_entropies = -np.sum(probabilities * np.log(probabilities + LOG_EPSILON), axis=2)
    normalized_entropies = column_entropies / np.log(velocity_count)  # (images, frequencies)

    filled_counts = filled.sum(axis=1)  # (images,)
    ridge_entropies = np.divide(
        np.where(filled, normalized_entropies, 0.0).sum(axis=1),
        filled_counts,
        out=np.ones(len(images)),  # no energy anywhere: treat as maximally uncertain
        where=filled_counts > 0,
    )

    median = np.median(ridge_entropies)
    spread = np.median(np.abs(ridge_entropies - median))
    standardized = (ridge_entropies - median) / (spread + ENTROPY_MARGIN)
    raw_weights = np.exp(-weight_sharpness * standardized)
    weights = raw_weights / raw_weights.sum()

    stacked_energies = np.tensordot(
        weights,
        np.stack([np.asarray(image.energies, dtype=float) for image in images], axis=0),
        axes=(0, 0),
    )

    stacked = stacked_image(reference, stacked_energies)
    return stacked, weights, ridge_entropies


def stack_images_ridge_entropy(
    images: list[DispersionImage],
    *,
    weight_sharpness: float = 5.0,
) -> DispersionImage:
    """`stack_ridge_entropy`'s stacked image alone, its weights and ridge entropies
    discarded, as the linear and root stacks give theirs. Call `stack_ridge_entropy` for the
    diagnostics."""
    stacked, _, _ = stack_ridge_entropy(images, weight_sharpness=weight_sharpness)
    return stacked
