"""The algorithms' classes on Model: a DREAM problem keeps its derived arrays when pickled to
another process."""

import pickle

import numpy as np

from sigpipe.algorithms.inversion.dispersion.seismic.dream import Problem
from sigpipe.objects.model import Model


def test_problem_pickles_with_its_derived_arrays() -> None:
    problem = Problem(
        curves=(),
        names=("shear_velocity_m_per_s_of_layer_1", "thickness_m_of_layer_1"),
        min_values=np.array([100.0, 1.0]),
        max_values=np.array([400.0, 10.0]),
        fixed={"shear_velocity_m_per_s_of_layer_2": 600.0},
        layer_count=2,
        compressional_to_shear_ratio=1.8,
    )
    copy = pickle.loads(pickle.dumps(problem))
    for name in (
        "_shear_velocities_m_per_s",
        "_thicknesses_m",
        "_shear_velocity_indices",
        "_shear_velocity_layer_indices",
        "_thickness_indices",
        "_thickness_layer_indices",
    ):
        assert np.array_equal(getattr(copy, name), getattr(problem, name), equal_nan=True)
    assert isinstance(problem, Model)
