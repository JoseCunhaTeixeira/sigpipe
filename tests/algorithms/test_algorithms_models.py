"""The algorithms' classes on Model: a DREAM problem keeps its derived arrays when pickled to
another process."""

import pickle

import numpy as np

from sigpipe.algorithms.inversion.seismic.dream import Problem
from sigpipe.objects.model import Model


def test_problem_pickles_with_its_derived_arrays() -> None:
    problem = Problem(
        curves=(),
        names=("vs1", "thick1"),
        low=np.array([100.0, 1.0]),
        high=np.array([400.0, 10.0]),
        fixed={"vs2": 600.0},
        n_layers=2,
        compressional_to_shear_ratio=1.8,
    )
    copy = pickle.loads(pickle.dumps(problem))
    for name in ("_vs", "_thickness", "_vs_from", "_vs_to", "_thickness_from", "_thickness_to"):
        assert np.array_equal(getattr(copy, name), getattr(problem, name), equal_nan=True)
    assert isinstance(problem, Model)
