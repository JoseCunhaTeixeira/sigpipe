"""The curve a soil column gives back (petro.forward): its rock physics' samples over the elastic
column under it (`under`, the Silex model's substratum), or with its last sample as the half-space
when it holds none; P2's numbers, pinned before the column held what is under it."""

import numpy as np

from sigpipe.algorithms.inversion.rayleigh.petro.forward import fwd_petro_phase
from sigpipe.algorithms.inversion.rayleigh.petro.silex_catalog import text_column
from sigpipe.objects.petro_model import PetroModel, SoilType

UNDER = "5 2000 1000 2000\n0 4000 2000 2500\n"  # the bundled Silex model's substratum
FS = np.array([10.0, 20.0, 40.0])


def test_a_soil_columns_curve_is_p2s_with_and_without_its_under_column() -> None:
    column = PetroModel(
        thickness=[2.0, 3.0],
        soil=(SoilType.CLAY, SoilType.SAND),
        n=[7, 9],
        frac=[0.3, 0.3],
        water_table=1.5,
    )

    under = fwd_petro_phase(column.replace(under=text_column(UNDER)), 0, FS)
    alone = fwd_petro_phase(column, 0, FS)

    # Within the forward's root search: a last-bit change of a column's layers moves its curve
    # by up to 1e-6 at a frequency.
    np.testing.assert_allclose(under.vs, [1_757.0849609375, 701.6251220703125, 268.8564147949219],
                               rtol=1e-5)  # fmt: skip
    np.testing.assert_allclose(alone.vs, [338.1169128417969, 321.8334045410156, 259.53564453125],
                               rtol=1e-5)  # fmt: skip
