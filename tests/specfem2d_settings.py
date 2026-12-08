"""SPECFEM2D's settings the tests share: a vertical force in each geometry (the settings say what
the data are: the geometry and the source), every other setting its tuning default."""

from sigpipe.objects.forward.modeling import Specfem2D

AXISYMMETRIC = Specfem2D(geometry="axisymmetric", source_type="vertical")
PLANE_STRAIN = Specfem2D(geometry="plane_strain", source_type="vertical")
