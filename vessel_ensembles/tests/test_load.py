import numpy as np

from vessel_biology.data import counts
from vessel_ensembles.load import genes, matrix, regions


def test_matrix_matches_reference_loader():
    b = regions("atlas")[0][0]
    _, g, x = counts(b)
    r = np.arange(0, x.shape[0], 7)
    assert (genes() == g).all()
    assert abs(matrix(b, r) - x[r]).max() == 0
