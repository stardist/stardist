import numpy as np

from stardist.utils import sample_points


def test_sample_mask():
    mask = np.zeros((5, 5), dtype=np.uint8)
    mask[2, 2] = 2
    for border in (0, 1):
        points = sample_points(1, mask, b=border)
        np.testing.assert_array_equal(points, [[2, 2]])
