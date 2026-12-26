import numpy as np

from stardist.utils import mask_to_categorical


def test_background_class_assignment():
    labels = np.array([[0, 1, 2, 3]])
    result = mask_to_categorical(labels, 1, {1: 0, 2: 1, 3: None})
    np.testing.assert_array_equal(result, [[[1, 0], [1, 0], [0, 1], [0, -1]]])
