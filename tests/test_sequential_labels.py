import numpy as np

from stardist.matching import label_are_sequential


def test_sequential_labels_at_dtype_limit():
    labels = np.arange(256, dtype=np.uint8)
    assert label_are_sequential(labels)
    assert label_are_sequential(labels[1:])
    assert not label_are_sequential(labels[::2])
    assert not label_are_sequential(np.array([-1, 1, 2]))
    assert not label_are_sequential(np.array([0, 10000000]))
