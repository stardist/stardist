import numpy as np

from stardist.matching import matching_dataset_lazy


def test_threshold_iterator():
    labels = np.array([[0, 1], [0, 1]], dtype=np.int32)
    pairs = [(labels, labels)] * 2
    scores = matching_dataset_lazy(pairs, thresh=iter([0.5, 0.9]), show_progress=False)
    assert [s.tp for s in scores] == [2, 2]
