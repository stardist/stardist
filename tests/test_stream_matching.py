import numpy as np

from stardist.matching import matching_dataset, matching_dataset_lazy


def test_streamed_matching_thresholds():
    mask = np.array([[1, 1], [0, 0]], dtype=np.int32)
    partial = np.array([[1, 0], [0, 0]], dtype=np.int32)
    empty = np.zeros_like(mask)
    truth = [mask, mask, empty]
    predictions = [mask, partial, mask]
    for by_image in (False, True):
        kwargs = dict(thresh=(0.4, 0.8), by_image=by_image, show_progress=False)
        streamed = matching_dataset_lazy(zip(truth, predictions), **kwargs)
        threaded = matching_dataset(truth, predictions, parallel=True, **kwargs)
        assert streamed == threaded
        assert [row.tp for row in streamed] == [2, 1]
        assert [row.fp for row in streamed] == [1, 2]
        assert [row.fn for row in streamed] == [0, 1]
