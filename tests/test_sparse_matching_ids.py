import numpy as np

from stardist.matching import matching


def test_sparse_matching_ids():
    high = 2**63 + 1
    for background in (0, 7):
        truth = np.array([[background, high], [high, background]], dtype=np.uint64)
        pred = np.array([[background, 3], [3, background]], dtype=np.int32)
        result = matching(truth, pred, report_matches=True)
        assert result.tp == (2 if background else 1)
        assert result.fp == result.fn == 0
        assert (high, 3) in result.matched_pairs
        assert result.mean_matched_score == 1.0
