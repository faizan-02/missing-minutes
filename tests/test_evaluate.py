import io
import os
import pickle

import numpy as np
import pytest

from src.evaluate import euclidean, score
from src.runtimes import SafePickle

# Gallery:                      g0 g1 g2 g3 g4
GALLERY_IDS = np.array([1, 2, 1, 0, 1])  # g3 is a distractor
GALLERY_CAMS = np.array([1, 2, 2, 3, 3])


def test_hand_computed_example():
    """Both queries are from camera 1.

    Query A (person 1) ranks g0 g1 g2 g3 g4. g0 is the same person AND camera, so it is
    ignored, leaving: wrong, right, wrong, right. AP = (1/2 + 2/4) / 2 = 0.5, Rank-1 miss.
    Query B (person 2) ranks g1 first and it is right. AP = 1, Rank-1 hit.
    """
    distances = np.array([[0.1, 0.2, 0.3, 0.4, 0.5], [0.5, 0.1, 0.2, 0.3, 0.4]])
    result = score(distances, np.array([1, 2]), np.array([1, 1]), GALLERY_IDS, GALLERY_CAMS)
    assert result["mAP"] == pytest.approx(75)
    assert result["rank1"] == pytest.approx(50)
    assert result["rank5"] == pytest.approx(100)


def test_query_seen_by_one_camera_only_is_skipped():
    distances = np.array([[0.1, 0.2, 0.3, 0.4, 0.5]] * 2)
    result = score(distances, np.array([2, 1]), np.array([2, 1]), GALLERY_IDS, GALLERY_CAMS)
    assert result["queries_scored"] == 1


def test_euclidean():
    assert euclidean(np.array([[0.0, 0.0]]), np.array([[3.0, 4.0]])) == pytest.approx(25)


def test_weights_loader_blocks_code():
    class Attack:
        def __reduce__(self):
            return os.getcwd, ()

    with pytest.raises(pickle.UnpicklingError):
        SafePickle.load(io.BytesIO(pickle.dumps(Attack())))
