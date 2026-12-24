import numpy as np

from scripts.walking_time import match, slower_p_value


def test_match_needs_window_threshold_and_mutual_best():
    similarity = np.array([[0.9, 0.8, 0.1], [0.95, 0.2, 0.1], [0.1, 0.1, 0.99]])
    gaps = np.full((3, 3), 100.0)
    rows, cols = match(similarity, gaps, 0.5)
    # Person 0 prefers arrival 0, but arrival 0 prefers person 1, so person 0 stays unmatched
    assert list(zip(rows, cols)) == [(1, 0), (2, 2)]
    gaps[2, 2] = 5000  # outside the time window
    assert list(zip(*match(similarity, gaps, 0.5))) == [(1, 0)]
    assert len(match(similarity, gaps, 0.99)[0]) == 0


def test_slowdown_test():
    rng = np.random.default_rng(0)
    base = rng.normal(180, 20, 100)
    assert slower_p_value(base + 60, rng.normal(180, 20, 100))[0] < 0.001
    p, z = slower_p_value(np.arange(0, 20, 2.0), np.arange(1, 21, 2.0))
    assert p > 0.5 and z < 0


def test_nobody_is_matched_to_a_person_who_never_passed_a():
    gaps = np.array([[np.nan, np.nan], [100.0, 100.0]])
    rows, _ = match(np.array([[0.9, 0.9], [0.5, 0.4]]), gaps, 0.1)
    assert list(rows) == [1]
