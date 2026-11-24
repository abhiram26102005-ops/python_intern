"""Hand-calculated checks for the ranking formulas."""

import math

import pytest

from src.metrics import ranking_metrics


def test_ranking_metrics_match_hand_calculation():
    result = ranking_metrics([8, 3, 9, 4], {3, 9, 10}, 3)
    assert result["Precision"] == pytest.approx(2 / 3)
    assert result["Recall"] == pytest.approx(2 / 3)
    assert result["nDCG"] == pytest.approx((1 / math.log2(3) + 0.5) / (1 + 1 / math.log2(3) + 0.5))
    assert result["MAP"] == pytest.approx((1 / 2 + 2 / 3) / 3)


def test_truncation_and_duplicate_ids():
    assert ranking_metrics([1, 1, 2], {1, 2}, 2)["Recall"] == 0.5
    assert ranking_metrics([1], {1}, 5)["Precision"] == 0.2
    assert ranking_metrics([1, 2], {1, 2, 3}, 2)["MAP"] == 1


def test_empty_lists_and_invalid_k():
    assert set(ranking_metrics([], {1}, 5).values()) == {0}
    assert set(ranking_metrics([1], set(), 5).values()) == {0}
    with pytest.raises(ValueError):
        ranking_metrics([1], {1}, 0)
