"""Binary-relevance ranking metrics for held-out recommendation lists."""

import numpy as np

METRICS = ("Precision", "Recall", "nDCG", "MAP")
K_VALUES = (5, 10, 20)


def ranking_metrics(recommended, relevant, k):
    """Return P@K, R@K, nDCG@K and AP@K for one user."""
    if k <= 0:
        raise ValueError("K must be positive.")
    relevant = set(relevant)
    if not relevant:
        return dict.fromkeys(METRICS, 0.0)
    seen = set()
    hits = np.zeros(k)
    for index, movie in enumerate(recommended[:k]):
        hits[index] = movie in relevant and movie not in seen
        seen.add(movie)
    ranks = np.arange(1, k + 1)
    discounts = 1 / np.log2(ranks + 1)
    ideal_count = min(k, len(relevant))
    return {
        "Precision": float(hits.sum() / k),
        "Recall": float(hits.sum() / len(relevant)),
        "nDCG": float((hits @ discounts) / discounts[:ideal_count].sum()),
        "MAP": float(((hits.cumsum() / ranks) @ hits) / ideal_count),
    }
