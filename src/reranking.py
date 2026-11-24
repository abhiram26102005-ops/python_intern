"""Maximal Marginal Relevance using sparse cosine and item novelty."""

import numpy as np

POOL_SIZE = 100


def rank(scores, eligible, limit):
    rows = np.flatnonzero(eligible & np.isfinite(scores))
    return rows[np.argsort(-scores[rows], kind="stable")][:max(0, limit)]


def rerank(scores, eligible, features, novelty, limit):
    pool = rank(scores, eligible, max(POOL_SIZE, limit))
    if not len(pool) or limit <= 0:
        return pool[:0]
    vectors = features[pool]
    selected = [0]
    redundancy = np.zeros(len(pool))
    available = np.ones(len(pool), dtype=bool)
    available[0] = False
    for _ in range(1, min(limit, len(pool))):
        similarity = (vectors @ vectors[selected[-1]].T).toarray().ravel()
        redundancy = np.maximum(redundancy, similarity)
        objective = 0.70 * scores[pool] - 0.25 * redundancy + 0.05 * novelty[pool]
        next_item = int(np.argmax(np.where(available, objective, -np.inf)))
        selected.append(next_item)
        available[next_item] = False
    return pool[selected]


def list_statistics(rows, scores, features, novelty, genre_start):
    """Measure relevance, intra-list distance, genre coverage and novelty."""
    if not len(rows):
        return {"mean_score": 0.0, "diversity": 0.0, "genre_coverage": 0, "novelty_bits": 0.0}
    vectors = features[rows]
    similarities = (vectors @ vectors.T).toarray()
    pairs = similarities[np.triu_indices(len(rows), 1)]
    return {
        "mean_score": float(np.mean(scores[rows])),
        "diversity": float(1 - np.clip(pairs.mean(), 0, 1)) if len(pairs) else 0.0,
        "genre_coverage": int(np.count_nonzero(vectors[:, genre_start:].getnnz(axis=0))),
        "novelty_bits": float(np.mean(novelty[rows])),
    }
