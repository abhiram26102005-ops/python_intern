"""Reproducible cold-start demonstrations using genuine catalog entries."""

import numpy as np
import pytest

from train import load_or_train


@pytest.fixture(scope="module")
def engine():
    return load_or_train().engine


def test_new_user_quiz_uses_genres_and_excludes_rated_movies(engine):
    liked_id = engine.catalog.index[engine.catalog["genres"].map(lambda genres: "Adventure" in genres)][0]
    results, _ = engine.recommend(ratings={liked_id: 5}, genres=["Adventure"], method="Quiz", limit=10)
    assert len(results) == 10
    assert liked_id not in {result["movie_id"] for result in results}
    assert any("Adventure" in engine.catalog.loc[result["movie_id"], "genres"] for result in results)
    assert all("SVD" not in " ".join(result["explanations"]) for result in results)
    preference = engine.preference(ratings={liked_id: 5}, genres=["Adventure"])
    assert np.isnan(preference.collaborative).all()
    assert results != engine.recommend(limit=10)[0]


def test_empty_quiz_uses_training_popularity(engine):
    results, _ = engine.recommend(ratings={}, genres=[], limit=5)
    rows = [engine.content.indices[result["movie_id"]] for result in results]
    np.testing.assert_allclose([result["score"] for result in results], engine.popularity.scores[rows])
    assert results[0]["score"] == engine.popularity.scores.max()


def test_zero_rating_item_is_scored_using_metadata(engine):
    zero_rating = (engine.popularity.counts == 0) & engine.content.available
    assert zero_rating.any()
    for user in engine.history:
        preference = engine.preference(user)
        candidates = np.flatnonzero(zero_rating & (preference.content > 0))
        if len(candidates):
            break
    assert len(candidates)
    row = candidates[0]
    movie_id = engine.content.movie_ids[row]
    assert np.isnan(preference.collaborative[row])
    assert engine.scores(preference, "Hybrid")[row] == preference.content[row]
    assert engine.content.similar(movie_id, limit=5)
    assert any("0 training ratings" in reason for reason in engine.explain(preference, "Hybrid", row))
