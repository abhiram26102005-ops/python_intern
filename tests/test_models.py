"""Verify real MovieLens models, split isolation and ranking behavior."""

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from src.data_preprocessing import PAIR, catalog_features, load_dataset, merge_ratings, split_ratings
from src.hybrid_model import METHODS, blend_scores
from src.reranking import rank, rerank
from src.utils import RATING_RANGE
from train import load_or_train


@pytest.fixture(scope="module")
def engine():
    return load_or_train().engine


def test_movie_lens_ingestion_and_split():
    movies, ratings, tags = load_dataset()
    assert len(movies) == 9742
    assert len(ratings) == 100836
    assert ratings["userId"].nunique() == 610
    assert movies.loc[movies.movieId.eq(1), "year"].item() == 1995
    assert movies.loc[movies.movieId.eq(1), "imdbId"].item() == 114709
    assert not ratings.duplicated(PAIR).any()
    assert not tags.duplicated(PAIR + ["tag"]).any()
    assert len(merge_ratings(ratings, movies)) == len(ratings)

    folds = split_ratings(ratings)
    for fold, proportion, repeated in zip(folds, (0.70, 0.15, 0.15), split_ratings(ratings)):
        pd.testing.assert_frame_equal(fold, repeated)
        assert len(fold) / len(ratings) == pytest.approx(proportion, abs=0.005)
        assert set(fold.userId) == set(ratings.userId)
    pairs = [set(fold[PAIR].itertuples(index=False, name=None)) for fold in folds]
    assert sum(map(len, pairs)) == len(ratings)
    assert all(first.isdisjoint(second) for first, second in itertools.combinations(pairs, 2))

    held_out = pairs[1] | pairs[2]
    catalog = catalog_features(movies, tags, *folds[1:]).set_index("movieId")
    expected = {}
    for user, movie, tag in tags[[*PAIR, "tag"]].itertuples(index=False, name=None):
        if (user, movie) not in held_out:
            expected.setdefault(movie, set()).add(tag)
    assert all(set(values) == expected.get(movie, set()) for movie, values in catalog["tags"].items())


def test_small_user_groups_preserve_training_history():
    _, ratings, _ = load_dataset()
    small = pd.concat([group.head(user) for user, group in ratings.groupby("userId") if user <= 3])
    train, validation, test = split_ratings(small)
    assert train.groupby("userId").size().to_dict() == {1: 1, 2: 2, 3: 1}
    assert validation["userId"].tolist() == test["userId"].tolist() == [3]
    assert all(frame.empty for frame in split_ratings(small.iloc[:0]))


def test_content_uses_sparse_cosine(engine):
    content = engine.content
    assert sparse.isspmatrix_csr(content.features)
    source = int(content.movie_ids[np.flatnonzero(content.available)[0]])
    neighbors = content.similar(source, 5)
    assert len(neighbors) == 5
    assert source not in dict(neighbors)
    assert [score for _, score in neighbors] == sorted(dict(neighbors).values(), reverse=True)
    profile, positives = content.profile({source: 4.5, neighbors[0][0]: 2.0})
    assert positives == {source: 1.5}
    assert content.score(profile)[content.indices[source]] == pytest.approx(1.0, abs=1e-6)


def test_vectorized_scores_match_surprise(engine):
    user = min(engine.history)
    cf = engine.collaborative
    profile = cf.score(user)
    lower, upper = RATING_RANGE
    for row in cf.catalog_rows[:30]:
        movie = int(engine.content.movie_ids[row])
        assert profile[row] * (upper - lower) + lower == pytest.approx(cf.model.predict(user, movie).est)
    assert np.isnan(cf.score(-1)).all()


def test_hybrid_weight_and_missing_signals():
    cf = np.array([0.80, np.nan, 0.3, np.nan])
    content = np.array([0.20, 0.45, np.nan, np.nan])
    popularity = np.full(4, 0.1)
    np.testing.assert_allclose(blend_scores(cf, content, popularity, 0.25), [0.35, 0.45, 0.3, 0.1])


def test_tuned_hybrid_uses_both_signals(engine):
    assert 0 < engine.alpha < 1


def test_recommendations_exclude_seen_and_handle_invalid_inputs(engine):
    user = min(engine.history)
    excluded = set(engine.history[user]) | set(engine.validation_history[user])
    for method in METHODS:
        recommendations, _ = engine.recommend(user_id=user, method=method, limit=5)
        assert len(recommendations) == 5
        assert all(result["movie_id"] not in excluded for result in recommendations)
        assert all(0 <= result["score"] <= 1 and result["explanations"] for result in recommendations)
    assert engine.recommend(limit=0)[0] == []
    assert engine.content.similar(-1) == []
    assert engine.recommend(user_id=-1, limit=5)[0] == engine.recommend(limit=5)[0]


def test_reranking_keeps_constraints_and_changes_order(engine):
    user = min(engine.history)
    preference = engine.preference(user)
    scores = engine.scores(preference, "Hybrid")
    eligible = engine.candidates(set(preference.rated) | set(engine.validation_history[user]))
    original = rank(scores, eligible, 10)
    alternative = rerank(
        scores, eligible, engine.content.features, engine.popularity.normalized_novelty, 10
    )
    assert len(set(alternative)) == 10
    assert eligible[alternative].all()
    assert set(alternative).issubset(rank(scores, eligible, 100))
    assert alternative[0] == original[0]
    assert not np.array_equal(original, alternative)
    assert len(rerank(scores, ~np.ones_like(eligible), engine.content.features, scores, 10)) == 0
