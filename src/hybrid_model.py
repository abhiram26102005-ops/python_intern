"""Score and explain recommendations across the full movie catalog."""

from dataclasses import dataclass

import numpy as np

from src.reranking import list_statistics, rank, rerank
from src.utils import MIN_ITEM_RATINGS, RATING_RANGE

METHODS = ("Content-based", "Collaborative", "Hybrid")


def blend_scores(collaborative, content, popularity, alpha):
    """Blend normalized scores and use the available signal at cold items."""
    has_collaborative = np.isfinite(collaborative)
    has_content = np.isfinite(content)
    return np.select(
        [has_collaborative & has_content, has_collaborative, has_content],
        [alpha * collaborative + (1 - alpha) * content, collaborative, content],
        default=popularity,
    )


@dataclass
class Preference:
    rated: dict
    favorite_genres: tuple
    positive_seeds: dict
    content: np.ndarray
    collaborative: np.ndarray
    quiz: bool


class RecommendationEngine:
    def __init__(self, catalog, train, validation, content, collaborative, popularity):
        self.catalog = catalog.set_index("movieId")
        self.content = content
        self.collaborative = collaborative
        self.popularity = popularity
        self.history = {
            int(user): dict(zip(group["movieId"], group["rating"]))
            for user, group in train.groupby("userId")
        }
        self.validation_history = validation.groupby("userId")["movieId"].agg(tuple).to_dict()
        self.alpha = 0.5

    def preference(self, user_id=None, ratings=None, genres=()):
        quiz = user_id is None
        rated = (ratings or {}) if quiz else self.history.get(user_id, {})
        genres = tuple(genres)
        profile, seeds = self.content.profile(rated, genres)
        return Preference(
            rated, genres, seeds, self.content.score(profile), self.collaborative.score(user_id), quiz
        )

    def scores(self, preference, method):
        if method not in (*METHODS, "Quiz"):
            raise ValueError(f"Unknown recommendation method: {method}")
        if preference.quiz:
            return self.popularity.quiz_scores(preference.content)
        if method == "Content-based":
            return np.where(np.isfinite(preference.content), preference.content, self.popularity.scores)
        if method == "Collaborative":
            return np.where(
                np.isfinite(preference.collaborative), preference.collaborative, self.popularity.scores
            )
        return blend_scores(
            preference.collaborative, preference.content, self.popularity.scores, self.alpha
        )

    def candidates(self, excluded):
        mask = np.ones(len(self.catalog), dtype=bool)
        rows = [self.content.indices[movie_id] for movie_id in excluded if movie_id in self.content.indices]
        mask[rows] = False
        return mask

    def unseen_candidates(self, user_id, rated):
        return self.candidates(set(rated).union(self.validation_history.get(user_id, ())))

    def recommend(self, user_id=None, ratings=None, genres=(), method="Hybrid", limit=10, diversify=False):
        preference = self.preference(user_id, ratings, genres)
        scores = self.scores(preference, method)
        eligible = self.unseen_candidates(user_id, preference.rated)
        original = rank(scores, eligible, limit)
        diversified = rerank(
            scores, eligible, self.content.features, self.popularity.normalized_novelty, limit
        ) if diversify else original
        statistics = {
            label: list_statistics(
                rows, scores, self.content.features, self.popularity.novelty, self.content.text_width
            )
            for label, rows in (("Original", original), ("Re-ranked", diversified))
        }
        results = [
            {
                "movie_id": int(self.content.movie_ids[row]),
                "score": float(scores[row]),
                "explanations": self.explain(preference, method, row),
            }
            for row in diversified
        ]
        return results, statistics

    def explain(self, preference, method, row):
        movie = self.catalog.iloc[row]
        count = self.popularity.counts[row]
        has_cf = np.isfinite(preference.collaborative[row])
        has_content = np.isfinite(preference.content[row])
        use_cf = (
            has_cf and not preference.quiz and method != "Content-based"
            and (method != "Hybrid" or self.alpha > 0 or not has_content)
        )
        use_content = has_content and (
            preference.quiz or method == "Content-based"
            or (method == "Hybrid" and (self.alpha < 1 or not has_cf))
        )
        reasons = []
        if use_content:
            seeds = list(preference.positive_seeds)
            preferred_genres = set(preference.favorite_genres)
            preferred_tags = set()
            if seeds:
                liked = self.catalog.loc[seeds]
                preferred_genres.update(genre for genres in liked["genres"] for genre in genres)
                preferred_tags.update(tag for tags in liked["tags"] for tag in tags)
                seed_rows = [self.content.indices[movie_id] for movie_id in seeds]
                similarities = (
                    self.content.features[seed_rows] @ self.content.features[row].T
                ).toarray().ravel()
                weights = np.array(list(preference.positive_seeds.values()))
                best = int(np.argmax(similarities * weights))
                if similarities[best] > 0:
                    reasons.append(f"Similar to {liked.iloc[best]['title']}, a movie you rated highly.")
            shared_genres = sorted(set(movie["genres"]) & preferred_genres)
            if shared_genres:
                reasons.append(f"Matches your preferred genres ({', '.join(shared_genres)}).")
            shared_tags = self.content.matching_tags(movie["tags"], preferred_tags)
            if shared_tags:
                reasons.append(f"Shares tags with your favorites ({', '.join(shared_tags[:4])}).")
            reasons.append(f"Content similarity is {preference.content[row]:.3f}.")
            if count < MIN_ITEM_RATINGS and method == "Hybrid" and not preference.quiz:
                reasons.append(f"This score uses catalog features. The movie has {count} training ratings.")
        if use_cf:
            lower, upper = RATING_RANGE
            rating = lower + (upper - lower) * preference.collaborative[row]
            reasons.append(f"Surprise SVD predicts a rating of {rating:.2f} out of {upper:g}.")
        if preference.quiz or not (use_cf or use_content):
            reasons.append(f"The popularity signal uses {count:,} training ratings for this movie.")
        return reasons
