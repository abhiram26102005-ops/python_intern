"""Sparse TF-IDF and multi-hot genre features for cosine recommendations."""

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer, normalize

from src.utils import RELEVANCE


class ContentModel:
    def __init__(self, catalog):
        self.movie_ids = catalog["movieId"].to_numpy()
        self.indices = {movie_id: index for index, movie_id in enumerate(self.movie_ids)}
        self.genres = MultiLabelBinarizer(sparse_output=True)
        genre_features = normalize(self.genres.fit_transform(catalog["genres"]).astype(np.float32))
        text = []
        for tags, overview in zip(catalog["tags"], catalog.get("overview", [""] * len(catalog))):
            text.append(" ".join((*tags, overview if isinstance(overview, str) else "")))
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), dtype=np.float32)
        if any(self.vectorizer.build_analyzer()(document) for document in text):
            text_features = self.vectorizer.fit_transform(text)
        else:
            text_features = sparse.csr_matrix((len(catalog), 0), dtype=np.float32)
        self.text_width = text_features.shape[1]
        self.features = normalize(sparse.hstack([text_features, genre_features], format="csr"))
        self.available = np.diff(self.features.indptr) > 0

    def profile(self, ratings, favorite_genres=()):
        """Average positive item vectors, weighted by rating, with optional quiz genres."""
        positives = {
            movie_id: rating - RELEVANCE + 1
            for movie_id, rating in ratings.items()
            if rating >= RELEVANCE
            and movie_id in self.indices
            and self.available[self.indices[movie_id]]
        }
        vector = sparse.csr_matrix((1, self.features.shape[1]), dtype=np.float32)
        if positives:
            weights = np.array(list(positives.values()), dtype=np.float32)
            rows = [self.indices[movie_id] for movie_id in positives]
            vector = normalize(sparse.csr_matrix(weights[None, :]) @ self.features[rows])
        columns = np.flatnonzero(np.isin(self.genres.classes_, list(favorite_genres))) + self.text_width
        if len(columns):
            genre_vector = sparse.csr_matrix(
                (np.ones(len(columns), dtype=np.float32), (np.zeros(len(columns), dtype=int), columns)),
                shape=vector.shape,
            )
            vector = vector + normalize(genre_vector)
        return normalize(vector), positives

    def score(self, profile):
        scores = np.full(len(self.movie_ids), np.nan)
        if profile.nnz:
            cosine = (self.features @ profile.T).toarray().ravel()
            scores[self.available] = np.clip(cosine[self.available], 0.0, 1.0)
        return scores

    def similar(self, movie_id, limit=10):
        index = self.indices.get(movie_id)
        if index is None or not self.available[index] or limit <= 0:
            return []
        scores = self.score(self.features[index])
        scores[index] = np.nan
        candidates = np.flatnonzero(scores > 0)
        ordered = candidates[np.argsort(-scores[candidates], kind="stable")][:limit]
        return [(int(self.movie_ids[row]), float(scores[row])) for row in ordered]

    def matching_tags(self, movie_tags, preference_tags):
        """Return shared tags that have terms in the fitted text vocabulary."""
        if not self.text_width:
            return []
        analyze = self.vectorizer.build_analyzer()
        vocabulary = self.vectorizer.vocabulary_
        return sorted(
            tag for tag in set(movie_tags).intersection(preference_tags)
            if any(term in vocabulary for term in analyze(tag))
        )
