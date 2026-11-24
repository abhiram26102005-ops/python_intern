"""Training-only popularity, quiz scoring and cold-item handling."""

import numpy as np


class Popularity:
    def __init__(self, movie_ids, train):
        counts = train.groupby("movieId").size().reindex(movie_ids, fill_value=0)
        self.counts = counts.to_numpy()
        self.scores = np.log1p(self.counts) / max(np.log1p(self.counts.max()), 1)
        probability = (self.counts + 1) / (self.counts.sum() + len(self.counts))
        self.novelty = -np.log2(probability)
        spread = np.ptp(self.novelty)
        self.normalized_novelty = (self.novelty - self.novelty.min()) / (spread or 1)

    def quiz_scores(self, content):
        """Give content 85% of quiz relevance when a content profile is available."""
        return np.where(np.isfinite(content), 0.85 * content + 0.15 * self.scores, self.scores)
