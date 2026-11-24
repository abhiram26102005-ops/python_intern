"""Train and serve Surprise biased SVD with a fixed validation fold."""

from itertools import product

import numpy as np
import pandas as pd
from surprise import Dataset, Reader, SVD

from src.utils import MIN_ITEM_RATINGS, RATING_RANGE, SEED

GRID = {
    "n_factors": (24, 48),
    "n_epochs": (20, 35),
    "lr_all": (0.005, 0.01),
    "reg_all": (0.025, 0.075),
}


def tune_svd(train, validation):
    """Grid-search validation RMSE with all fits restricted to the training fold."""
    reader = Reader(rating_scale=RATING_RANGE)
    columns = ["userId", "movieId", "rating"]
    trainset = Dataset.load_from_df(train[columns], reader).build_full_trainset()
    validation_rows = list(validation[columns].itertuples(index=False, name=None))
    if not validation_rows:
        raise ValueError("SVD tuning requires validation ratings.")
    truth = validation["rating"].to_numpy()
    trials = []
    best_model, best_rmse = None, np.inf
    for values in product(*GRID.values()):
        parameters = dict(zip(GRID, values))
        model = SVD(**parameters, random_state=SEED).fit(trainset)
        estimates = np.fromiter(
            (model.predict(user, movie).est for user, movie, _ in validation_rows),
            dtype=float,
            count=len(validation_rows),
        )
        rmse = float(np.sqrt(np.mean((truth - estimates) ** 2)))
        trials.append({**parameters, "validation_rmse": rmse})
        if rmse < best_rmse:
            best_model, best_rmse = model, rmse
    results = pd.DataFrame(trials).sort_values("validation_rmse", kind="stable")
    return best_model, results.reset_index(drop=True)


class CollaborativeModel:
    def __init__(self, model, movie_ids, rating_counts):
        self.model = model
        self.catalog_rows = np.flatnonzero(rating_counts >= MIN_ITEM_RATINGS)
        item_rows = np.array(
            [model.trainset.to_inner_iid(movie_ids[row]) for row in self.catalog_rows], dtype=int
        )
        self.factors = model.qi[item_rows]
        self.biases = model.bi[item_rows]
        self.size = len(movie_ids)

    def score(self, user_id):
        """Vectorized version of Surprise's biased SVD estimate, with cold items masked."""
        scores = np.full(self.size, np.nan)
        if user_id is None:
            return scores
        try:
            user = self.model.trainset.to_inner_uid(user_id)
        except ValueError:
            return scores
        svd = self.model
        estimates = svd.trainset.global_mean + svd.bu[user] + self.biases
        estimates = estimates + np.einsum("ij,j->i", self.factors, svd.pu[user])
        lower, upper = RATING_RANGE
        scores[self.catalog_rows] = (np.clip(estimates, lower, upper) - lower) / (upper - lower)
        return scores
