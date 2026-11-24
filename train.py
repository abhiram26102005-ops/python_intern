"""Fit the content and Surprise models and tune the hybrid weight."""

import hashlib
import pickle
from dataclasses import dataclass
from threading import Lock

import numpy as np
import pandas as pd

from src.cold_start import Popularity
from src.collaborative_model import CollaborativeModel, tune_svd
from src.content_model import ContentModel
from src.data_preprocessing import FILES, catalog_features, ensure_dataset, load_dataset, split_ratings
from src.hybrid_model import RecommendationEngine, blend_scores
from src.metrics import ranking_metrics
from src.reranking import rank
from src.utils import MODELS, RELEVANCE, RESULTS, atomic_path

MODEL_FILE = MODELS / "engine.pkl"
MODEL_VERSION = 2
# The standalone rankers cover the single-signal cases. Keep both signals active in the hybrid.
ALPHAS = tuple(np.arange(1, 10) / 10)
TUNING_K = 10
INITIALIZATION_LOCK = Lock()


@dataclass
class TrainingRun:
    engine: RecommendationEngine
    svd_trials: pd.DataFrame
    alpha_trials: pd.DataFrame
    version: int
    signature: str


def eligible_users(holdout):
    """Use the same users and positive labels for every model in a fold."""
    return {
        int(user_id): set(group["movieId"])
        for user_id, group in holdout.loc[holdout["rating"] >= RELEVANCE].groupby("userId")
    }


def tune_alpha(engine, validation):
    positives = eligible_users(validation)
    if not positives:
        raise ValueError("Hybrid tuning requires users with relevant validation movies.")
    totals = np.zeros(len(ALPHAS))
    for user_id, relevant in positives.items():
        preference = engine.preference(user_id)
        eligible = engine.candidates(preference.rated)
        for index, alpha in enumerate(ALPHAS):
            scores = blend_scores(
                preference.collaborative, preference.content, engine.popularity.scores, alpha
            )
            recommendations = engine.content.movie_ids[rank(scores, eligible, TUNING_K)]
            totals[index] += ranking_metrics(recommendations, relevant, TUNING_K)["nDCG"]
    return pd.DataFrame({
        "alpha": ALPHAS,
        "validation_ndcg_at_10": totals / len(positives),
    }).sort_values("validation_ndcg_at_10", ascending=False, kind="stable").reset_index(drop=True)


def train():
    movies, ratings, tags = load_dataset()
    training, validation, test = split_ratings(ratings)
    catalog = catalog_features(movies, tags, validation, test)
    content = ContentModel(catalog)
    popularity = Popularity(content.movie_ids, training)
    fitted, svd_trials = tune_svd(training, validation)
    collaborative = CollaborativeModel(fitted, content.movie_ids, popularity.counts)
    engine = RecommendationEngine(catalog, training, validation, content, collaborative, popularity)
    alpha_trials = tune_alpha(engine, validation)
    engine.alpha = float(alpha_trials.iloc[0]["alpha"])
    dataset_folder = ensure_dataset()
    digest = hashlib.sha256(str(MODEL_VERSION).encode())
    for filename in FILES:
        if filename.endswith(".csv"):
            digest.update((dataset_folder / filename).read_bytes())
    run = TrainingRun(engine, svd_trials, alpha_trials, MODEL_VERSION, digest.hexdigest())
    for name, frame in (("svd_grid", svd_trials), ("hybrid_grid", alpha_trials)):
        with atomic_path(RESULTS / f"{name}.csv") as temporary:
            frame.to_csv(temporary, index=False)
    with atomic_path(MODEL_FILE) as temporary, temporary.open("wb") as handle:
        pickle.dump(run, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return run


def load_or_train():
    """Use a locally generated model artifact, rebuilding missing or stale artifacts."""
    with INITIALIZATION_LOCK:
        if MODEL_FILE.is_file():
            try:
                with MODEL_FILE.open("rb") as handle:
                    run = pickle.load(handle)
                if run.version == MODEL_VERSION:
                    return run
            except (AttributeError, ValueError, EOFError, ImportError, pickle.UnpicklingError):
                pass
        return train()


def main():
    # Import by module name so the saved TrainingRun is portable across entry points.
    from train import train

    run = train()
    print(run.svd_trials.head(1).to_string(index=False))
    print(run.alpha_trials.head(1).to_string(index=False))
    print(f"Saved trained engine to {MODEL_FILE}")


if __name__ == "__main__":
    main()
