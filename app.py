"""FastAPI endpoints for the frozen MovieLens model and held-out results."""

import csv
import json
import logging
import pickle
from functools import cache
from threading import Lock
from typing import Annotated, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.hybrid_model import METHODS
from src.utils import MIN_ITEM_RATINGS, RELEVANCE, RESULTS, ROOT
from train import MODEL_FILE, MODEL_VERSION

PUBLIC = ROOT / "public"
MODEL_LOCK = Lock()
LOG = logging.getLogger(__name__)

Method = Literal["Content-based", "Collaborative", "Hybrid"]
Limit = Annotated[int, Query(ge=1, le=30)]
Metric = Literal["precision", "recall", "ndcg", "map"]

app = FastAPI(title="MovieLens Explorer")
app.mount("/assets", StaticFiles(directory=PUBLIC / "assets"), name="assets")


class Rating(BaseModel):
    movie_id: Annotated[int, Field(gt=0)]
    rating: Annotated[float, Field(ge=0.5, le=5, multiple_of=0.5)]


class Quiz(BaseModel):
    genres: list[str] = Field(default_factory=list, max_length=20)
    ratings: list[Rating] = Field(default_factory=list, max_length=5)
    limit: int = Field(default=10, ge=1, le=30)
    diversify: bool = False


@cache
def read_artifact():
    """Load the trusted training output bundled with this release."""
    with MODEL_FILE.open("rb") as handle:
        run = pickle.load(handle)
    if run.version != MODEL_VERSION:
        raise ValueError("The bundled model version does not match the code.")
    return run


def get_run():
    # Serialize the first read when multiple requests reach a cold worker.
    with MODEL_LOCK:
        try:
            return read_artifact()
        except (OSError, EOFError, pickle.UnpicklingError, AttributeError, ImportError, ValueError) as error:
            LOG.exception("Could not load pretrained MovieLens model")
            raise HTTPException(503, "The pretrained model is unavailable.") from error


def movie_details(engine, movie_id):
    if movie_id not in engine.content.indices:
        raise HTTPException(404, "This movie ID is not in MovieLens.")
    movie = engine.catalog.loc[movie_id]
    return {
        "movie_id": movie_id,
        "title": movie["title"],
        "year": int(movie["year"]) if pd.notna(movie["year"]) else None,
        "genres": list(movie["genres"]),
    }


def recommendations(engine, diversify, **preferences):
    items, comparison = engine.recommend(diversify=diversify, **preferences)
    return {
        "items": [{**movie_details(engine, item["movie_id"]), **item} for item in items],
        "comparison": comparison if diversify else None,
    }


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(PUBLIC / "index.html")


@app.get("/api/options")
def options():
    engine = get_run().engine
    return {
        "user_ids": sorted(engine.validation_history),
        "genres": engine.content.genres.classes_.tolist(),
        "methods": METHODS,
    }


@app.get("/api/movies")
def search_movies(q: Annotated[str, Query(min_length=1, max_length=120)]):
    engine = get_run().engine
    query = q.strip().casefold()
    if not query:
        return []
    titles = engine.catalog["title"]
    folded = titles.str.casefold()
    matches = folded.str.contains(query, regex=False)
    prefixes = folded.str.startswith(query)
    results = pd.concat([titles[prefixes], titles[matches & ~prefixes]]).head(15)
    return [{"movie_id": int(movie_id), "title": title} for movie_id, title in results.items()]


@app.get("/api/users/{user_id}/recommendations")
def user_recommendations(user_id: int, method: Method = "Hybrid", limit: Limit = 10, diversify: bool = False):
    engine = get_run().engine
    if user_id not in engine.validation_history:
        raise HTTPException(404, "Choose a MovieLens test user.")
    ratings = engine.history[user_id]
    response = recommendations(engine, diversify, user_id=user_id, method=method, limit=limit)
    response["profile"] = {
        "rating_count": len(ratings),
        "liked_count": sum(rating >= RELEVANCE for rating in ratings.values()),
    }
    return response


@app.post("/api/quiz")
def quiz_recommendations(quiz: Quiz):
    engine = get_run().engine
    if set(quiz.genres).difference(engine.content.genres.classes_):
        raise HTTPException(422, "Choose genres listed in the quiz.")
    ratings = {rating.movie_id: rating.rating for rating in quiz.ratings}
    if len(ratings) != len(quiz.ratings) or set(ratings).difference(engine.content.indices):
        raise HTTPException(422, "Rate up to five different movies from the catalog.")
    return recommendations(
        engine, quiz.diversify, ratings=ratings, genres=quiz.genres, method="Quiz", limit=quiz.limit
    )


@app.get("/api/movies/{movie_id}/similar")
def similar_movies(movie_id: int, limit: Limit = 10):
    engine = get_run().engine
    source = movie_details(engine, movie_id)
    training_ratings = int(engine.popularity.counts[engine.content.indices[movie_id]])
    source_tags = engine.catalog.loc[movie_id, "tags"]
    items = []
    for similar_id, score in engine.content.similar(movie_id, limit):
        movie = movie_details(engine, similar_id)
        genres = sorted(set(movie["genres"]) & set(source["genres"]))
        tags = engine.content.matching_tags(engine.catalog.loc[similar_id, "tags"], source_tags)
        explanations = [f"Cosine similarity between the two feature vectors is {score:.3f}."]
        if genres:
            explanations.append(f"Shared genres ({', '.join(genres)}).")
        if tags:
            explanations.append(f"Shared tags ({', '.join(tags[:4])}).")
        items.append({**movie, "score": score, "explanations": explanations})
    return {
        "source": source,
        "training_ratings": training_ratings,
        "cold_item": training_ratings < MIN_ITEM_RATINGS,
        "items": items,
    }


def metric_rows(filename, label):
    with (RESULTS / filename).open(encoding="utf-8", newline="") as handle:
        return [
            {key: value if key == label else int(value) if key == "k" else float(value)
             for key, value in row.items()}
            for row in csv.DictReader(handle)
        ]


@cache
def read_evaluation(signature):
    report = json.loads((RESULTS / "evaluation.json").read_text(encoding="utf-8"))
    if report["model_signature"] != signature:
        raise ValueError("Saved evaluation belongs to a different model.")
    return {
        "summary": report,
        "ranking": metric_rows("ranking_metrics.csv", "model"),
        "reranking": metric_rows("reranking_metrics.csv", "variant"),
    }


@app.get("/api/evaluation")
def evaluation():
    try:
        return read_evaluation(get_run().signature)
    except (OSError, ValueError, KeyError) as error:
        LOG.exception("Could not load saved MovieLens evaluation")
        raise HTTPException(503, "Saved evaluation results are unavailable.") from error


@app.get("/charts/{metric}.png", include_in_schema=False)
def evaluation_chart(metric: Metric):
    path = RESULTS / f"{metric}_comparison.png"
    if not path.is_file():
        raise HTTPException(404, "This evaluation chart is unavailable.")
    return FileResponse(path, media_type="image/png")
