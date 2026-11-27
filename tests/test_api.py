"""Verify HTTP responses against the existing trained recommender."""

import csv
import json

import pytest
from fastapi.testclient import TestClient

import app as serving
import train
from src.hybrid_model import METHODS

client = TestClient(serving.app)


def test_home_assets_options_and_search():
    assert "Movie Recommendation Engine" in client.get("/").text
    assert client.get("/assets/app.css").status_code == 200
    assert client.get("/assets/app.js").status_code == 200
    options = client.get("/api/options").json()
    assert len(options["user_ids"]) == 610
    assert options["methods"] == list(METHODS)
    assert "Animation" in options["genres"]
    matches = client.get("/api/movies", params={"q": " TOY Story "}).json()
    assert matches[0] == {"movie_id": 1, "title": "Toy Story (1995)"}
    assert client.get("/api/movies", params={"q": "[not a regex"}).json() == []


@pytest.mark.parametrize("method", METHODS)
def test_existing_user_methods_match_frozen_model(method):
    engine = serving.read_artifact().engine
    response = client.get("/api/users/1/recommendations", params={"method": method, "limit": 5})
    assert response.status_code == 200
    payload = response.json()
    expected, _ = engine.recommend(user_id=1, method=method, limit=5)
    assert [movie["movie_id"] for movie in payload["items"]] == [movie["movie_id"] for movie in expected]
    assert [movie["score"] for movie in payload["items"]] == pytest.approx([movie["score"] for movie in expected])
    assert all(movie["title"] and movie["explanations"] for movie in payload["items"])
    assert payload["comparison"] is None
    assert payload["profile"]["rating_count"] == len(engine.history[1])


def test_reranked_user_list_and_statistics_match_frozen_model():
    engine = serving.read_artifact().engine
    result = client.get("/api/users/1/recommendations?diversify=true").json()
    expected, stats = engine.recommend(user_id=1, diversify=True)
    assert [movie["movie_id"] for movie in result["items"]] == [movie["movie_id"] for movie in expected]
    assert result["comparison"] == stats


def test_quiz_and_cold_item():
    quiz = {"genres": ["Adventure"], "ratings": [{"movie_id": 1, "rating": 5}], "limit": 5, "diversify": True}
    response = client.post("/api/quiz", json=quiz)
    assert response.status_code == 200
    items = response.json()["items"]
    assert len(items) == 5
    assert all(movie["movie_id"] != 1 for movie in items)
    assert all("SVD" not in " ".join(movie["explanations"]) for movie in items)
    assert len(client.post("/api/quiz", json={}).json()["items"]) == 10

    engine = serving.read_artifact().engine
    cold = (engine.popularity.counts == 0) & engine.content.available
    movie_id = int(engine.content.movie_ids[cold][0])
    similar = client.get(f"/api/movies/{movie_id}/similar?limit=5").json()
    assert similar["cold_item"] and similar["training_ratings"] == 0
    assert similar["source"]["movie_id"] == movie_id
    assert similar["items"][0]["score"] > 0
    assert len(client.get("/api/movies/1/similar").json()["items"]) == 10


def test_invalid_requests():
    assert client.get("/api/users/999999/recommendations").status_code == 404
    assert client.get("/api/users/1/recommendations?limit=31").status_code == 422
    assert client.get("/api/users/1/recommendations?method=invalid").status_code == 422
    assert client.get("/api/movies/999999/similar").status_code == 404
    assert client.post("/api/quiz", json={"genres": ["Unknown"]}).status_code == 422
    rating = {"movie_id": 1, "rating": 5}
    assert client.post("/api/quiz", json={"ratings": [rating, rating]}).status_code == 422
    assert client.post("/api/quiz", json={"ratings": [{**rating, "rating": 4.1}]}).status_code == 422


def test_evaluation_uses_saved_metrics_and_charts():
    result = client.get("/api/evaluation").json()
    report = json.loads((serving.RESULTS / "evaluation.json").read_text(encoding="utf-8"))
    assert report == result["summary"]
    assert len(result["ranking"]) == 9
    with (serving.RESULTS / "ranking_metrics.csv").open(encoding="utf-8") as handle:
        for row, api_row in zip(csv.DictReader(handle), result["ranking"], strict=True):
            assert float(row["nDCG"]) == api_row["nDCG"]
    assert len(result["reranking"]) == 2
    for metric in ("precision", "recall", "ndcg", "map"):
        chart = client.get(f"/charts/{metric}.png")
        assert chart.content == (serving.RESULTS / f"{metric}_comparison.png").read_bytes()
        assert chart.headers["content-type"] == "image/png"


def test_inference_never_trains_if_artifact_missing(monkeypatch, tmp_path):
    def unexpected_training():
        pytest.fail("Serving attempted to train a model.")

    serving.read_artifact.cache_clear()
    monkeypatch.setattr(serving, "MODEL_FILE", tmp_path / "missing.pkl")
    monkeypatch.setattr(train, "train", unexpected_training)
    monkeypatch.setattr(train, "load_or_train", unexpected_training)
    try:
        assert client.get("/").status_code == 200
        assert client.get("/api/options").status_code == 503
        assert client.post("/api/quiz", json={}).status_code == 503
    finally:
        serving.read_artifact.cache_clear()
