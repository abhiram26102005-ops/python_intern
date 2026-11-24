"""Download the official archive and prepare catalog and interaction tables."""

import re
import ssl
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import certifi
import numpy as np
import pandas as pd

from src.utils import DATA, RATING_RANGE, SEED, atomic_path

DATASET = "ml-latest-small"
DATASET_URL = f"https://files.grouplens.org/datasets/movielens/{DATASET}.zip"
FILES = ("movies.csv", "ratings.csv", "tags.csv", "links.csv", "README.txt")
TITLE_YEAR = r"\((\d{4})\)\s*$"
PAIR = ["userId", "movieId"]


def ensure_dataset(data_dir=DATA):
    """Download once and extract only the expected archive members."""
    data_dir = Path(data_dir)
    folder = data_dir / DATASET
    if all((folder / name).is_file() for name in FILES):
        return folder

    archive = data_dir / f"{DATASET}.zip"
    if not archive.exists():
        context = ssl.create_default_context()
        context.load_verify_locations(certifi.where())
        with atomic_path(archive) as temporary, urlopen(DATASET_URL, timeout=90, context=context) as response:
            temporary.write_bytes(response.read())
            with ZipFile(temporary) as zipped:
                if zipped.testzip() is not None:
                    raise ValueError("The MovieLens archive failed its CRC check.")
    with ZipFile(archive) as zipped:
        for name in FILES:
            destination = folder / name
            with atomic_path(destination) as temporary:
                temporary.write_bytes(zipped.read(f"{DATASET}/{name}"))
    return folder


def clean_text(text):
    return re.sub(r"[\W_]+", " ", str(text).casefold()).strip()


def load_dataset(data_dir=DATA):
    """Return cleaned movies, ratings and tag events with their original IDs."""
    folder = ensure_dataset(data_dir)
    movies = pd.read_csv(folder / "movies.csv").dropna(subset=["movieId", "title"])
    movies["title"] = movies["title"].str.strip()
    movies = movies.loc[movies["title"].ne("")].drop_duplicates("movieId").copy()
    movies["year"] = movies["title"].str.extract(TITLE_YEAR)[0].astype("Int64")
    movies["genres"] = movies["genres"].fillna("").map(
        lambda value: tuple(genre for genre in value.split("|") if genre and genre != "(no genres listed)")
    )
    links = pd.read_csv(folder / "links.csv").drop_duplicates("movieId")
    movies = movies.merge(links, on="movieId", how="left", validate="one_to_one")
    movies = movies.sort_values("movieId").reset_index(drop=True)

    ratings = pd.read_csv(folder / "ratings.csv").dropna()
    ratings = ratings.loc[
        ratings["movieId"].isin(movies["movieId"]) & ratings["rating"].between(*RATING_RANGE)
    ]
    ratings = ratings.sort_values("timestamp", kind="stable").drop_duplicates(PAIR, keep="last")
    ratings = ratings.sort_values(PAIR).reset_index(drop=True)

    tags = pd.read_csv(folder / "tags.csv").dropna()
    tags["tag"] = tags["tag"].map(clean_text)
    tags = tags.loc[tags["movieId"].isin(movies["movieId"]) & tags["tag"].ne("")]
    tags = tags.drop_duplicates(PAIR + ["tag"]).reset_index(drop=True)
    return movies, ratings, tags


def merge_ratings(ratings, movies):
    """Join interactions and metadata for analysis without multiplying rows."""
    return ratings.merge(movies, on="movieId", how="inner", validate="many_to_one")


def split_ratings(ratings, seed=SEED):
    """Split within each user, preserving training history even for small groups."""
    rng = np.random.default_rng(seed)
    train, validation, test = [], [], []
    for indices in ratings.groupby("userId", sort=True).indices.values():
        shuffled = rng.permutation(indices)
        if len(shuffled) <= 2:
            train.extend(shuffled)
            continue
        holdout = max(1, round(len(shuffled) * 0.15))
        validation.extend(shuffled[:holdout])
        test.extend(shuffled[holdout : 2 * holdout])
        train.extend(shuffled[2 * holdout :])
    return tuple(ratings.iloc[sorted(indices)].reset_index(drop=True) for indices in (train, validation, test))


def catalog_features(movies, tags, validation, test):
    """Drop tag events from held-out author/movie pairs before fitting TF-IDF."""
    held_out = pd.MultiIndex.from_frame(pd.concat([validation[PAIR], test[PAIR]], ignore_index=True))
    allowed = tags.loc[~pd.MultiIndex.from_frame(tags[PAIR]).isin(held_out)]
    grouped = allowed.groupby("movieId")["tag"].agg(lambda values: tuple(sorted(set(values))))
    catalog = movies.copy()
    catalog["tags"] = [grouped.get(movie_id, ()) for movie_id in catalog["movieId"]]
    return catalog
